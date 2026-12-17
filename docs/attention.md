<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# attention reference

Full parameter layouts, KV-cache contract, numerics, and limits for `attention/prep.py`. For a quick summary and test commands, see [attention/README.md](../attention/README.md).

## Equations

Per token `t`, query head `h`, and KV head `j` (`R` = rotary width, `eps` = norm epsilon):

```text
rms(x; w)  = x * (mean_i x_i^2 + eps)^(-1/2) * w
rope(y)_i  = y_i c_i - y_(i+R/2) s_i  (i < R/2),  y_i c_i + y_(i-R/2) s_i  (R/2 <= i < R),  y_i  (i >= R)
q'_h = rope(rms(q_h; w_q)),  k'_j = rope(rms(k_j; w_k)),  v'_j = rms(v_j; 1) with v_norm, else v_j
y[h D + i] = o_h[i] * sigmoid(g[h D + i])  (vector),  o_h[i] * sigmoid(s_h)  (scalar),  o_h[i]  (no gate)
```

Omitting a role's norm skips it; `R = 0` skips rotation. `cos` and `sin` hold the caller's position-indexed table rows (including RoPE scaling and partial rotary).

## Arguments and tensor layouts

| Argument | Shape, dtype, layout | Details |
| --- | --- | --- |
| `src` | `[1, 1, T, W]` or tuple `(q_or_qg, k, v)` of `[1, 1, T, W_*]` | bf16, TILE, interleaved, L1 or DRAM; `T = 1..4` |
| `cos`, `sin` | `[1, 1, T, R]` | bf16, TILE; row `t` is token `t`'s row; `None` when `R = 0` |
| `q_weight`, `k_weight` | `[1, 1, 1, D]` | bf16, TILE (`None` = ones) |
| `rotary_dim` | `int` | `R`, multiple of 64 up to `D` (`None` = `D`, `0` = no rotation) |
| `gate` | `"none"`, `"interleaved"`, `"blocked"` | `q_proj` column layout (table below) |
| `q` (out) | `[1, T, H, D]` | bf16, TILE in `memory_config`; rows `H..ceil32(H)` zeroed |
| `k`, `v` (out) | `[1, T, G, D]` | Same; `None` when `G = 0` or `cache` is passed |
| `gate` (out) | `[1, 1, T, H * D]` | Row `t` = token `t`'s gate; `None` for `gate="none"` |
| `o` | `[1, T, H, D]` | Decode SDPA output (rows past `H` unread) |
| `gate` (join) | `[1, 1, T, Wg]` | Vector reads `32 * gate_offset + h * D + i`; scalar reads `32 * gate_offset + h` |
| `y` (out) | `[1, 1, T, H * D]` | bf16, TILE; rows `T..31` zeroed |

Fused source column layout (`q` at 0, `k` after `q` or `q+gate`, `v` after `k`; split sources start each tensor at 0):

| `gate` | `q_h` offset | `gate_h` offset | Models |
| --- | --- | --- | --- |
| `"none"` | `h D` | | Qwen3, Llama-3.1, Gemma 4, gpt-oss |
| `"interleaved"` | `2 h D` | `(2 h + 1) D` | Qwen3.5, Qwen3.6, Qwen3.8 (checkpoint layout) |
| `"blocked"` | `h D` | `H D + h D` | Same models with `q_proj` permuted at load |

`kv_from_k=True` (Gemma 4 full-attention layers) copies `v_j` from `k_j`'s source columns before `k` norm and rotation.

## Cache and work split

- `cache=dict(k=, v=, pos=, page_table=None, ring=None)` (`T = 1`, `G >= 1`): bf16 TILE caches interleaved in DRAM, `[1, G, S, D]` or paged `[blocks, G, BS, D]` with int32 row-major `page_table [1, max_blocks]`. `pos` is a 1-element int32 device tensor; negative `pos` skips writes, `ring=n` writes `pos mod n`. `k` and `v` are omitted from the return tuple. Block-float caches are outside scope of `attention_prep`.
- Work-split parameters (bit-identical results): `heads_per_core` (max 32), `col_split` (by rotary pairs), `gate_cores`, and `cores` (for `gated_join`). Module attribute `L1_RESERVE` keeps bytes free besides circular buffers (default `0`).

## Numerics and limits

- RMSNorm squares and tile sums run in fp32 on the matrix engine (tf32 operands); mean, `eps`, `rsqrt`, weights, RoPE, and join sigmoid/multiply run in fp32 on the SFPU (`HiFi4`, fp32 accumulation) and round once to bf16. Pass-through roles do raw byte copies.
- Limits: `T` in `1..4`, `H` in `1..64`, `G` in `0..32`, `D` multiple of 32, `R` multiple of 64 (`<= D`). Rotate-half RoPE only; bias-free RMSNorm; finite inputs required. Invalid arguments, core-grid overflows, or L1 overflows raise `ValueError` before device allocation.
