# attention

`prep.py` holds two ops for the decode step of an attention layer, each one `ttnn.generic_op` dispatch with kernels
of its own (`kernels/`):

- `attention_prep`: from the q / k / v (and gate) projection rows of 1 to 4 tokens, the heads in the layout TT-NN's
  decode SDPA and KV-cache update take, with per-head RMSNorm of q and k (and v, for models that norm v), the
  rotate-half RoPE over a full or partial rotary width, and the split of the output gate; optionally k and v written
  into bf16 KV caches in the same dispatch.
- `gated_join`: the decode SDPA's per-head output joined into one row per token, times the sigmoid of the output gate
  (a value per element, a value per head, or no gate).

Per token t, head h of q and KV head j (R the rotary width, eps the norm epsilon):

```
rms(x; w)  = x * (mean_i x_i^2 + eps)^(-1/2) * w
rope(y)_i  = y_i c_i - y_(i+R/2) s_i  (i < R/2),  y_i c_i + y_(i-R/2) s_i  (R/2 <= i < R),  y_i  (i >= R)
q'_h = rope(rms(q_h; w_q)),  k'_j = rope(rms(k_j; w_k)),  v'_j = rms(v_j; 1) with v_norm, else v_j
y[h D + i] = o_h[i] * sigmoid(g[h D + i])  (vector),  o_h[i] * sigmoid(s_h)  (scalar),  o_h[i]  (no gate)
```

A role without its norm skips it; R = 0 skips the rotation. c and s are the caller's table rows for each token's
position (rope scaling and partial rotary are in the tables).

## API

| Function | What |
|---|---|
| `attention_prep(src, cos=None, sin=None, q_weight=None, k_weight=None, *, heads, kv_heads, head_dim, rotary_dim=None, gate="none", q_norm=True, k_norm=True, v_norm=False, kv_from_k=False, eps=1e-6, memory_config=ttnn.L1_MEMORY_CONFIG, cache=None, heads_per_core=32, col_split=1, gate_cores=None)` | returns `(q, k, v, gate)` |
| `gated_join(o, gate=None, *, heads, head_dim, gate_mode="vector", gate_offset=0, memory_config=ttnn.L1_MEMORY_CONFIG, cores=None)` | returns `y` |

| Argument | Shape, dtype, layout | Notes |
|---|---|---|
| `src` | `[1, 1, T, W]`, or a tuple `(q_or_qg, k, v)` of `[1, 1, T, W_*]` | bf16, TILE, interleaved, L1 or DRAM; T = 1 to 4 |
| `cos`, `sin` | `[1, 1, T, R]` | bf16, TILE; row t is token t's table row; `None` when R = 0 |
| `q_weight`, `k_weight` | `[1, 1, 1, D]` | bf16, TILE; the effective weight (`None`: 1) |
| `rotary_dim` | int | R, a multiple of 64 up to D; `None` means D, 0 no rotation |
| `gate` | `"none"`, `"interleaved"`, `"blocked"` | the q projection's column layout (below) |
| `q` (out) | `[1, T, H, D]` | bf16, TILE, in `memory_config`; token t in batch slot t, head h in row h; rows H to the next multiple of 32 zero |
| `k`, `v` (out) | `[1, T, G, D]` | the same; `None` when G = 0 or when `cache` takes them |
| `gate` (out) | `[1, 1, T, H D]` | row t = token t's gate, heads in order; `None` for `gate="none"` |
| `o` | `[1, T, H, D]` | the decode SDPA's output (rows past H are not read) |
| `gate` (join) | `[1, 1, T, Wg]` | vector mode reads columns `32 gate_offset + h D + i`; scalar mode column `32 gate_offset + h` |
| `y` (out) | `[1, 1, T, H D]` | bf16, TILE; rows T to 31 of its tiles zero |

Source column layouts (a fused source has q at column 0, k after q, doubled with a gate, and v after k; columns past v
are not read; a split source starts each tensor at column 0):

| `gate` | q_h | gate_h | Models |
|---|---|---|---|
| `"none"` | `h D` | | Qwen3, Llama-3.1, Gemma 4, gpt-oss |
| `"interleaved"` | `2 h D` | `(2 h + 1) D` | Qwen3.5, Qwen3.6, Qwen3.8 (q_proj as the checkpoint stores it) |
| `"blocked"` | `h D` | `H D + h D` | the same models with q_proj's columns permuted at load |

`kv_from_k=True` (Gemma 4's full-attention layers): v_j is k_j's source columns before k's norm and rotation.

`cache=dict(k=, v=, pos=, page_table=None, ring=None)` (T = 1, G at least 1): bf16 TILE caches interleaved in DRAM,
`[1, G, S, D]` or, paged, `[blocks, G, BS, D]` with `page_table` int32 `[1, max_blocks]` row-major. `pos` is an int32
device tensor of one value, read by the kernel: k'_j goes into row p of head j of the k cache and v'_j into the v
cache, nothing else changes; a negative p writes nothing; `ring=n` writes row `p mod n`. k and v are then not
returned. Block-float caches are out of scope: run the prep without `cache` and write the rows with another op.

Work split (each setting gives the same bits): `heads_per_core` (heads of one token and one of q, k, v per core, at
most 32), `col_split` (cores sharing one head group's tiles, by rotary pairs; each still sums all of the head's
squares), `gate_cores` (cores of the gate copy) and `cores` (gated_join). Module attribute: `L1_RESERVE` (bytes of L1
kept free besides the circular buffers, default 0).

## Numerics

The norm's squares are exact in fp32 and summed in fp32 over the head's tiles, tile 0 first, by the matrix engine
(its operands at tf32); the mean, eps and rsqrt, the weights and the rotation are fp32 on the SFPU; each output is
rounded to bf16 once, to nearest. The join's sigmoid and product are fp32, rounded once. HiFi4, fp32 accumulation.
Copies (v without a norm, the gate, q and k with neither norm nor rotation, the join without a gate) are byte moves.

## Limits

- T from 1 to 4; H from 1 to 64; G from 0 to 32 (0: q only); D a multiple of 32; R a multiple of 64, at most D.
- Rotate-half RoPE only (permute q_proj and k_proj's columns for the interleaved-pairs form); RMSNorm without a bias.
- The cache option: bf16 caches, one token a call.
- Inputs must be finite.
- Every refusal is a `ValueError` raised before any device allocation, including a split that needs more cores than
  the worker grid has and circular buffers that do not fit the free L1 at the call.

## Test

```
python -s attention/tests/test_attention.py          # or: pytest -s attention/tests
python -s examples/attention_example.py
```

`test_attention.py` runs ten head shapes of public models (Qwen3-8B, Qwen3.5-9B, Qwen3.6-35B-A3B, Qwen3.8-27B, Gemma 4
31B sliding and full layers, Gemma 4 E2B's KV-shared layer, Llama-3.1-8B, gpt-oss-20b and a copy-only case) at T = 1, 2
and 4 against a float64 reference: relative L2 error at most 0.5 % and PCC at least 0.9999 per output; bit for bit for
copies, padding rows, a non-default work split, T rows against T one-row calls, two calls, the source in DRAM against
L1, the two gate layouts, and the cache option (rows written, every other word unchanged, a negative position, a ring).
A trace capture needs fast dispatch; on ttsim the trace check prints SKIP. The example runs one Qwen3.5-shaped decode
step through the prep, TT-NN's decode SDPA and the join, and compares with float64.
