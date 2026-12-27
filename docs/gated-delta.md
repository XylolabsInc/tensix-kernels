<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# gated_delta reference

Detailed module descriptions, test matrix, and shape/L1 limits for `gated_delta/`. For setup and quick commands, see [gated_delta/README.md](../gated_delta/README.md).

## Modules and kernels

| Module | Kernels | Behavior |
| --- | --- | --- |
| `gdn_scan.py` | `kernels/gdn_compute.cpp`, `gdn_reader.cpp`, `gdn_writer.cpp` | Chunked prefill `gated_delta_rule(q, k, v, g, beta, initial_state, ...)` with q/k L2 norm, q scale, and optional gated RMSNorm. `chunk_gated_delta_rule_seq_adapter(...)` matches upstream's adapter; `torch_recurrent(...)` is the float64 reference. |
| `gdn_verify.py` | `kernels/gdn_verify_compute.cpp`, `gdn_verify_reader.cpp`, `gdn_verify_writer.cpp` | Recurrent update of 1 to 32 rows per call (decode or speculative verify) with on-core state and per-row rollback slots: `gated_delta_verify(x, a, b, state, slots, ...)`. Supports Gated DeltaNet, KDA (`kda=`), Mamba-2 (`ssm_d=`, `dt = softplus(dt_raw + dt_bias)` with optional floor), and folded causal conv (`conv=`). `gdn_fast_reader.cpp` / `gdn_fast_writer.cpp` handle 1 to 4 rows with one group per core (`fast=`), bit-exact with the default path. |
| `gdn_decode.py` | (verify kernels) | `gated_delta_decode(...)`: single-row wrapper around verify. |
| `gdn_conv.py` | `kernels/gdn_conv_compute.cpp`, `gdn_conv_reader.cpp`, `gdn_conv_writer.cpp` | `gated_conv_step(x, state, taps, bias, ...)`: in-place 4-tap causal depthwise conv (optional bias, SiLU) for 1 to 29 tokens with optional per-row state slots. |
| `gdn_pconv.py` | `kernels/gdn_pconv_*.cpp`, `kernels/gdn_pgates_*.cpp` | Single-launch prompt conv over fused q/k/v channels (`prefill_conv`) and gate projection (`prefill_gates`), bit-exact with upstream stock ops (`stock` and `stock_gates`). |
| `gdn_commit.py` | `kernels/gdn_commit_reader.cpp`, `kernels/gdn_commit_writer.cpp` | `commit(pairs)`: multi-pair page copy in one launch (e.g., committing accepted verify slots into live state). Destinations must be disjoint from all sources and other destinations. |
| `mamba2.py` | (conv + verify kernels) | `Mamba2Mixer(device, weights)`: full Nemotron-H mixer (`in_proj`, conv, SSM update, grouped gated RMSNorm, `out_proj`) with per-layer state cache. |
| `mamba2_scan.py` | `kernels/mamba2_scan_*.cpp` | Chunked Mamba-2 prefill using local log-decay sums and FP32 accumulation. |
| `kernels/gdn_ops.h`, `gdn_compat.h` | | Shared tile helpers and compute-API wrappers. |

## Test suite

Each script exits 1 on mismatch:

| Script | Checks |
| --- | --- |
| `tests/check.py` | Prefill scan vs float64 (`smoke chunks gqa small qwen qwen20 qwen1k decay`) |
| `tests/check_rows.py` | Multi-row verify vs chained 1-row calls and rollback slots (bit-exact) + float64 (`small qwen q9b`) |
| `tests/check_decode.py` | Single-row decode vs float64 (`small qwen q9b`) |
| `tests/check_conv.py` | Conv step vs float64 and T-token vs chained 1-token calls (`small`, `--rows T`, `--slots`) |
| `tests/check_pconv.py`, `check_pgates.py` | Prompt conv and gates bit-exact vs stock TT-NN ops (requires `TT_METAL_MODELS`) |
| `tests/check_ssm.py` | Mamba-2 mode vs float64 (`small nemo`) |
| `tests/check_mamba2_scan.py` | Mamba-2 scan and convolution against the sequential reference, including short tails, padding, carried state and program cache reuse |
| `tests/check_kda.py` | KDA mode vs float64 (`--rows 1,2,4,20,32 --state zero,random`) |
| `tests/check_commit.py` | `commit()` bit-exact against source tensors |
| `tests/check_mixer.py` | Full Mamba-2 mixer vs float64 (`--weights bf16\|bfp8\|bfp4\|mixed`) |
| `tests/check_fast.py` | Fast verify path bit-exact vs default across dtypes, conv fold, gated norm, ring buffer, fallbacks, and refusals |

## Limits and invariants

- Tiles are `32 x 32`. Head dimensions and channel counts must be multiples of 32; value heads must be a multiple of key heads.
- `gdn_scan.L1_BUDGET` caps per-core circular buffers; match it to your device's worker L1.
- Fast verify path (`fast=None` auto-selects, `True` requires or raises `ValueError`, `False` disables; query via `fast_takes(device, B, R, H, HV, K, V, state_dtype, mode, conv)`): requires Gated DeltaNet mode, 1 to 4 rows, `heads_on_core * R <= 32`, `bf16` or `float32` state (not `float32` with `GDN_F32S=2`), conv-fold limits, and circular buffers within `free_L1 - FAST_MARGIN`. `state_ring` (even, `>= 2`, default 4) sets in-flight head states on the writer.
- `head_batch=True` raises `ValueError` (not implemented).
- `gated_delta_verify` and `gated_delta_decode` require `K == V` for DeltaNet and KDA (SSM allows `N != P`). Verify accepts 1 to 32 rows (max 29 with folded conv). Folded conv requires each key head and its value heads on one core with at most 32 channel tiles per core.
- `gated_conv_step` accepts at most 29 tokens per call.
- `prefill_conv`: batch 1, 2 to 2048 tokens, interleaved bf16 TILE input, kernel size 4, no bias. Taps are bf16 TILE `[1, 1, C]`; state is `None` or `[1, 3, C]`. `C`, `x_col`, `q_dim`, and `k_dim` are multiples of 32 with `q_dim + k_dim < C`.
- The FP32 `prefill_conv` mode accepts 1 to 2048 rows and an optional BF16 bias. With `split_state=False`, it returns the convolution output and the last three raw BF16 input rows.
- `prefill_gates`: batch 1, 2 to 2048 tokens, interleaved bf16 TILE input; `a_col` tile-aligned, `b_col = a_col + HV`, `dt_bias` and `A_neg` bf16.
- KDA requires `float32` state. DeltaNet and Mamba-2 accept `bf16` or `float32` state; Mamba-2 defaults to `float32` storage and updates in fp32 Dst.

## Mamba-2 prompt blocks

`mamba2_scan` takes interleaved BF16 or FP32 tiled projections. The flat form accepts `[B, T, W]` tensors with tile-column offsets for x, B and C. The head-major form uses `[B*HV, T, P]` for x and `[B*H, T, N]` for B and C. `dt` has shape `[B, T, W_dt]`. `P` is a multiple of 16, `N` is a multiple of 32 and a half-tile `P` needs an even number of value heads. The default scan chunk is 64 rows. Padded rows leave the state unchanged.

The returned state uses `[B, HV, N, P]` and can feed the recurrent decode kernel. The output must have its own buffer. The final state may reuse the initial-state buffer.

The launchers accept caller-owned constants and destination buffers. With those supplied, `prepare=True` finalizes the device program without enqueueing and does not write its output buffers. Keep those resources with their device and model.
