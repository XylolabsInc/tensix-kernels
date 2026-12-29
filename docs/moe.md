<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# moe reference

Detailed weight packing, `moe_grouped` pipeline, tuning knobs, and shape limits for `moe/`. For quick usage and test commands, see [moe/README.md](../moe/README.md).

## Routing and activations (`moe8.py`)

- `route(logits, ids, w, k, kind=...)`: picks top-`k` by fp32 logit (lower ID breaks ties) with softmax weights or sigmoid scores, supporting optional score bias, a bias on the logit (`kind="sigmoid_logit_add"`), DeepSeek-V3 group-limited routing (`groups=`), routed scaling factor (`scale=`), unnormalized sigmoid weights (`norm=False`), a fixed shared-expert slot (`slot=`), and shared-expert sigmoid gate folding (`shared=`).
- `gate_up` activations: `"silu"` (SwiGLU), `"gelu_tanh"` (GeGLU), and `"swiglu_oai"` (`min(g, 7) * sigmoid(1.702 * min(g, 7)) * (clamp(u, -7, 7) + 1)`), with optional per-expert gate/up bias.
- `pack(device, gate_up, down)` converts `[E, H, 2I]` (`[up | gate]`) and `[E, I, H]` into whole `BFP4_b` tiles (`bfp4_tiles`; values already on the BFP4 grid stay exact). `kblock=True` transposes blocks so shared exponents align along `K` (for GPTQ-along-K exports). `cache=` writes a fingerprinted + SHA-256 host cache (`prepack`, `pack_cached`, `repack_down`; mismatch raises `PackCacheMismatch`).
- Overridable module attributes: `LOADERS`, `ROWS_LOADERS`, `SPLIT_SHARE`, `GU_CPB`, `GU_ROWS_CPB`, `ROWS_SFPU`, `L1_MARGIN`, and `common.device.MAX_BANKS`.

## Chunked grouped MoE (`moe_grouped.py`)

Runs routed experts for chunks `> 32` rows (prefill or batched decode), reading each selected expert's packed weights once across all rows routed to it. All five steps run on device and are trace-safe.

| Function | Purpose |
| --- | --- |
| `buffers(device, S, k_s, E, H, mb=1, nh=1)` | Allocates reusable routing, plan, and partial (`yt`) tensors |
| `route_rows(logits, ids, w, k, **route_kw)` | Runs `route` over all `S` rows across worker cores |
| `plan(B)` | Groups `(row, slot)` pairs by expert on one core in units of `mb` row tiles (`units`, `gidx`, `coef`, `inv`, `dst`) |
| `gather(x, B)` | Gathers `xg[p] = x[gidx[p]]` via `ttnn.embedding` |
| `experts(xg, P, B, act=..., fidelity=..., kw=8, kwd=8, depth=2, nocs=1, rot=True)` | Computes `h = round_bf16(c * act(xg G + bg, xg U + bu))` and scatters fp32 partial `h D` to `yt` |
| `combine_sum(B)` | Sums each row's fp32 partials in slot order and rounds once to bf16 (`[1, 1, S, H]`) |
| `moe(x, P, logits, k, mb=1, nh=1, act=..., route_kw=None, rows_per_call=1024)` | Runs all five steps (pads `x`/logits to multiple of 32 and slices back to `S`); returns `(y, B)` |
| `add_down_bias(y, B, bias, k)` | Adds routing-weighted per-expert down bias with stock TT-NN ops |
| `plan_reference`, `reference`, `combine_ok`, `down_bias_reference` | Host reference implementations |

- `mb` (`1, 2, 4`): row tiles per unit; `nh`: `I`-split across banks holding an expert (changes fp32 reduction order). `kw`, `kwd`: K tile rows per weight chunk; `depth`: chunks in flight; `nocs=2`: alternating dynamic NoCs; `rot`: staggered starting bank. `mb`, `nocs`, `rot`, `depth`, and `rows_per_call` produce bit-identical `y`.
- `moe_grouped` limits: `S` multiple of 32 for step functions; `k_s <= 16` and `k_s * nh <= 8`; max `65,536` gathered rows per call (`rows_per_call`); `nh` <= banks per expert; `yt` uses `S * k_s * nh * H * 4` bytes of DRAM. Invalid calls raise `ValueError` before allocating on device.

## Formats and limits

- `k <= 16` experts per token; `E <= 1024` for R-row ops; `H` and `I` multiples of 32; max 16 DRAM banks.
- Weights: `BFP4_b` via `pack()`. Activations bf16, fp32 accumulation, bf16 outputs.
- Decode ops take 1 row with TILE or ROW_MAJOR `ids`/`w [1, 1, 1, k]`. R-row ops take up to 32 rows with TILE `ids`/`w` (distinct expert IDs per row; finite padded rows).
- `route`: `R <= 32`, `E` multiple of 32, float32 TILE logits; output weights round to bf16. Default fidelity is `HiFi2`; pass `fidelity="hifi4"` for higher precision.
