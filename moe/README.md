# moe

`moe8.py` runs one MoE layer on a Tenstorrent Tensix device through `ttnn.generic_op`, with kernels of its own
(`kernels/`). Only the k experts each token routed to are read from DRAM. The expert ids are read on the device,
never on the host, so every op can be captured in a trace.

## API

| Op | In | Out |
|---|---|---|
| `route(logits, ids, w, k, kind=...)` | the router's float32 logits `[1, 1, R, E]` | the top-k ids `[1, 1, R, k]` (uint16 or uint32) and their weights (bf16), written in place |
| `gate_up(x, P, ids, w, k, act=...)` | one token `x [1, 1, 1, H]` | `h [1, 1, 1, k * I]`: per slot s, `w_s * act(x G_e) * (x U_e)` |
| `down(h, P, ids, k)` | `h` | `y [1, 1, 1, H]`: the sum over the slots of `h_s @ D_e` |
| `gate_up_rows(x, P, ids, w, k, rows)` | up to 32 tokens, each with its own k experts | `h [1, 1, 32, u_max * I]`, by expert of the rows' union |
| `down_rows(h, P, ids, k, rows)` | `h` | `y [1, 1, 32, H]` (rows past `rows` are 0) |

- **route**: the top k by fp32 logit (lower id first among equal keys) with softmax weights, or sigmoid scores with
  an optional score bias, DeepSeek-V3's group-limited routing (`groups=`), a routed scaling factor (`scale=`),
  unnormalized sigmoid weights (`norm=False`), a fixed shared-expert slot (`slot=`) and a shared expert's sigmoid
  gate folded into the router's matmul (`shared=`).
- **gate_up** activations: `"silu"` (SwiGLU), `"gelu_tanh"` (GeGLU) and `"swiglu_oai"` (gpt-oss's clamped SwiGLU,
  `min(g, 7) * sigmoid(1.702 min(g, 7)) * (clamp(u, -7, 7) + 1)`); an optional per-expert gate/up bias.

`pack(device, gate_up, down)` converts one layer's experts at load time (`gate_up [E, H, 2I]` as `[up | gate]`
columns, `down [E, I, H]`) and returns the dict `P` the ops take. The experts are stored as whole BFP4_b tiles
(`bfp4_tiles`, the same bytes as tt-metal's host conversion), so values already on the BFP4 grid stay exact.
`kblock=True` stores each block transposed in its tile (shared exponents along K, for a GPTQ-along-K export).
`cache=` keeps the host result in a directory per layer, with a fingerprint of the weights and sha256 sums;
`prepack` writes such a cache without a device, `pack_cached` uploads one without the weights, and `repack_down`
moves a cache to another split of down's columns. A cache that does not match the call raises `PackCacheMismatch`.

Module attributes, which the ops' keyword arguments override (defaults in the file): `LOADERS`, `ROWS_LOADERS`,
`SPLIT_SHARE`, `GU_CPB`, `GU_ROWS_CPB`, `ROWS_SFPU`, `L1_MARGIN`, and `common.device.MAX_BANKS`.

## Many rows: moe_grouped

`moe_grouped.py` runs one layer's routed experts for a chunk of more than 32 rows (a prompt chunk, or a batched decode
step) and reads each chosen expert's packed weights once for all the rows routed to it in the chunk. Its five steps
run on the device and read nothing back to the host, so the chain can be captured in a trace.

| Function | What |
|---|---|
| `buffers(device, S, k_s, E, H, mb=1, nh=1)` | the persistent tensors of one routing size (ids, weights, the plan, `yt`), reused by every call of that size |
| `route_rows(logits, ids, w, k, **route_kw)` | `route` for all S rows, the row tiles spread over the worker cores; each tile as one `route` call computes it |
| `plan(B)` | on one core: the (row, slot) pairs grouped by expert, each expert's rows in units of `mb` row tiles (`units`, `gidx`, `coef`, `inv`, `dst`) |
| `gather(x, B)` | `xg[p] = x[gidx[p]]` with `ttnn.embedding` |
| `experts(xg, P, B, act=..., fidelity=..., kw=8, kwd=8, depth=2, nocs=1, rot=True)` | per unit, `h = round_bf16(c * act(xg G + bg, xg U + bu))` and its float32 partial `h D` scattered to `yt` |
| `combine_sum(B)` | `y [1, 1, S, H]` bf16: each row's float32 partials summed in slot order, then converted once to bf16 |
| `moe(x, P, logits, k, mb=1, nh=1, act=..., route_kw=None, rows_per_call=1024)` | the five steps for `x [1, 1, S, H]`; returns `(y, B)` |
| `add_down_bias(y, B, bias, k)` | `y` plus the routing-weighted per-expert down bias, with stock TT-NN ops |
| `plan_reference`, `reference`, `combine_ok`, `down_bias_reference` | host references |

- `mb` (1, 2, 4): row tiles a unit; an expert with more rows spans several units. `nh`: the I split, each unit's
  gate/up pairs and down rows in `nh` parts over the banks that hold them (it changes the float32 summation). `kw`,
  `kwd`: K tile rows a weight chunk; `depth`: weight chunks in flight; `nocs=2`: each chunk's reads alternate between
  the two NoCs (the data-movement kernels then run in the dynamic NoC mode); `rot`: each unit starts its walk over the
  banks at a different bank. `mb`, `nocs`, `rot`, `depth` and `rows_per_call` give the same y bit for bit.
- `moe()` pads x and the logits with zero rows to a multiple of 32 and returns S rows; `route_kw` takes `route`'s
  keywords except `ids32` (`shared=True` writes the shared expert's gate into `B["shared"]`).
- The final conversion of the float32 sum is the packer's float32-to-bf16 conversion; the test accepts either bf16
  neighbor of the sum.
- Limits: S a multiple of 32 in the step functions; `k_s` (k plus a fixed slot) at most 16 and `k_s x nh` at most 8;
  at most 65536 gathered rows a call (`rows_per_call` bounds it); `nh` at most the banks holding an expert's pairs;
  `yt` takes S x k_s x nh x H x 4 bytes of DRAM. Every refusal is a ValueError before any device work.

## Formats and limits

- Experts: k <= 16 per token; E <= 1024 for the R-row ops; H and I multiples of 32; at most 16 DRAM banks.
- Weights: BFP4_b only, as packed by `pack`. Activations bf16, fp32 accumulation, bf16 outputs.
- Decode ops take one row of x. The ids and weights are `[1, 1, 1, k]` in TILE or ROW_MAJOR layout. The R-row ops take
  up to 32 rows, with ids and weights as TILE tensors. The ids of a row must be distinct, and rows past R must be
  finite.
- `route`: R <= 32, E a multiple of 32, logits float32 TILE; the weights are rounded to bf16 at the end.
- The checks run on ttsim with tt-metal / ttnn 0.81.1.

## Test

```
python -s moe/tests/test_moe.py            # or: pytest -s moe/tests
python -s moe/tests/test_moe_grouped.py    # moe_grouped: six model-shaped cases
```

`test_moe_grouped.py` compares each step with its reference (the route bit for bit with `route` per 32-row tile; the
plan, the gather and the combine exactly), y with a float64 reference (HiFi4 1 % and PCC 0.9999, HiFi2 1.6 %) and with
the R-row ops (0.1 %), and y bit for bit across `mb`, `nocs`, `rot`, `depth`, `rows_per_call` and a permutation of
the rows. Its trace check prints SKIP under slow dispatch (ttsim).

The ops run at HiFi2 by default; pass `fidelity="hifi4"` for the tighter result.
