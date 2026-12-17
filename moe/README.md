<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# moe

Trace-safe sparse MoE kernels (`moe8.py`, `moe_grouped.py`, `kernels/`) launched via `ttnn.generic_op`. Only the `k` experts selected per token are read from DRAM, and expert IDs remain on device.

## Ops

| Module / Op | Input | Output |
| --- | --- | --- |
| `moe8.route(logits, ids, w, k, kind=...)` | fp32 logits `[1, 1, R, E]` | Top-`k` IDs (`uint16`/`uint32`) and bf16 weights in place |
| `moe8.gate_up(x, P, ids, w, k, act=...)` | 1 token `x [1, 1, 1, H]` | `h [1, 1, 1, k * I]` (`w_s * act(x G_e) * (x U_e)`) |
| `moe8.down(h, P, ids, k)` | `h` | `y [1, 1, 1, H]` summed over slots |
| `moe8.gate_up_rows`, `moe8.down_rows` | Up to 32 tokens | Grouped union output `y [1, 1, 32, H]` |
| `moe_grouped.moe(x, P, logits, k, ...)` | `S > 32` rows (prefill / batch) | Five-step on-device route, plan, gather, experts, and combine |

Use `moe8.pack(device, gate_up, down)` to pack `[E, H, 2I]` and `[E, I, H]` weights into `BFP4_b` tiles (supports `kblock=True` for GPTQ-along-K and `cache=` host prepacking). Supported activations are `"silu"`, `"gelu_tanh"`, and `"swiglu_oai"`.

Full routing modes (softmax, sigmoid, DeepSeek-V3 group-limited, shared slots), `moe_grouped` step APIs, tuning attributes, and shape limits live in [docs/moe.md](../docs/moe.md).

## Test

```sh
python -s moe/tests/test_moe.py            # or: pytest -s moe/tests
python -s moe/tests/test_moe_grouped.py    # six model-shaped cases
```

Ops default to `HiFi2`; pass `fidelity="hifi4"` for higher precision.
