---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# moe

A mixture-of-experts layer for Tenstorrent Tensix devices that routes on the device and reads only the chosen experts'
weights from DRAM, from the `moe` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels). Supports
`bfloat4_b` and `bfloat8_b` packed weights, TRID-ring decode (`moe_fast`), grouped prompt chunks (`moe_grouped`), and
both gated (`silu`, `gelu_tanh`, `swiglu_oai`) and non-gated ReLU-squared (`relu2`) experts.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 7.96.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- H, I and E (the router's logit columns) multiples of 32; k at most 16.

## Usage

```
pip install kernels ttnn==0.83.0
```

```python
from kernels import get_kernel

moe = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = moe.open_device(0)
experts = moe.pack(device, gate_up, down, dtype="bfloat4_b")          # gate_up [E, H, 2I], down [E, I, H]
y = moe.moe(x, experts, router_logits, k=4, fast=True)                # x [R, H], router_logits [R, E] -> y [R, H] bf16
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `pack(device, gate_up, down, *, gu_bias=None, dtype="bfloat4_b", kblock=False)` | gate_up: float [E, H, 2I] as [up \| gate]; down: float [E, I, H]; gu_bias: float [E, 2I]; dtype `bfloat4_b` or `bfloat8_b` | experts (dict) | Pack one layer's gated experts on the device |
| `pack_relu2(device, up, down, *, cores_per_bank=3, banks=None)` | up: float [E, H, I]; down: float [E, I, H] | experts (dict) | Pack one layer's non-gated ReLU-squared experts as BFP4_b |
| `moe(x, experts, logits, k, *, act="silu", fidelity="hifi2", kind="softmax", bias=None, scale=1.0, norm=True, groups=None, fast=False)` | x: float [R, H] or ttnn bf16 TILE; logits: float [R, E] or ttnn float32 TILE; act `silu`, `gelu_tanh`, `swiglu_oai` or `relu2` | y: bf16 [R, H] | Route each row and run its top k experts |
| `route(logits, k, *, device=None, kind="softmax", bias=None, scale=1.0, norm=True, groups=None)` | logits: float [R, E]; kind `softmax` or `sigmoid`; bias: float [E]; groups: (n_group, topk_group) | ids int64 [R, k], weights bf16 [R, k] | The router's top k on the device |
| `reference(x, gate_up, down, ids, weights, *, act="silu", gu_bias=None)` | x: float [R, H]; gate_up, down as `pack`; ids, weights [R, k] | float64 [R, H] | The float64 reference of gated `moe` for given routing |
| `reference_relu2(x, up, down, ids, weights)` | x: float [R, H]; up, down as `pack_relu2`; ids, weights [R, k] | float64 [R, H] | The float64 reference of ReLU-squared `moe` for given routing |
| `route_reference(logits, k, *, kind="softmax", bias=None, scale=1.0, norm=True, groups=None)` | as `route` | ids int64 [R, k], weights float64 [R, k] | The float64 reference of `route` |
| `bfp4_round(w)` | w: float [..., K, N], K and N multiples of 32 | float32 [..., K, N] | w's values on the BFP4_b grid |
| `bfp8_round(w)` | w: float [..., K, N], K and N multiples of 32 | float32 [..., K, N] | w's values on the BFP8_b grid |
| `deallocate(experts)` | experts (dict) | None | Free the packed experts' device tensors |

## Supported dtypes

- Experts: `bfloat4_b` or `bfloat8_b`.
- x and y: bf16; accumulation in fp32.
- Router logits: float32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.
