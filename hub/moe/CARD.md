---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# moe-Tenstorrent-Tensix

A mixture-of-experts layer for Tenstorrent Tensix devices that routes on the device and reads only the chosen experts'
weights from DRAM, from the `moe` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels). Supports
`bfloat4_b` and `bfloat8_b` packed weights, TRID-ring decode (`moe_fast`), grouped prompt chunks (`moe_grouped`), and
both gated (`silu`, `gelu_tanh`, `swiglu_oai`) and non-gated ReLU-squared (`relu2`) experts.

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- H, I and E (the router's logit columns) multiples of 32; k at most 16.

## Usage

```
pip install kernels ttnn==0.85.0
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
| `pack(device, gate_up, down, *, gu_bias=None, dtype="bfloat4_b", kblock=False)` | `gate_up [E,H,2I]`, `down [E,I,H]`, optional bias | experts dict | Pack gated experts (`bfloat4_b` / `bfloat8_b`) |
| `pack_relu2(device, up, down, *, cores_per_bank=3, banks=None)` | `up [E,H,I]`, `down [E,I,H]` | experts dict | Pack ReLU-squared experts as BFP4_b |
| `moe(x, experts, logits, k, *, act="silu", fidelity="hifi2", kind="softmax", bias=None, scale=1.0, norm=True, groups=None, fast=False)` | `x [R,H]`, `logits [R,E]`, `act` (`silu`/`gelu_tanh`/`swiglu_oai`/`relu2`) | bf16 `[R,H]` | Route rows and run top-k experts |
| `route(logits, k, *, device=None, kind="softmax", bias=None, scale=1.0, norm=True, groups=None)` | `logits [R,E]`, `softmax` or `sigmoid` | `ids [R,k]`, `weights [R,k]` | On-device top-k router |
| `reference(...)`, `reference_relu2(...)`, `route_reference(...)` | host float tensors | float64 | Float64 reference implementations |
| `bfp4_round(w)`, `bfp8_round(w)` | float `[...,K,N]` (multiples of 32) | float32 | Round to BFP4_b / BFP8_b grid |
| `deallocate(experts)` | experts dict | None | Free packed device tensors |

## Supported dtypes

- Experts: `bfloat4_b` or `bfloat8_b`.
- x and y: bf16; accumulation in fp32.
- Router logits: float32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
