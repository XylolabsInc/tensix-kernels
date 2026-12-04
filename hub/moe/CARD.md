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
weights from DRAM, from the `moe` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 7.89.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- H, I and E (the router's logit columns) multiples of 32; k at most 16.

## Usage

```
pip install kernels ttnn==0.81.1
```

```python
from kernels import get_kernel

moe = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu")
device = moe.open_device(0)
experts = moe.pack(device, gate_up, down)      # gate_up [E, H, 2I] as [up | gate], down [E, I, H]
y = moe.moe(x, experts, router_logits, k=4)    # x [R, H], router_logits [R, E] -> y [R, H] bf16
```

## Supported dtypes

- Experts: BFP4_b.
- x and y: bf16; accumulation in fp32.
- Router logits: float32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.
