---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# gated-group-rmsnorm-Tenstorrent-Tensix

Single-row decode gated group RMSNorm (`rms_norm_g(y * silu(z), eps) * weight`) for Tenstorrent Tensix devices,
assigning one independent worker core per group with zero inter-core semaphores, FP32 SiLU gating, HiFi4
sum-of-squares reduction, FP32 rsqrt, and single BF16 rounding, from `dense_reader/fast_rmsnorm.py` in
[tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- One token row with `K` divisible by `32 * groups`.

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
import torch
from kernels import get_kernel

gnorm = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = gnorm.open_device(0)
out = gnorm.gated_group_rmsnorm(torch.randn(1, 4096), torch.randn(1, 4096), torch.ones(4096), groups=8, device=device)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `gated_group_rmsnorm(y, z, weight, groups, eps=1e-5, *, device=None)` | y, z, weight: float [..., K] or ttnn bf16 TILE; groups: int | bf16 [..., K] | Independent per-group gated RMSNorm on the device |
| `reference(y, z, weight, groups, eps=1e-5)` | y, z, weight: float; groups: int | float64 [..., K] | Float64 host reference of `gated_group_rmsnorm` |

## Supported dtypes

- y, z, weight and output: bf16; internal SiLU, sum-of-squares and rsqrt in fp32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
