---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# fast-rmsnorm-Tenstorrent-Tensix

Single-dispatch multi-core decode RMSNorm for Tenstorrent Tensix devices (`K % 32 == 0`) with FP32 reduction, optional
BF16 gamma weight, optional fused BF16 or FP32 residual addition, post-norm scalar, and BF16 or FP32 output, from
`dense_reader/fast_rmsnorm.py` in [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- One token row with `K` a multiple of 32.

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
import torch
from kernels import get_kernel

fast_rmsnorm = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = fast_rmsnorm.open_device(0)
y = fast_rmsnorm.rms_norm(torch.randn(1, 4096), torch.ones(4096), 1e-6, device=device)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `rms_norm(x, weight=None, eps=1e-6, *, device=None, residual=None, scalar=1.0, out_dtype=torch.bfloat16, cores=16)` | x: float [..., K] or ttnn bf16 TILE; weight: optional [K]; residual: optional [..., K] | bf16 or float32 [..., K] | Multi-core single-row RMSNorm with optional fused residual and scalar |
| `reference(x, weight=None, eps=1e-6, *, residual=None, scalar=1.0)` | x, weight, residual: float | float64 [..., K] | Float64 host reference of `rms_norm` |

## Supported dtypes

- x and weight: bf16; reduction in fp32.
- residual and output: bf16 or float32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
