---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# dense-reader

A decode matmul for Tenstorrent Tensix devices, y = x @ W^T, optionally followed by SiLU or fused with SwiGLU or
GeGLU, from the `dense_reader` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 7.89.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- W [out, in] with out and in multiples of 32.

## Usage

```
pip install kernels ttnn==0.81.1
```

```python
import torch
from kernels import get_kernel

dense_reader = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu")
device = dense_reader.open_device(0)
w = dense_reader.prepare_weight(device, torch.randn(4096, 2048) * 0.02, "bfloat8_b")  # [out, in]
y = dense_reader.linear(torch.randn(1, 2048), w)                                      # [1, 4096] bf16
```

## Supported dtypes

- Weight: `bfloat8_b`, `bfloat4_b` or `bfloat16`.
- x: bf16; accumulation in fp32.
- y: bf16 or float32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.
