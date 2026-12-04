---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# dense-reader

A matmul for decode on Tenstorrent Tensix devices: y = x @ W^T with the weight in DRAM as `bfloat8_b`, `bfloat4_b` or
`bfloat16`, bf16 activations, fp32 accumulation and a bf16 or float32 output, optionally followed by SiLU or fused with
SwiGLU or GeGLU. It is the `dense_reader` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

Its Python code runs on the host and launches the device kernels through `ttnn.generic_op`; tt-metal's JIT compiles
them at their first call. The Kernel Hub has no Tensix backend, so the kernel is built as the `torch-cpu` variant.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, torch, and `pip install ttnn==0.81.1`.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0, Tenstorrent's simulator.
- SFPI 7.89.0 in ttnn's `runtime` directory, which the wheel does not include; the repository's
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) gives the steps.

## Use

```python
import torch
from kernels import get_kernel

dense_reader = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu")
device = dense_reader.open_device(0)
w = dense_reader.prepare_weight(device, torch.randn(4096, 2048) * 0.02, "bfloat8_b")  # [out, in]
y = dense_reader.linear(torch.randn(1, 2048), w)                                      # [1, 4096] bf16
```

`backend="cpu"` selects the `torch-cpu` variant when torch is a CUDA or ROCm build.

## API

| Function | What |
|---|---|
| `open_device(device_id=0)`, `close_device(device)` | a Tensix device through ttnn |
| `prepare_weight(device, weight, dtype="bfloat8_b", *, up=None, col_scale=False, sharded=True)` | `weight` [out, in] as a `DenseWeight` on the device; `up` makes a GLU weight (weight is the gate); `col_scale` scales each output column before the block-float rounding |
| `linear(x, weight, *, activation=None, fidelity="hifi2", out_dtype=torch.bfloat16)` | y [..., out] for x [..., in]; activation None, "silu", "swiglu" or "geglu" |
| `weight_values(weight)` | the values the device weight holds, float32 [in, out] (or gate and up) |
| `reference(x, weight, *, activation=None)` | the float64 reference: x rounded to bf16 times `weight_values` |
| `DenseWeight.deallocate()` | frees the weight's device tensors |

x and y are torch tensors; a ttnn bf16 TILE tensor given as x is used as it is and gives a ttnn result.

## Limits

- in and out multiples of 32. A shape whose buffers do not fit a core's L1 is refused with the reason.
- No column scales with a GLU weight or with float32 output.
- The kernels use tt-metal v0.81's compute API and a few tt-metal internals listed in the repository's AGENTS.md.

## Tests

`tests/test_dense_reader.py` loads the kernel with `get_kernel` and compares each output with a float64 reference, x
rounded to bf16 times the weight's own device values: relative Frobenius error below 1 % and PCC above 0.9999 for
bf16 outputs, 0.1 % for the float32 output at HiFi4, and a ttnn input against a torch input bit for bit.

```
LOCAL_KERNELS=Xylolabs/dense-reader=build pytest -s tests
```

## License

Apache License 2.0. Some files follow the structure of tt-metal files; `NOTICE.txt` in the kernel's directory names
them and keeps tt-metal's attribution, and the repository's ORIGINS.md lists where every file comes from.
