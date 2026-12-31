---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# fast-linear-Tenstorrent-Tensix

A subblock-major TRID-ring linear operator for Tenstorrent Tensix devices (`y = x @ W^T`, optional fused residual add,
SwiGLU, GeGLU, or ReLU-squared activation, decode and K-chunked M-blocked prefill over the same packed DRAM layout,
and multi-chip mesh packing), from `dense_reader/fast_linear.py` in
[tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- W [out, in] with `in` a multiple of 32.

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
import torch
from kernels import get_kernel

fast_linear = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = fast_linear.open_device(0)
w = fast_linear.pack_weight(device, torch.randn(4096, 2048) * 0.02, "bfloat4_b")
y = fast_linear.matmul(torch.randn(1, 2048), w)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `pack_weight(device, weight, dtype="bfloat4_b", *, glu_up=None, sbw=None, banks=None, max_banks=None, mesh_chips=1, mesh_axis="col")` | weight, glu_up: float [out, in]; dtype `bfloat4_b`, `bfloat8_b` or `bfloat16` | `FastWeight` | Pack weight tiles in subblock-major DRAM layout |
| `matmul(x, weight, *, residual=None, glu_act=None, fidelity="hifi4", out_dtype=torch.bfloat16, scale_tensor=None, scale_col=0)` | x: float [..., in] or ttnn bf16 TILE; glu_act `None`, `"swiglu"`, `"geglu"` or `"relu2"` | y: bf16 or float32 [..., out] | Decode or prefill matmul with optional fused epilogue |
| `weight_values(weight)` | `FastWeight` | float32 [out, in] or (gate, up) | Unpack device weight values to host float32 |
| `reference(x, weight, *, residual=None, glu_act=None)` | x: float [..., in]; `FastWeight` | float64 [..., out] | Float64 host reference of `matmul` |
| `FastWeight.deallocate()` | none | None | Free the weight's device tensor |

## Supported dtypes

- Weight: `bfloat4_b`, `bfloat8_b` or `bfloat16`.
- x: bf16; accumulation in fp32.
- y: bf16 or float32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
