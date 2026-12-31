---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# mhc-Tenstorrent-Tensix

4-stream manifold Hyper-Connections (mHC) decode kernels for Tenstorrent Tensix devices: Sinkhorn-projected stream
mixing (`mhc_pre`, `mhc_inject_pre`), fused `down_proj` and stream residual merge (`mhc_down_up`, `mhc_down_mid`,
`mhc_up_combine`), and single-dispatch `mhc_mega_op` with compact gamma packing and optional fused MoE routing, from
the `mhc` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- Hidden dimension `H` and `lowrank` multiples of 32.

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
from kernels import get_kernel

mhc = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = mhc.open_device(0)
normed = mhc.mhc_pre(hyper, gamma, eps=1e-6)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `pack_w_down_splitk(device, w_down_t, dtype, *, banks=None, cores_per_bank=2, max_banks=None)` | `w_down_t [4*H, N]`; `dtype` | DRAM-sharded ttnn tensor | Pack down-projection weights for split-K mHC |
| `pack_w_up_grouped(device, w_up_t, dtype, *, banks=None, max_banks=None)` | `w_up_t [lowrank, 4*H]`; `dtype` | DRAM-sharded ttnn tensor | Pack up-projection weights for mHC |
| `mhc_pre(hyper, gamma, *, eps=1e-6, out_mem=None)` | `hyper`, `gamma` bf16 TILE | `normed` bf16 TILE | Pre-norm across 4 hyper-streams |
| `mhc_inject_pre(hyper, branch_out, inject_col, gamma_next, *, eps=1e-6, ...)` | ttnn bf16 TILE tensors | `(hyper_next, normed)` | Inject branch output and pre-norm next layer |
| `mhc_down_mid(...)`, `mhc_up_combine(...)`, `mhc_down_up(...)` | ttnn tensors and packed weights | updated stream tensors | Staged or fused down/up mHC residual merge |
| `pack_w_down_mega(...)`, `pack_w_up_mega(...)`, `pack_gamma_mega(...)`, `pack_router_mega(...)` | host weights and device | packed mega tensors | Prepare weights and compact gamma for `mhc_mega_op` |
| `mhc_mega_op(hyper, gamma, w_down_sk, w_up_grp, ...)` | ttnn tensors and packed weights | updated streams (and optional router outputs) | Single-dispatch 4-stream mHC mega-kernel |

## Supported dtypes

- Weights: `bfloat4_b`, `bfloat8_b` or `bfloat16`.
- Stream activations and gamma: bf16; internal reductions in fp32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
