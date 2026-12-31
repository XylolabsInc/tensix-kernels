---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# sinkhorn-mhc-Tenstorrent-Tensix

Zero-semaphore 4-stream Sinkhorn-Knopp manifold Hyper-Connections (mHC) kernels for Tenstorrent Tensix devices:
single-row and batched 4x4 Sinkhorn projection (`sinkhorn_mhc_4x4`, `sinkhorn_mhc_4x4_batch`), fused RMS-flatten
(`mhc_rms_flat`), fused projection and FPU/fixed-point Sinkhorn reduction (`mhc_proj_sinkhorn`), and FPU/BRISC
stream collapse and residual injection (`mhc_collapse`, `mhc_inject`, `mhc_inject_reduce4`,
`glm53_mhc_collapse_fused`, `glm53_mhc_inject_fused`), from the `strata` package of
[tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- Hidden dimension `H` a multiple of 32 with 4 hyper-streams (`hc=4`).

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
from kernels import get_kernel

sinkhorn_mhc = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = sinkhorn_mhc.open_device(0)
pre, post, comb = sinkhorn_mhc.sinkhorn_mhc_4x4(proj_f32_tile, params_f32_rm, iters=20)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `sinkhorn_mhc_4x4(proj_f32_tile, params_f32_rm, *, iters=20)` | `[1,1,1,32]` FP32 TILE and params | `(pre, post, comb)` BF16 TILE | Single-row 4x4 Sinkhorn-Knopp mHC projection |
| `sinkhorn_mhc_4x4_batch(proj_f32_tile, params_f32_rm, *, T, iters=20)` | batched `[1,1,T,32]` FP32 TILE | `(pre, post, comb)` BF16 TILE | Multicore batched 4x4 Sinkhorn-Knopp projection |
| `mhc_rms_flat(hyper_4xh, *, eps=1e-20)` | `[1,1,4,H]` BF16 TILE | `[1,1,1,4*H]` BF16 TILE | Fused 4-stream RMSNorm and stream flatten |
| `mhc_proj_sinkhorn(hyper_4xh, phi_w, params_rm, *, eps=1e-20, iters=20)` | hyper streams, projection weight, params | `(pre, post, comb)` BF16 TILE | Two-dispatch projection and fixed-point Sinkhorn reduction |
| `mhc_collapse(pre_row, hyper_4xh)` | pre weights and `[1,1,4,H]` streams | `[1,1,1,H]` BF16 TILE | 32-core FPU 4-stream collapse |
| `mhc_inject(hyper_4xh, branch, post_col, comb_t)`, `mhc_inject_reduce4(...)` | streams, branch output (or 4-chip gather), post/comb weights | `[1,1,4,H]` BF16 TILE | FPU fused stream mixing and residual inject (with optional 4-chip reduction) |
| `glm53_mhc_collapse_fused(...)`, `glm53_mhc_inject_fused(...)` | hyper streams and mHC coefficients | BF16 TILE | Trace-safe BRISC 4-stream collapse and residual inject |

## Supported dtypes

- Hyper-streams and outputs: bf16; internal projections, RMSNorm, and Sinkhorn iterations in fp32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
