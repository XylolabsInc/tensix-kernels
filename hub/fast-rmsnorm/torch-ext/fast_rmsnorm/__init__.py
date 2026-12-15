# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""fast-rmsnorm: single-dispatch multi-core decode RMSNorm for Tenstorrent Tensix devices.

Computes `rms_norm(x, weight, eps) * scalar + residual` on a single token row (`[1, 1, 1, K]`, `K % 32 == 0`) with
FP32 sum-of-squares reduction, optional BF16 gamma weight, optional BF16 or FP32 residual addition, post-norm scalar,
and BF16 or FP32 output.

The functions take and return torch tensors and convert to and from ttnn tensors on the device inside; a ttnn tensor
given as x is used as it is and a ttnn tensor is returned. ttnn (0.83.0) is imported at the first call. The device
kernels (`_tensix_kernels/dense_reader/kernels/`) are compiled by tt-metal's JIT at their first call.
"""

from typing import Optional

import torch

__all__ = [
    "close_device",
    "open_device",
    "reference",
    "rms_norm",
]


def _ttnn():
    import ttnn

    return ttnn


def _impl():
    from ._tensix_kernels.dense_reader import fast_rmsnorm as impl

    return impl


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def rms_norm(
    x,
    weight=None,
    eps: float = 1e-6,
    *,
    device=None,
    residual=None,
    scalar: float = 1.0,
    out_dtype: torch.dtype = torch.bfloat16,
    cores: int = 16,
):
    """Single-row decode RMSNorm on the device. x: [..., K] torch tensor (1 row, K % 32 == 0) or bf16 TILE ttnn tensor
    [1, 1, 1, K]. weight: optional [K] torch tensor or ROW_MAJOR bf16 ttnn tensor [1, 1, K // 32, 32]. residual:
    optional [..., K] bf16/fp32 torch tensor or TILE ttnn tensor. Returns bf16 or float32 (torch for torch x, else
    ttnn)."""
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"fast-rmsnorm: out_dtype {out_dtype}")
    ttnn, impl = _ttnn(), _impl()
    to_torch = isinstance(x, torch.Tensor)
    tmp = []
    if to_torch:
        if device is None:
            raise ValueError("fast-rmsnorm: torch input x requires device=")
        lead = tuple(x.shape[:-1])
        k = x.shape[-1]
        if x.numel() != k or k % 32:
            raise ValueError(f"fast-rmsnorm: x shape {list(x.shape)} must be one row with K % 32 == 0")
        tx = ttnn.from_torch(
            x.reshape(1, 1, 1, k).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        tmp.append(tx)
    else:
        tx = x
        device = x.device()
        k = x.shape[-1]
    tw = weight
    if isinstance(weight, torch.Tensor):
        tw = ttnn.from_torch(
            weight.reshape(1, 1, k // 32, 32).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
        )
        tmp.append(tw)
    tres = residual
    if isinstance(residual, torch.Tensor):
        rdt = ttnn.float32 if residual.dtype == torch.float32 else ttnn.bfloat16
        tres = ttnn.from_torch(
            residual.reshape(1, 1, 1, k).to(torch.float32 if rdt == ttnn.float32 else torch.bfloat16),
            dtype=rdt,
            layout=ttnn.TILE_LAYOUT,
            device=device,
        )
        tmp.append(tres)
    y = impl.rms_norm(
        tx,
        tw,
        eps,
        cores=cores,
        residual=tres,
        scalar=scalar,
        out_dtype=ttnn.float32 if out_dtype == torch.float32 else None,
    )
    for t in tmp:
        ttnn.deallocate(t)
    if not to_torch:
        return y
    out = ttnn.to_torch(y).to(out_dtype)
    ttnn.deallocate(y)
    return out.reshape(-1, k)[0].reshape(*lead, k)


def reference(
    x: torch.Tensor,
    weight: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    *,
    residual: Optional[torch.Tensor] = None,
    scalar: float = 1.0,
) -> torch.Tensor:
    """Float64 host reference for rms_norm."""
    xb = x.to(torch.bfloat16).double()
    rms = torch.rsqrt((xb * xb).mean(dim=-1, keepdim=True) + eps)
    y = xb * rms
    if weight is not None:
        y = y * weight.to(torch.bfloat16).double()
    if scalar != 1.0:
        y = y * float(scalar)
    if residual is not None:
        r = residual.double() if residual.dtype == torch.float32 else residual.to(torch.bfloat16).double()
        y = y + r
    return y
