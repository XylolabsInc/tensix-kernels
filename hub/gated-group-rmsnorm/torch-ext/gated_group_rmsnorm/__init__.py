# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""gated-group-rmsnorm: zero-semaphore per-group decode gated group RMSNorm for Tenstorrent Tensix devices.

Computes `rms_norm_g(y * silu(z), eps) * weight` on one row (`[1, 1, 1, K]`, split into `groups` groups where
`K % (32 * groups) == 0`) with one independent worker core per group, FP32 SiLU, HiFi4 sum-of-squares reduction,
FP32 rsqrt, and single BF16 rounding.

The functions take and return torch tensors and convert to and from ttnn tensors on the device inside; ttnn tensors
given as y, z, weight are used as they are and a ttnn tensor is returned. ttnn (0.83.0) is imported at the first call.
The device kernels (`_tensix_kernels/dense_reader/kernels/`) are compiled by tt-metal's JIT at their first call.
"""

import torch

__all__ = [
    "close_device",
    "gated_group_rmsnorm",
    "open_device",
    "reference",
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


def gated_group_rmsnorm(y, z, weight, groups: int, eps: float = 1e-5, *, device=None):
    """Compute `rms_norm_g(y * silu(z), eps) * weight` for one token row on the device.
    y, z, weight: [..., K] torch tensors (1 row, K divisible by 32 * groups) or bf16 TILE ttnn tensors [1, 1, 1, K]."""
    ttnn, impl = _ttnn(), _impl()
    to_torch = isinstance(y, torch.Tensor)
    tmp = []
    if to_torch:
        if device is None:
            raise ValueError("gated-group-rmsnorm: torch inputs require device=")
        lead = tuple(y.shape[:-1])
        k = y.shape[-1]
        if y.numel() != k or k % (32 * groups):
            raise ValueError(f"gated-group-rmsnorm: shape {list(y.shape)} must be one row with K % (32 * groups) == 0")
        ty = ttnn.from_torch(
            y.reshape(1, 1, 1, k).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        tz = ttnn.from_torch(
            z.reshape(1, 1, 1, k).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        tw = ttnn.from_torch(
            weight.reshape(1, 1, 1, k).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        tmp += [ty, tz, tw]
    else:
        ty, tz, tw = y, z, weight
        k = y.shape[-1]
    out = impl.gated_group_rmsnorm(ty, tz, tw, groups, eps=eps)
    for t in tmp:
        ttnn.deallocate(t)
    if not to_torch:
        return out
    res = ttnn.to_torch(out).to(torch.bfloat16)
    ttnn.deallocate(out)
    return res.reshape(-1, k)[0].reshape(*lead, k)


def reference(y: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, groups: int, eps: float = 1e-5) -> torch.Tensor:
    """Float64 host reference for gated_group_rmsnorm."""
    yb = y.to(torch.bfloat16).double()
    zb = z.to(torch.bfloat16).double()
    wb = weight.to(torch.bfloat16).double()
    lead = yb.shape[:-1]
    k = yb.shape[-1]
    gated = (yb * torch.nn.functional.silu(zb)).reshape(*lead, groups, k // groups)
    inv_rms = torch.rsqrt(gated.square().mean(dim=-1, keepdim=True) + eps)
    return (gated * inv_rms).reshape(*lead, k) * wb
