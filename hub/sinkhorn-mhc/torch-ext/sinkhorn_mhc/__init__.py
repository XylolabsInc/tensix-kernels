# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""sinkhorn_mhc: Zero-semaphore 4-stream Sinkhorn-Knopp mHC kernels for Tenstorrent Tensix devices.

Wraps `strata.bh_sinkhorn_mhc` and mHC helpers in `strata.bh_fast_aux` from tensix-kernels.
ttnn (0.83.0) is imported lazily on the first device call.
"""

__all__ = [
    "close_device",
    "glm53_mhc_collapse_fused",
    "glm53_mhc_inject_fused",
    "mhc_collapse",
    "mhc_inject",
    "mhc_inject_reduce4",
    "mhc_proj_sinkhorn",
    "mhc_rms_flat",
    "open_device",
    "sinkhorn_mhc_4x4",
    "sinkhorn_mhc_4x4_batch",
]


def _ttnn():
    import ttnn

    return ttnn


def _smhc():
    from ._tensix_kernels.strata import bh_sinkhorn_mhc

    return bh_sinkhorn_mhc


def _aux():
    from ._tensix_kernels.strata import bh_fast_aux

    return bh_fast_aux


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def sinkhorn_mhc_4x4(proj_f32_tile, params_f32_rm, *, iters: int = 20):
    """Fused 1-core BRISC 4x4 Sinkhorn-Knopp mHC projection for decode."""
    return _smhc().sinkhorn_mhc_4x4(proj_f32_tile, params_f32_rm, iters=iters)


def sinkhorn_mhc_4x4_batch(proj_f32_tile, params_f32_rm, *, T: int, iters: int = 20):
    """Multicore batched 4x4 Sinkhorn-Knopp mHC projection for prefill."""
    return _smhc().sinkhorn_mhc_4x4_batch(proj_f32_tile, params_f32_rm, T=T, iters=iters)


def glm53_mhc_collapse_fused(*args, **kwargs):
    """Fused 4-stream mHC collapse to single-stream branch input."""
    return _smhc().glm53_mhc_collapse_fused(*args, **kwargs)


def glm53_mhc_inject_fused(*args, **kwargs):
    """Fused 4-stream mHC residual injection."""
    return _smhc().glm53_mhc_inject_fused(*args, **kwargs)


def mhc_rms_flat(*args, **kwargs):
    """Fused 4-stream RMSNorm and flatten into [1, 1, 1, 4*H] BF16 TILE."""
    return _aux().mhc_rms_flat(*args, **kwargs)


def mhc_collapse(*args, **kwargs):
    """32-core FPU 4-stream mHC collapse."""
    return _aux().mhc_collapse(*args, **kwargs)


def mhc_inject(*args, **kwargs):
    """32-core FPU fused 4-stream mHC mixing and residual injection."""
    return _aux().mhc_inject(*args, **kwargs)


def mhc_inject_reduce4(*args, **kwargs):
    """Fused 4-chip branch reduction, 4-stream mHC mixing, and residual injection."""
    return _aux().mhc_inject_reduce4(*args, **kwargs)


def mhc_proj_sinkhorn(*args, **kwargs):
    """Two-dispatch mHC projection partial and FPU/fixed-point 4x4 Sinkhorn reduction."""
    return _aux().mhc_proj_sinkhorn(*args, **kwargs)
