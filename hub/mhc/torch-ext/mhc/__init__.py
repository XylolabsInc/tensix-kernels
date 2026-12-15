# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""mhc: 4-stream manifold Hyper-Connections (mHC) decode kernels for Tenstorrent Tensix devices.

Wraps the `mhc` package of tensix-kernels: Sinkhorn-projected stream mixing (`mhc_pre`, `mhc_inject_pre`), split-K
down/up stream residual merge (`pack_w_down_splitk`, `pack_w_up_grouped`, `mhc_down_mid`, `mhc_up_combine`,
`mhc_down_up`), and single-dispatch `mhc_mega_op` with compact gamma packing and optional fused MoE routing.

ttnn (0.83.0) is imported at the first call. The device kernels (`_tensix_kernels/mhc/kernels/`) are compiled by
tt-metal's JIT at their first call.
"""

__all__ = [
    "close_device",
    "mhc_down_mid",
    "mhc_down_up",
    "mhc_inject_pre",
    "mhc_mega_op",
    "mhc_pre",
    "mhc_up_combine",
    "open_device",
    "pack_gamma_mega",
    "pack_router_mega",
    "pack_w_down_mega",
    "pack_w_down_splitk",
    "pack_w_up_grouped",
    "pack_w_up_mega",
]


def _ttnn():
    import ttnn

    return ttnn


def _mhc4():
    from ._tensix_kernels.mhc import mhc4

    return mhc4


def _mega():
    from ._tensix_kernels.mhc import mega

    return mega


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def pack_w_down_splitk(*args, **kwargs):
    """Pack [4 * H, N] down-projection weights for split-K mHC (mhc.mhc4.pack_w_down_splitk)."""
    return _mhc4().pack_w_down_splitk(*args, **kwargs)


def pack_w_up_grouped(*args, **kwargs):
    """Pack [lowrank, 4 * H] up-projection weights for mHC (mhc.mhc4.pack_w_up_grouped)."""
    return _mhc4().pack_w_up_grouped(*args, **kwargs)


def mhc_pre(*args, **kwargs):
    """Pre-norm across 4 hyper-streams (mhc.mhc4.mhc_pre)."""
    return _mhc4().mhc_pre(*args, **kwargs)


def mhc_inject_pre(*args, **kwargs):
    """Inject branch output into hyper-streams and pre-norm for next block (mhc.mhc4.mhc_inject_pre)."""
    return _mhc4().mhc_inject_pre(*args, **kwargs)


def mhc_down_mid(*args, **kwargs):
    """Split-K down-projection and stream mixing mid stage (mhc.mhc4.mhc_down_mid)."""
    return _mhc4().mhc_down_mid(*args, **kwargs)


def mhc_up_combine(*args, **kwargs):
    """Grouped up-projection and residual combine stage (mhc.mhc4.mhc_up_combine)."""
    return _mhc4().mhc_up_combine(*args, **kwargs)


def mhc_down_up(*args, **kwargs):
    """Fused down-projection and up-combine stage (mhc.mhc4.mhc_down_up)."""
    return _mhc4().mhc_down_up(*args, **kwargs)


def pack_w_down_mega(*args, **kwargs):
    """Pack down and combine weights for single-dispatch mhc_mega_op (mhc.mega.pack_w_down_mega)."""
    return _mega().pack_w_down_mega(*args, **kwargs)


def pack_w_up_mega(*args, **kwargs):
    """Pack up weights for single-dispatch mhc_mega_op (mhc.mega.pack_w_up_mega)."""
    return _mega().pack_w_up_mega(*args, **kwargs)


def pack_gamma_mega(*args, **kwargs):
    """Pack 4-stream gamma vectors for single-dispatch mhc_mega_op (mhc.mega.pack_gamma_mega)."""
    return _mega().pack_gamma_mega(*args, **kwargs)


def pack_router_mega(*args, **kwargs):
    """Pack MoE router and shared-gate weights for fused routing in mhc_mega_op (mhc.mega.pack_router_mega)."""
    return _mega().pack_router_mega(*args, **kwargs)


def mhc_mega_op(*args, **kwargs):
    """Single-dispatch 4-stream mHC mega-kernel with optional fused MoE router (mhc.mega.mhc_mega_op)."""
    return _mega().mhc_mega_op(*args, **kwargs)
