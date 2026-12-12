# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""gdn_gates_sfpu: Zero-semaphore GDN SFPU gates, KDA f-scale, softmax router, and PLE-160 gather for Tensix.

Wraps `strata.bh_fast_aux` and `strata.ple_gather_160` from tensix-kernels.
ttnn (0.83.0) is imported lazily on the first device call; host PLE packing helpers run without ttnn.
"""

__all__ = [
    "PleTable160",
    "close_device",
    "gdn_gates_fused",
    "gdn_gates_fused_sfpu",
    "kda_fscale_concat",
    "open_device",
    "pack_meta_host",
    "pack_ple_pages_160",
    "softmax_topk_router",
]


def _ttnn():
    import ttnn

    return ttnn


def _aux():
    from ._tensix_kernels.strata import bh_fast_aux

    return bh_fast_aux


def _ple160():
    from ._tensix_kernels.strata import ple_gather_160

    return ple_gather_160


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def gdn_gates_fused(*args, **kwargs):
    """BRISC fused GDN decay and beta gate computation."""
    return _aux().gdn_gates_fused(*args, **kwargs)


def gdn_gates_fused_sfpu(*args, **kwargs):
    """SFPU-accelerated fused GDN decay and beta gate computation."""
    return _aux().gdn_gates_fused_sfpu(*args, **kwargs)


def kda_fscale_concat(*args, **kwargs):
    """Fused KDA f-scale and 4-way concatenation kernel."""
    return _aux().kda_fscale_concat(*args, **kwargs)


def softmax_topk_router(*args, **kwargs):
    """Zero-semaphore softmax top-k MoE router."""
    return _aux().softmax_topk_router(*args, **kwargs)


def pack_ple_pages_160(codes_u8, scales_u16, is_int4: bool):
    """Pack raw INT4/INT2 PLE-160 codes and BF16 scales into uint32 SOA pages."""
    return _ple160().pack_ple_pages_160(codes_u8, scales_u16, is_int4)


def pack_meta_host(multipliers, vocab_sizes, offsets):
    """Pack 320 B PLE-160 n-gram hash metadata into a [1, 80] int32 tensor."""
    return _ple160().pack_meta_host(multipliers, vocab_sizes, offsets)


class PleTable160:
    """Lazy proxy exposing `strata.ple_gather_160.PleTable160` without importing ttnn at module load."""

    def __new__(cls, *args, **kwargs):
        return _ple160().PleTable160(*args, **kwargs)

    @classmethod
    def from_store(cls, *args, **kwargs):
        return _ple160().PleTable160.from_store(*args, **kwargs)
