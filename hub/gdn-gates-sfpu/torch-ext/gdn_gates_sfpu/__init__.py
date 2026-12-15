# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""gdn_gates_sfpu: Zero-semaphore GDN/KDA recurrence, MLA pack, router, RAR-v2, and PLE-160 kernels for Tensix.

Wraps `strata.bh_fast_aux`, `strata.bh_kda_fast`, and `strata.ple_gather_160` from tensix-kernels.
ttnn (0.83.0) is imported lazily on the first device call; host packing helpers run without ttnn.
"""

__all__ = [
    "PleTable160",
    "clamped_swiglu",
    "close_device",
    "gated_add",
    "gdn_gates_fused",
    "gdn_gates_fused_sfpu",
    "glm53_mla_norms",
    "kda_fscale_concat",
    "kda_step_1pass",
    "kda_step_fused",
    "local_max16",
    "mla_prep_pack",
    "open_device",
    "pack_conv_taps_tiles",
    "pack_dt_ea_tiles",
    "pack_meta_host",
    "pack_ple_pages_160",
    "pack_rows_mla",
    "reduce4",
    "reduce_add_rmsnorm",
    "reduce_add_rmsnorm_v2",
    "softmax_topk_router",
]


def _ttnn():
    import ttnn

    return ttnn


def _aux():
    from ._tensix_kernels.strata import bh_fast_aux

    return bh_fast_aux


def _kda():
    from ._tensix_kernels.strata import bh_kda_fast

    return bh_kda_fast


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


def pack_conv_taps_tiles(*args, **kwargs):
    """Pack per-head causal conv1d taps into tile layout for fused KDA recurrence."""
    return _kda().pack_conv_taps_tiles(*args, **kwargs)


def pack_dt_ea_tiles(*args, **kwargs):
    """Pack per-head dt bias and negative A parameters into tile layout for fused KDA."""
    return _kda().pack_dt_ea_tiles(*args, **kwargs)


def kda_step_fused(*args, **kwargs):
    """Fused two-dispatch hardware-FPU KDA recurrence step and gated RMSNorm."""
    return _kda().kda_step_fused(*args, **kwargs)


def kda_step_1pass(*args, **kwargs):
    """Single-dispatch hardware-FPU KDA conv, recurrence, and gated RMSNorm."""
    return _kda().kda_step_1pass(*args, **kwargs)


def mla_prep_pack(*args, **kwargs):
    """Fused MLA Q/KV norm, RoPE, and paged cache scatter kernel."""
    return _aux().mla_prep_pack(*args, **kwargs)


def glm53_mla_norms(*args, **kwargs):
    """Fused MLA Q/KV RMSNorm dispatch helper."""
    return _aux().glm53_mla_norms(*args, **kwargs)


def pack_rows_mla(*args, **kwargs):
    """Zero-semaphore L1 row packer from flat width to per-head TILE layout."""
    return _aux().pack_rows_mla(*args, **kwargs)


def local_max16(*args, **kwargs):
    """Per-chip vocabulary shard argmax returning compact local max records."""
    return _aux().local_max16(*args, **kwargs)


def gated_add(*args, **kwargs):
    """Fused L1 routed-plus-gated-shared expert addition."""
    return _aux().gated_add(*args, **kwargs)


def clamped_swiglu(*args, **kwargs):
    """Fused SFPU clamped SwiGLU activation."""
    return _aux().clamped_swiglu(*args, **kwargs)


def reduce4(*args, **kwargs):
    """Fused 4-chip L1 reduction with optional residual addition."""
    return _aux().reduce4(*args, **kwargs)


def reduce_add_rmsnorm(*args, **kwargs):
    """Fused multi-chip reduction, residual addition, and RMSNorm."""
    return _aux().reduce_add_rmsnorm(*args, **kwargs)


def reduce_add_rmsnorm_v2(*args, **kwargs):
    """Dual-NOC fused 4-chip reduction, residual addition, and RMSNorm."""
    return _aux().reduce_add_rmsnorm_v2(*args, **kwargs)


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
