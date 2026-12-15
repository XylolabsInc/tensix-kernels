# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""strata_moe: Zero-semaphore mixed-precision Strata MoE decode, prefill, and group router for Tensix.

Wraps `strata.strata_format`, `strata.strata_moe`, `strata.strata_moe_prefill`, and `strata.bh_group_router`
from tensix-kernels. ttnn (0.83.0) is imported lazily on the first device call; CPU format helpers run without ttnn.
"""

__all__ = [
    "all_gather_mesh",
    "bucket_local_experts",
    "ccl_mem_cfg",
    "clamped_swiglu",
    "close_device",
    "dequantize_strata_codes",
    "down",
    "fwht128",
    "fwht128_cpu",
    "fwht128_matrix",
    "fwht128_sxd",
    "gate_up",
    "gated_add",
    "moe_layer",
    "moe_layer_ep",
    "moe_layer_ep2",
    "moe_prefill_bfp4_ep",
    "moe_prefill_mckp_ep",
    "open_device",
    "pack_dense_bias_f32",
    "pack_layer",
    "pack_layer_from_bfp4_store",
    "pack_layer_from_mixed_store",
    "quantize_to_strata_codes",
    "reduce4",
    "reduce_add_mesh",
    "reduce_add_rmsnorm",
    "reduce_add_rmsnorm_mesh",
    "reduce_add_rmsnorm_v2",
    "reduce_sum_mesh",
    "sigmoid_group_router_batched",
    "sigmoid_group_router_from_logits",
    "sigmoid_group_router_fused",
    "strata_moe_layer_ref",
]


def _ttnn():
    import ttnn

    return ttnn


def _fmt():
    from ._tensix_kernels.strata import strata_format

    return strata_format


def _sm():
    from ._tensix_kernels.strata import strata_moe

    return strata_moe


def _prefill():
    from ._tensix_kernels.strata import strata_moe_prefill

    return strata_moe_prefill


def _router():
    from ._tensix_kernels.strata import bh_group_router

    return bh_group_router


def _aux():
    from ._tensix_kernels.strata import bh_fast_aux

    return bh_fast_aux


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def fwht128_cpu(x):
    """Normalized 128-point Walsh-Hadamard transform on host torch tensors."""
    return _fmt().fwht128(x)


def quantize_to_strata_codes(w_rot, code: int):
    """Quantize FWHT-rotated weights to Strata v1.2 integer codes and G=64 scales."""
    return _fmt().quantize_to_strata_codes(w_rot, code)


def dequantize_strata_codes(codes, scales_g64, code: int):
    """Dequantize Strata v1.2 integer codes and G=64 scales on host."""
    return _fmt().dequantize_strata_codes(codes, scales_g64, code)


def strata_moe_layer_ref(x, w_gu_deq, w_dn_deq, inv_sxd, ids, weights):
    """Host reference implementation of a Strata mixed-precision MoE layer."""
    return _fmt().strata_moe_layer_ref(x, w_gu_deq, w_dn_deq, inv_sxd, ids, weights)


def fwht128_matrix(device):
    """Cached normalized 128x128 Hadamard matrix on device."""
    return _sm().fwht128_matrix(device)


def fwht128(x, *, out_mem=None):
    """On-device 128-point Walsh-Hadamard transform for decode activations."""
    return _sm().fwht128(x, out_mem=out_mem)


def fwht128_sxd(x, *, out_mem=None):
    """On-device multi-row 128-point Walsh-Hadamard transform."""
    return _sm().fwht128_sxd(x, out_mem=out_mem)


def pack_layer(*args, **kwargs):
    """Pack dense expert weight tensors into Strata DRAM-sharded device buffers."""
    return _sm().pack_layer(*args, **kwargs)


def pack_layer_from_bfp4_store(*args, **kwargs):
    """Load prepacked BFP4_R expert store onto a device or mesh."""
    return _sm().pack_layer_from_bfp4_store(*args, **kwargs)


def pack_layer_from_mixed_store(*args, **kwargs):
    """Load prepacked mixed-precision Strata (MCKP) expert store onto a device or mesh."""
    return _sm().pack_layer_from_mixed_store(*args, **kwargs)


def gate_up(*args, **kwargs):
    """Zero-semaphore fused gate_up + SwiGLU decode kernel."""
    return _sm().gate_up(*args, **kwargs)


def down(*args, **kwargs):
    """Zero-semaphore fused down projection and weighted reduction decode kernel."""
    return _sm().down(*args, **kwargs)


def moe_layer(*args, **kwargs):
    """Full single-chip Strata MoE decode layer."""
    return _sm().moe_layer(*args, **kwargs)


def moe_layer_ep(*args, **kwargs):
    """Full EP1/EP2/EP4 Strata MoE decode layer with optional mesh all-reduce."""
    return _sm().moe_layer_ep(*args, **kwargs)


def moe_layer_ep2(*args, **kwargs):
    """Two-chip EP2 Strata MoE decode layer."""
    return _sm().moe_layer_ep2(*args, **kwargs)


def reduce_sum_mesh(*args, **kwargs):
    """Mesh reduction across expert-parallel chips."""
    return _sm().reduce_sum_mesh(*args, **kwargs)


def bucket_local_experts(*args, **kwargs):
    """On-device 1-core BRISC local-expert bucketer for batched prefill."""
    return _prefill().bucket_local_experts(*args, **kwargs)


def moe_prefill_bfp4_ep(*args, **kwargs):
    """Batched expert-grouped BFP4_R MoE prefill over EP1/EP2/EP4."""
    return _prefill().moe_prefill_bfp4_ep(*args, **kwargs)


def moe_prefill_mckp_ep(*args, **kwargs):
    """Batched expert-grouped mixed-precision Strata (MCKP) MoE prefill over EP1/EP2/EP4."""
    return _prefill().moe_prefill_mckp_ep(*args, **kwargs)


def sigmoid_group_router_fused(*args, **kwargs):
    """Single-row fused group-limited sigmoid top-k router."""
    return _router().sigmoid_group_router_fused(*args, **kwargs)


def sigmoid_group_router_batched(*args, **kwargs):
    """Multi-row multicore group-limited sigmoid top-k router."""
    return _router().sigmoid_group_router_batched(*args, **kwargs)


def pack_dense_bias_f32(*args, **kwargs):
    """Pack expert routing bias into dense FP32 L1 layout for fused router dispatch."""
    return _router().pack_dense_bias_f32(*args, **kwargs)


def sigmoid_group_router_from_logits(*args, **kwargs):
    """Fused 1-core sigmoid, bias addition, and group-limited top-k router directly from FP32 logits."""
    return _router().sigmoid_group_router_from_logits(*args, **kwargs)


def ccl_mem_cfg(*args, **kwargs):
    """Return the active mesh-CCL output memory config."""
    return _sm().ccl_mem_cfg(*args, **kwargs)


def all_gather_mesh(*args, **kwargs):
    """Mesh all-gather across 1x4 fabric chips."""
    return _sm().all_gather_mesh(*args, **kwargs)


def reduce_add_mesh(*args, **kwargs):
    """Fused mesh all-reduce with optional residual addition."""
    return _sm().reduce_add_mesh(*args, **kwargs)


def reduce_add_rmsnorm_mesh(*args, **kwargs):
    """Fused mesh all-reduce, residual addition, and RMSNorm."""
    return _sm().reduce_add_rmsnorm_mesh(*args, **kwargs)


def reduce4(*args, **kwargs):
    """Fused 4-chip L1 reduction with optional residual addition."""
    return _aux().reduce4(*args, **kwargs)


def reduce_add_rmsnorm(*args, **kwargs):
    """Fused multi-chip reduction, residual addition, and RMSNorm."""
    return _aux().reduce_add_rmsnorm(*args, **kwargs)


def reduce_add_rmsnorm_v2(*args, **kwargs):
    """Dual-NOC fused 4-chip reduction, residual addition, and RMSNorm."""
    return _aux().reduce_add_rmsnorm_v2(*args, **kwargs)


def clamped_swiglu(*args, **kwargs):
    """Fused SFPU clamped SwiGLU activation."""
    return _aux().clamped_swiglu(*args, **kwargs)


def gated_add(*args, **kwargs):
    """Fused L1 routed-plus-gated-shared expert addition."""
    return _aux().gated_add(*args, **kwargs)
