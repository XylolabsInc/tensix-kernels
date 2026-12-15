# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""ple: Per-Layer Embedding (PLE) decode kernels for Tenstorrent Tensix devices.

Wraps the `ple` package of tensix-kernels: symmetric INT2-b32 packing and gather with n-gram hashing
(`pack_ple_int2_b32_sym`, `dequant_ple_int2_b32_sym`, `pack_ple_int2_pages`, `ngram_row_ids`, `PleTable`,
`ple_gather_int2`), fused PLE gate and dilated-conv ring decode (`ple_gate_fused`, `ple_conv_ring_add_fused`), and
device-side token-ring advance (`history`, `advance`).

ttnn (0.83.0) is imported at the first call. The device kernels (`_tensix_kernels/ple/kernels/`) are compiled by
tt-metal's JIT at their first call.
"""

__all__ = [
    "PleTable",
    "advance",
    "close_device",
    "dequant_ple_int2_b32_sym",
    "history",
    "ngram_row_ids",
    "open_device",
    "pack_ple_int2_b32_sym",
    "pack_ple_int2_pages",
    "ple_conv_ring_add_fused",
    "ple_gate_fused",
    "ple_gather_int2",
]


def _ttnn():
    import ttnn

    return ttnn


def _gather():
    from ._tensix_kernels.ple import gather

    return gather


def _fused():
    from ._tensix_kernels.ple import fused

    return fused


def _tok_ring():
    from ._tensix_kernels.ple import tok_ring

    return tok_ring


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def PleTable(*args, **kwargs):
    """Device-backed INT2-b32 PLE table (ple.gather.PleTable)."""
    return _gather().PleTable(*args, **kwargs)


def pack_ple_int2_b32_sym(*args, **kwargs):
    """Quantize a BF16 embedding table to symmetric INT2-b32 packed words and scales (ple.gather.pack_ple_int2_b32_sym)."""
    return _gather().pack_ple_int2_b32_sym(*args, **kwargs)


def dequant_ple_int2_b32_sym(*args, **kwargs):
    """Dequantize symmetric INT2-b32 packed words and scales to BF16 (ple.gather.dequant_ple_int2_b32_sym)."""
    return _gather().dequant_ple_int2_b32_sym(*args, **kwargs)


def pack_ple_int2_pages(*args, **kwargs):
    """Pack INT2-b32 words and scales into DRAM page layout (ple.gather.pack_ple_int2_pages)."""
    return _gather().pack_ple_int2_pages(*args, **kwargs)


def ngram_row_ids(*args, **kwargs):
    """Compute hashed n-gram row ids for PLE lookup (ple.gather.ngram_row_ids)."""
    return _gather().ngram_row_ids(*args, **kwargs)


def ple_gather_int2(*args, **kwargs):
    """Gather and dequantize INT2-b32 PLE rows on the device (ple.gather.ple_gather_int2)."""
    return _gather().ple_gather_int2(*args, **kwargs)


def ple_gate_fused(*args, **kwargs):
    """Fused PLE key/query RMSNorm and sigmoid gate (ple.fused.ple_gate_fused)."""
    return _fused().ple_gate_fused(*args, **kwargs)


def ple_conv_ring_add_fused(*args, **kwargs):
    """Fused PLE dilated-conv ring update and residual add (ple.fused.ple_conv_ring_add_fused)."""
    return _fused().ple_conv_ring_add_fused(*args, **kwargs)


def history(*args, **kwargs):
    """Allocate a device token history ring buffer (ple.tok_ring.history)."""
    return _tok_ring().history(*args, **kwargs)


def advance(*args, **kwargs):
    """Advance the device token history ring and position counters (ple.tok_ring.advance)."""
    return _tok_ring().advance(*args, **kwargs)
