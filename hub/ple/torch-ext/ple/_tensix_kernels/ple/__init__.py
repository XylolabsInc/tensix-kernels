# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Per-Layer Embedding (PLE) kernels for Tensix: INT2-b32 and BFP4 gather, fused gate and dilated-conv ring decode, and device
token-ring advance."""

from .fused import ple_conv_ring_add_fused, ple_gate_fused
from .gather import (
    PleTable,
    dequant_ple_int2_b32_sym,
    ngram_row_ids,
    pack_ple_bfp4_pages,
    pack_ple_int2_b32_sym,
    pack_ple_int2_pages,
    ple_gather_int2,
    unpack_ple_bfp4_pages,
)
from .tok_ring import advance, history, merge_advance

__all__ = [
    "PleTable",
    "advance",
    "dequant_ple_int2_b32_sym",
    "history",
    "merge_advance",
    "ngram_row_ids",
    "pack_ple_bfp4_pages",
    "pack_ple_int2_b32_sym",
    "pack_ple_int2_pages",
    "ple_conv_ring_add_fused",
    "ple_gate_fused",
    "ple_gather_int2",
    "unpack_ple_bfp4_pages",
]
