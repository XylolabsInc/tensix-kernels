# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""FLUNG-8B semi-autoregressive denoising kernels (persistent KV tail write, fused SwiGLU split, and 6-way modulation LUT unpack)."""

from .ops import flung_kv_write, flung_mod_split6, flung_swiglu_split

__all__ = ["flung_kv_write", "flung_mod_split6", "flung_swiglu_split"]
