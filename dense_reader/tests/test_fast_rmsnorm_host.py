# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Host-only (0-chip) unit tests for dense_reader/fast_rmsnorm.py."""

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dense_reader import fast_rmsnorm as frms  # noqa: E402


def test_bits_ieee754():
    assert frms._bits(1.0) == 0x3F800000
    assert frms._bits(1e-5) == struct.unpack("<I", struct.pack("<f", 1e-5))[0]


def test_kernel_sources_inline_cleanly():
    for name in ("fast_rmsnorm_reader.cpp", "fast_rmsnorm_compute.cpp", "fast_rmsnorm_writer.cpp"):
        src = frms._source(name)
        assert "kernel_main()" in src
        assert '#include "dense_ops.h"' not in src


def test_residual_add_precedes_post_scalar():
    """Fused residual+scalar must compute (rmsnorm(x) + residual) * scalar, not rmsnorm(x) * scalar + residual."""
    src = frms._source("fast_rmsnorm_compute.cpp")
    else_branch = src.split("} else {", 1)[1]
    res_pos = else_branch.index("if constexpr (HAS_RES)")
    sc_pos = else_branch.index("if (use_sc)")
    assert res_pos < sc_pos, "HAS_RES must execute before post-residual scalar multiplication"
