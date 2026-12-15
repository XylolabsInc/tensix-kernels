# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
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
