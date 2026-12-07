# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Manifold Hyper-Connections (4-stream) decode kernels for Tenstorrent Tensix devices."""

from .mhc4 import (
    mhc_down_mid,
    mhc_down_up,
    mhc_inject_pre,
    mhc_pre,
    mhc_up_combine,
    pack_w_down_splitk,
    pack_w_up_grouped,
)

__all__ = [
    "mhc_down_mid",
    "mhc_down_up",
    "mhc_inject_pre",
    "mhc_pre",
    "mhc_up_combine",
    "pack_w_down_splitk",
    "pack_w_up_grouped",
]
