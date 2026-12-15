# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Manifold Hyper-Connections (4-stream) decode kernels for Tenstorrent Tensix devices."""

from .mega import (
    mhc_mega_op,
    pack_gamma_mega,
    pack_router_mega,
    pack_w_down_mega,
    pack_w_up_mega,
)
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
    "mhc_mega_op",
    "mhc_pre",
    "mhc_up_combine",
    "pack_gamma_mega",
    "pack_router_mega",
    "pack_w_down_mega",
    "pack_w_down_splitk",
    "pack_w_up_grouped",
    "pack_w_up_mega",
]
