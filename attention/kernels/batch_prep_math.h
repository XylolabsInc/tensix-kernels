// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "api/compute/common.h"

// Compute a row block in natural tensor tile order, keeping the pack boundary at each stage.
template <typename Op>
ALWI void pack_block(uint32_t dst, uint32_t count, Op op) {
    cb_reserve_back(dst, count);
    pack_reconfig_data_format(dst);
    for (uint32_t i = 0; i < count; ++i) {
        tile_regs_acquire();
        op(i);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, dst);
        tile_regs_release();
    }
    cb_push_back(dst, count);
}
