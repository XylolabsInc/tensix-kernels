// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "dense_ops.h"
#include "api/compute/eltwise_unary/negative.h"

constexpr uint32_t cb_rot = 2, cb_cos = 3, cb_sin = 4, cb_neg = 5, cb_rope_out = 17;

inline void rotate_pair() {
    cb_wait_front(cb_rot, 2);
    cb_wait_front(cb_cos, 2);
    cb_wait_front(cb_sin, 2);

    cb_reserve_back(cb_neg, 1);
    pack_reconfig_data_format(cb_neg);
    copy_init(cb_sin);
    tile_regs_acquire();
    copy_tile(cb_sin, 0, 0);
    negative_tile_init();
    negative_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_neg);
    tile_regs_release();
    cb_push_back(cb_neg, 1);
    cb_wait_front(cb_neg, 1);

    cb_reserve_back(cb_rope_out, 2);
    pack_reconfig_data_format(cb_rope_out);
    for (uint32_t t = 0; t < 2; ++t) {
        tile_regs_acquire();
        mul_bcast_rows_init(cb_rot, cb_cos);
        mul_tiles_bcast_rows(cb_rot, cb_cos, t, t, 0);
        const uint32_t s = t == 0 ? cb_neg : cb_sin;
        mul_bcast_rows_init(cb_rot, s);
        mul_tiles_bcast_rows(cb_rot, s, 1 - t, t, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rope_out);
        tile_regs_release();
    }
    cb_push_back(cb_rope_out, 2);
    cb_pop_front(cb_neg, 1);
    cb_pop_front(cb_rot, 2);
    cb_pop_front(cb_cos, 2);
    cb_pop_front(cb_sin, 2);
}
