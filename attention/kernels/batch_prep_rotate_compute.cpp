// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"

#include "batch_prep_buffers.h"
#include "batch_prep_math.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0);
    constexpr uint32_t half = nt / 2;
    const uint32_t count = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_bridge, cb_negative, cb_half);
    cb_wait_front(cb_negative, 1);
    cb_wait_front(cb_cos, nt);
    cb_wait_front(cb_sin, nt);

    // Use the stock RoPE BF16 destination mode for both products and the final sum.
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_bridge, nt);
        mul_bcast_scalar_init(cb_bridge, cb_negative);
        pack_block(cb_half, half, [](uint32_t t) {
            mul_tiles_bcast_scalar(cb_bridge, cb_negative, t + half, 0, 0);
        });
        cb_reserve_back(cb_half, half);
        copy_init(cb_bridge);
        // Write the unnegated first half after the negated second half.
        for (uint32_t t = 0; t < half; ++t) {
            tile_regs_acquire();
            copy_tile(cb_bridge, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_half);
            tile_regs_release();
        }
        cb_push_back(cb_half, half);

        cb_wait_front(cb_half, nt);
        mul_init(cb_half, cb_sin);
        pack_block(cb_sin_term, nt, [](uint32_t t) { mul_tiles(cb_half, cb_sin, t, t, 0); });
        cb_pop_front(cb_half, nt);

        mul_init(cb_bridge, cb_cos);
        pack_block(cb_cos_term, nt, [](uint32_t t) { mul_tiles(cb_bridge, cb_cos, t, t, 0); });
        cb_pop_front(cb_bridge, nt);

        cb_wait_front(cb_sin_term, nt);
        cb_wait_front(cb_cos_term, nt);
        add_init(cb_cos_term, cb_sin_term);
        pack_block(cb_out, nt, [](uint32_t t) { add_tiles(cb_cos_term, cb_sin_term, t, t, 0); });
        cb_pop_front(cb_cos_term, nt);
        cb_pop_front(cb_sin_term, nt);
    }
    cb_pop_front(cb_cos, nt);
    cb_pop_front(cb_sin, nt);
    cb_pop_front(cb_negative, 1);
}
