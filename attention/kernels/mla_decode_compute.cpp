// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "mla_decode_rope.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t SB = get_compile_time_arg_val(2);
    constexpr bool QUERY = get_compile_time_arg_val(3) != 0;

    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_init(0, 1, 0);
    cb_wait_front(0, KT);
    cb_wait_front(1, KT * SB);
    cb_reserve_back(16, SB);
    tile_regs_acquire();
    for (uint32_t k = 0; k < KT; ++k) {
        for (uint32_t j = 0; j < SB; ++j) {
            matmul_tiles(0, 1, k, k * SB + j, j);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < SB; ++j) {
        pack_tile(j, 16);
    }
    tile_regs_release();
    cb_push_back(16, SB);
    cb_pop_front(0, KT);
    cb_pop_front(1, KT * SB);
    if constexpr (QUERY) {
        if (get_arg_val<uint32_t>(0) == 0) {
            rotate_pair();
        }
    }
}
