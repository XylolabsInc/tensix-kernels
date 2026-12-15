// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// V compute of attention/prep_kv.py: repacks DT bf16 value tiles in cb_x to bfloat8_b in cb_b8.

#pragma GCC optimize("O2")

#include "dense_ops.h"

void kernel_main() {
    constexpr uint32_t cb_x = 0, cb_b8 = 17;
    constexpr uint32_t DT = get_compile_time_arg_val(0);

    compute_kernel_hw_startup(cb_x, cb_x, cb_b8);
    copy_init(cb_x);
    cb_wait_front(cb_x, DT);
    cb_reserve_back(cb_b8, DT);
#ifdef PREP_KV_BATCH4
    for (uint32_t t0 = 0; t0 < DT; t0 += 4u) {
        const uint32_t m = (DT - t0 < 4u) ? (DT - t0) : 4u;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            copy_tile(cb_x, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, cb_b8);
        }
        tile_regs_release();
    }
#else
    for (uint32_t t = 0; t < DT; ++t) {
        tile_regs_acquire();
        copy_tile(cb_x, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_b8);
        tile_regs_release();
    }
#endif
    cb_push_back(cb_b8, DT);
    cb_pop_front(cb_x, DT);
}
