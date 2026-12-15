// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of dense_reader/fast_rmsnorm.py::reduce2_unpack.
// Adds rank-0 and rank-1 tiles with BF16 rounding (matching all_reduce).

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_binary.h"

constexpr uint32_t cb_y0 = 0, cb_y1 = 1, cb_out = 16;

void kernel_main() {
    const uint32_t n_own = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_y0, cb_y1, cb_out);
    cb_wait_front(cb_y0, n_own);
    cb_wait_front(cb_y1, n_own);
    cb_reserve_back(cb_out, n_own);
    reconfig_data_format(cb_y0, cb_y1);
    pack_reconfig_data_format(cb_out);

    for (uint32_t i = 0; i < n_own; ++i) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_y0);
        copy_init(cb_y0);
        copy_tile(cb_y0, i, 0);
        reconfig_data_format_srca(cb_y1);
        copy_init(cb_y1);
        copy_tile(cb_y1, i, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }

    cb_push_back(cb_out, n_own);
    cb_pop_front(cb_y0, n_own);
    cb_pop_front(cb_y1, n_own);
}
