// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/compute/bcast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"

#include "batch_prep_buffers.h"
#include "batch_prep_math.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0);
    constexpr uint32_t inv_dim = get_compile_time_arg_val(1);
    const uint32_t count = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    cb_wait_front(cb_scaler, 1);
    cb_wait_front(cb_eps, 1);

    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_x, nt);
        reconfig_data_format(cb_x, cb_x);
        mul_init(cb_x, cb_x);
        pack_block(cb_sq, nt, [](uint32_t t) { mul_tiles(cb_x, cb_x, t, t, 0); });

        // The stock whole-row RMSNorm uses FPU reduction, FP32 buffers and a column factor.
        cb_wait_front(cb_sq, nt);
        reconfig_data_format(cb_scaler, cb_sq);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, cb_mean);
        pack_block(cb_mean, 1, [](uint32_t) {
            for (uint32_t t = 0; t < nt; ++t) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_sq, cb_scaler, t, 0, 0);
            }
            reduce_uninit();
            binop_with_scalar_tile_init();
            mul_unary_tile(0, inv_dim);
        });
        cb_pop_front(cb_sq, nt);

        cb_wait_front(cb_mean, 1);
        reconfig_data_format(cb_mean, cb_eps);
        add_init(cb_mean, cb_eps);
        pack_block(cb_factor, 1, [](uint32_t) {
            add_tiles(cb_mean, cb_eps, 0, 0, 0);
            rsqrt_tile_init();
            rsqrt_tile(0);
        });
        cb_pop_front(cb_mean, 1);

        cb_wait_front(cb_factor, 1);
        reconfig_data_format(cb_x, cb_factor);
        mul_bcast_cols_init(cb_x, cb_factor);
        pack_block(cb_scaled, nt, [](uint32_t t) { mul_tiles_bcast_cols(cb_x, cb_factor, t, 0, 0); });
        cb_pop_front(cb_x, nt);
        cb_pop_front(cb_factor, 1);

        cb_wait_front(cb_scaled, nt);
        cb_wait_front(cb_gamma, nt);
        reconfig_data_format(cb_scaled, cb_gamma);
        mul_bcast_rows_init(cb_scaled, cb_gamma);
        pack_block(cb_norm, nt, [](uint32_t t) { mul_tiles_bcast_rows(cb_scaled, cb_gamma, t, t, 0); });
        cb_pop_front(cb_scaled, nt);
        cb_pop_front(cb_gamma, nt);
    }
    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_eps, 1);
}
