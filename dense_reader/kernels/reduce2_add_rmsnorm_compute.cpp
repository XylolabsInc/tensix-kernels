// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of dense_reader/fast_rmsnorm.py::reduce2_add_rmsnorm.
// Sums rank-0/rank-1 partials with BF16 rounding (matching all_reduce), optionally adds
// residual with BF16 rounding (matching ttnn.add), squares in FP32, computes rsqrt, and
// normalizes only this core's single dense tile my_pt.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_y0 = 0, cb_x = 1, cb_y1 = 2, cb_w = 3, cb_one = 4;
constexpr uint32_t cb_sq = 5, cb_rsum = 6, cb_f = 7, cb_xnew = 8;
constexpr uint32_t cb_out_x = 16, cb_out_h = 17;

ALWI void load_cb(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    constexpr bool HAS_RES = get_compile_time_arg_val(1) != 0;
    constexpr bool TWO_RANKS = get_compile_time_arg_val(2) != 0;

    const uint32_t my_pt = get_arg_val<uint32_t>(0);
    const uint32_t eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_k_bits = get_arg_val<uint32_t>(2);

    compute_kernel_hw_startup(cb_y0, TWO_RANKS ? cb_y1 : cb_one, cb_sq);

    cb_wait_front(cb_y0, NP);
    if constexpr (TWO_RANKS) {
        cb_wait_front(cb_y1, NP);
    }
    if constexpr (HAS_RES) {
        cb_wait_front(cb_x, NP);
    }

    cb_reserve_back(cb_sq, NP);
    cb_reserve_back(cb_out_x, 1);
    cb_reserve_back(cb_xnew, 1);

    // 1. s = bf16(y0 + y1); x_new = bf16(x_res + s) (or s); sq = fp32(x_new * x_new)
    // Uses FPU add_tiles when combining two CBs directly in Dst, with explicit binop_with_scalar_tile_init
    // before round_full so SFPU nearest rounding matches ttnn.add without extra unpack/copy latency.
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        if constexpr (TWO_RANKS) {
            reconfig_data_format(cb_y0, cb_y1);
            add_init(cb_y0, cb_y1);
            add_tiles(cb_y0, cb_y1, p, p, 0);
            binop_with_scalar_tile_init();
            tk::round_full(0);
            if constexpr (HAS_RES) {
                load_cb(cb_x, p, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                binop_with_scalar_tile_init();
                tk::round_full(0);
            }
        } else if constexpr (HAS_RES) {
            reconfig_data_format(cb_y0, cb_x);
            add_init(cb_y0, cb_x);
            add_tiles(cb_y0, cb_x, p, p, 0);
            binop_with_scalar_tile_init();
            tk::round_full(0);
        } else {
            load_cb(cb_y0, p, 0);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sq);
        pack_tile(1, cb_sq);
        if (p == my_pt) {
            pack_reconfig_data_format(cb_out_x);
            pack_tile(0, cb_out_x);
            pack_tile(0, cb_xnew);
        }
        tile_regs_release();
        if (p == my_pt) {
            cb_push_back(cb_out_x, 1);
            cb_push_back(cb_xnew, 1);
        }
    }
    cb_push_back(cb_sq, NP);
    cb_pop_front(cb_y0, NP);
    if constexpr (TWO_RANKS) {
        cb_pop_front(cb_y1, NP);
    }
    if constexpr (HAS_RES) {
        cb_pop_front(cb_x, NP);
    }

    // 2. Row sums: sum_p (cb_sq[p] @ cb_one) -> cb_rsum
    cb_wait_front(cb_one, 1);
    cb_wait_front(cb_sq, NP);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_sq);
    matmul_init(cb_sq, cb_one, 0);
    tile_regs_acquire();
    for (uint32_t p = 0; p < NP; ++p) {
        matmul_tiles(cb_sq, cb_one, p, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsum);
    tile_regs_release();
    cb_push_back(cb_rsum, 1);
    cb_pop_front(cb_sq, NP);

    // 3. Column sum -> inv_rms in cb_f
    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_f, 1);
    pack_reconfig_data_format(cb_f);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_k_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_f);
    tile_regs_release();
    cb_push_back(cb_f, 1);
    cb_pop_front(cb_rsum, 1);
    cb_pop_front(cb_one, 1);

    // 4. Single dense tile my_pt: h_norm = bf16(x_new * inv_rms * w) -> cb_out_h
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_xnew, 1);
    cb_wait_front(cb_w, 1);
    cb_reserve_back(cb_out_h, 1);
    pack_reconfig_data_format(cb_out_h);
    tile_regs_acquire();
    load_cb(cb_xnew, 0, 0);
    load_cb(cb_f, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    load_cb(cb_w, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_h);
    tile_regs_release();
    cb_push_back(cb_out_h, 1);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_xnew, 1);
    cb_pop_front(cb_w, 1);
}
