// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reduce four BF16 partials, apply post-RMSNorm + FP32 residual + optional FP32 layer_scalar
// without intermediate BF16 rounding (matching fast_rmsnorm OUT_FP32=1), then apply pre-RMSNorm.
// CBs 2 (cb_res), 9 (cb_f), and 12 (cb_xnew) are configured with UnpackToDestFp32.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_y0 = 0, cb_y1 = 1, cb_res = 2;
constexpr uint32_t cb_y2 = 3, cb_y3 = 4, cb_wpost = 5, cb_one = 6;
constexpr uint32_t cb_sq = 7, cb_rsum = 8, cb_f = 9, cb_s = 10;
constexpr uint32_t cb_wpre = 11, cb_xnew = 12;
constexpr uint32_t cb_out_x = 16, cb_out_h = 17;

ALWI void load_cb(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    constexpr bool HAS_SCALAR = get_compile_time_arg_val(1) != 0;

    const uint32_t my_pt = get_arg_val<uint32_t>(0);
    const uint32_t post_eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_k_bits = get_arg_val<uint32_t>(2);
    const uint32_t pre_eps_bits = get_arg_val<uint32_t>(3);
    const uint32_t scalar_bits = get_arg_val<uint32_t>(4);

    compute_kernel_hw_startup(cb_y0, cb_y1, cb_sq);

    cb_wait_front(cb_y0, NP);
    cb_wait_front(cb_y1, NP);
    cb_wait_front(cb_y2, NP);
    cb_wait_front(cb_y3, NP);
    cb_reserve_back(cb_sq, NP);
    cb_reserve_back(cb_s, NP);

    // 1. s[p] = bf16((y0[p] + y1[p]) + (y2[p] + y3[p])), sq[p] = fp32(s[p]^2)
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        reconfig_data_format(cb_y0, cb_y1);
        add_init(cb_y0, cb_y1, false);
        add_tiles(cb_y0, cb_y1, p, p, 0);
        reconfig_data_format(cb_y2, cb_y3);
        add_init(cb_y2, cb_y3, true);
        add_tiles(cb_y2, cb_y3, p, p, 0);
        binop_with_scalar_tile_init();
        tk::round_full(0);
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sq);
        pack_tile(1, cb_sq);
        pack_reconfig_data_format(cb_s);
        pack_tile(0, cb_s);
        tile_regs_release();
    }
    cb_push_back(cb_sq, NP);
    cb_push_back(cb_s, NP);
    cb_pop_front(cb_y0, NP);
    cb_pop_front(cb_y1, NP);
    cb_pop_front(cb_y2, NP);
    cb_pop_front(cb_y3, NP);

    // 2. Row sums of s^2 -> cb_rsum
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

    // 3. Column sum -> inv_rms_post in cb_f, keeping cb_one for the pre norm
    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_f, 1);
    pack_reconfig_data_format(cb_f);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_k_bits);
    add_unary_tile(0, post_eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_f);
    tile_regs_release();
    cb_push_back(cb_f, 1);
    cb_pop_front(cb_rsum, 1);

    // 4. Full-FP32 post-norm + FP32 residual + optional FP32 scalar -> x_new (FP32) and x_new^2.
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_s, NP);
    cb_wait_front(cb_wpost, NP);
    cb_wait_front(cb_res, NP);
    cb_reserve_back(cb_sq, NP);
    cb_reserve_back(cb_out_x, 1);
    cb_reserve_back(cb_xnew, 1);
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        load_cb(cb_s, p, 0);
        load_cb(cb_f, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        load_cb(cb_wpost, p, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        load_cb(cb_res, p, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        if constexpr (HAS_SCALAR) {
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scalar_bits);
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
            pack_reconfig_data_format(cb_xnew);
            pack_tile(0, cb_xnew);
        }
        tile_regs_release();
        if (p == my_pt) {
            cb_push_back(cb_out_x, 1);
            cb_push_back(cb_xnew, 1);
        }
    }
    cb_push_back(cb_sq, NP);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_s, NP);
    cb_pop_front(cb_wpost, NP);
    cb_pop_front(cb_res, NP);

    // 5. Row sums of x_new^2 -> cb_rsum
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

    // 6. Column sum -> inv_rms_pre in cb_f, release cb_one
    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_f, 1);
    pack_reconfig_data_format(cb_f);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_k_bits);
    add_unary_tile(0, pre_eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_f);
    tile_regs_release();
    cb_push_back(cb_f, 1);
    cb_pop_front(cb_rsum, 1);
    cb_pop_front(cb_one, 1);

    // 7. Single dense tile my_pt: h_next = bf16(x_new_fp32 * inv_rms_pre * w_pre) -> cb_out_h
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_xnew, 1);
    cb_wait_front(cb_wpre, 1);
    cb_reserve_back(cb_out_h, 1);
    pack_reconfig_data_format(cb_out_h);
    tile_regs_acquire();
    load_cb(cb_xnew, 0, 0);
    load_cb(cb_f, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    load_cb(cb_wpre, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    binop_with_scalar_tile_init();
    tk::round_full(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out_h);
    tile_regs_release();
    cb_push_back(cb_out_h, 1);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_xnew, 1);
    cb_pop_front(cb_wpre, 1);
}
