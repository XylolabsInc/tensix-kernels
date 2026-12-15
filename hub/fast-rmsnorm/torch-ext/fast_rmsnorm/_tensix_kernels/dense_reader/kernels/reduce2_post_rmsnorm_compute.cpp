// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of dense_reader/fast_rmsnorm.py::reduce2_rmsnorm (post-norm + optional residual add).
// Computes s = bf16(y0 + y1), h = rms_norm(s, w, eps), and optional out = h + residual
// (BF16 or FP32 residual matching fast_rmsnorm.rms_norm(..., residual=residual)).

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_y0 = 0, cb_res = 1, cb_y1 = 2, cb_w = 3, cb_one = 4;
constexpr uint32_t cb_sq = 5, cb_rsum = 6, cb_f = 7, cb_s = 8, cb_out = 16;

ALWI void load_cb(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    constexpr bool HAS_RES = get_compile_time_arg_val(1) != 0;
    constexpr bool OUT_FP32 = get_compile_time_arg_val(2) != 0;
    constexpr bool TWO_RANKS = get_compile_time_arg_val(3) != 0;
    constexpr bool HAS_SCALAR = get_compile_time_arg_val(4) != 0;

    const uint32_t my_pt = get_arg_val<uint32_t>(0);
    const uint32_t eps_bits = get_arg_val<uint32_t>(1);
    const uint32_t inv_k_bits = get_arg_val<uint32_t>(2);
    const uint32_t scalar_bits = get_arg_val<uint32_t>(3);

    compute_kernel_hw_startup(cb_y0, TWO_RANKS ? cb_y1 : cb_one, cb_sq);

    cb_wait_front(cb_y0, NP);
    if constexpr (TWO_RANKS) {
        cb_wait_front(cb_y1, NP);
    }
    cb_reserve_back(cb_sq, NP);
    cb_reserve_back(cb_s, 1);

    // 1. s[p] = bf16(y0[p] + y1[p]), sq[p] = fp32(s[p]^2)
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        load_cb(cb_y0, p, 0);
        if constexpr (TWO_RANKS) {
            load_cb(cb_y1, p, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tk::round_full(0);
        }
        mul_binary_tile_init();
        mul_binary_tile(0, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_sq);
        pack_tile(1, cb_sq);
        if (p == my_pt) {
            pack_reconfig_data_format(cb_s);
            pack_tile(0, cb_s);
        }
        tile_regs_release();
        if (p == my_pt) {
            cb_push_back(cb_s, 1);
        }
    }
    cb_push_back(cb_sq, NP);
    cb_pop_front(cb_y0, NP);
    if constexpr (TWO_RANKS) {
        cb_pop_front(cb_y1, NP);
    }

    // 2. Row sums -> cb_rsum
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

    // 4. Scale my_pt: h = s * inv_rms * w (+ optional residual) -> cb_out
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_s, 1);
    cb_wait_front(cb_w, 1);
    if constexpr (HAS_RES) {
        cb_wait_front(cb_res, 1);
    }
    cb_reserve_back(cb_out, 1);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    load_cb(cb_s, 0, 0);
    load_cb(cb_f, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    load_cb(cb_w, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    if constexpr (HAS_RES) {
        if constexpr (!OUT_FP32) {
            binop_with_scalar_tile_init();
            tk::round_full(0);
        }
        load_cb(cb_res, 0, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    if constexpr (HAS_SCALAR) {
        if constexpr (HAS_RES && !OUT_FP32) {
            binop_with_scalar_tile_init();
            tk::round_full(0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scalar_bits);
    }
    if constexpr (!OUT_FP32) {
        binop_with_scalar_tile_init();
        tk::round_full(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_s, 1);
    cb_pop_front(cb_w, 1);
    if constexpr (HAS_RES) {
        cb_pop_front(cb_res, 1);
    }
}
