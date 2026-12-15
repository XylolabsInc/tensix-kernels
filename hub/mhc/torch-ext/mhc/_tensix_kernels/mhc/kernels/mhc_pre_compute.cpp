// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute for mhc_pre (INJECT=0) and mhc_inject_pre (INJECT=1):
// - INJECT=1 Fused Pass-1: copy_tile(cb_h) + matmul_tiles(cb_inj, cb_b) into the same FP32 Dst slots, packing
//   h_out to both cb_hnew (local RMSNorm) and cb_hdram (async output write).
// - In-Dst KA<=4 square-sum (sum4/sum3/sum2 SFPU) -> single cb_sq tile -> one partial-sum matmul -> cb_psum.
// - Overlapped cb_rn = x * gamma while dataflow runs the gather + multicast.
// - Single Dst sync for mean_sq + eps + rsqrt (VectorMode::R, ITER=2 for 4 stream rows) -> cb_inv.
// - Final pass cb_out = round_bf16(cb_rn * cb_inv) via mul_tiles_bcast_cols.

#include "mhc_sfpu.h"

constexpr uint32_t cb_h = 0, cb_b = 1, cb_inj = 2, cb_gamma = 3, cb_const = 4;
constexpr uint32_t cb_hnew = 5, cb_sq = 6, cb_psum = 7, cb_gath = 8, cb_rn = 9, cb_inv = 10;
constexpr uint32_t cb_out = 16, cb_hdram = 17;

void kernel_main() {
    constexpr uint32_t KA = get_compile_time_arg_val(0);
    constexpr bool INJECT = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t NSQ = (KA + 3) / 4;

    compute_kernel_hw_startup(cb_h, cb_h, cb_sq);

    cb_wait_front(cb_h, KA);
    if constexpr (INJECT) {
        cb_wait_front(cb_b, KA);
        cb_wait_front(cb_inj, 1);
        cb_reserve_back(cb_hnew, KA);
        cb_reserve_back(cb_hdram, KA);
        pack_reconfig_data_format(cb_hnew);

        for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
            const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
            tile_regs_acquire();
            reconfig_data_format_srca(cb_h);
            copy_init(cb_h);
            for (uint32_t d = 0; d < m; ++d) {
                copy_tile(cb_h, t0 + d, d);
            }
            reconfig_data_format(cb_b, cb_inj);
            matmul_init(cb_inj, cb_b, 0);
            for (uint32_t d = 0; d < m; ++d) {
                matmul_tiles(cb_inj, cb_b, 0, t0 + d, d);
            }
            add_binary_tile_init();
            for (uint32_t d = 0; d < m; ++d) {
                mhc::round_rows<2>(d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < m; ++d) {
                pack_tile(d, cb_hnew);
            }
            for (uint32_t d = 0; d < m; ++d) {
                pack_tile(d, cb_hdram);
            }
            tile_regs_release();
        }
        cb_push_back(cb_hnew, KA);
        cb_push_back(cb_hdram, KA);
        cb_pop_front(cb_h, KA);
        cb_pop_front(cb_b, KA);
        cb_pop_front(cb_inj, 1);
        cb_wait_front(cb_hnew, KA);
    }

    constexpr uint32_t cb_x = INJECT ? cb_hnew : cb_h;

    // In-Dst square + sum (KA <= 4 emits 1 cb_sq tile).
    cb_reserve_back(cb_sq, NSQ);
    reconfig_data_format(cb_x, cb_x);
    mul_init(cb_x, cb_x);
    pack_reconfig_data_format(cb_sq);
    for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
        const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles(cb_x, cb_x, t0 + d, t0 + d, d);
        }
        if (m == 4) {
            add_binary_tile_init();
            mhc::sum4_rows<2>();
        } else if (m == 3) {
            add_binary_tile_init();
            mhc::sum3_rows<2>();
        } else if (m == 2) {
            add_binary_tile_init();
            mhc::sum2_rows<2>();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, NSQ);

    // Partial-sum matmul: cb_sq @ const[0] -> cb_psum.
    cb_wait_front(cb_sq, NSQ);
    cb_wait_front(cb_const, 2);
    cb_reserve_back(cb_psum, 1);
    reconfig_data_format(cb_const, cb_sq);
    matmul_init(cb_sq, cb_const, 0);
    pack_reconfig_data_format(cb_psum);
    tile_regs_acquire();
    for (uint32_t q = 0; q < NSQ; ++q) {
        matmul_tiles(cb_sq, cb_const, q, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_psum);
    tile_regs_release();
    cb_push_back(cb_psum, 1);
    cb_pop_front(cb_sq, NSQ);

    // Overlap cb_rn = x * gamma while dataflow gathers partial sums to Core 0 and multicasts cb_gath.
    cb_wait_front(cb_gamma, KA);
    cb_reserve_back(cb_rn, KA);
    reconfig_data_format(cb_x, cb_gamma);
    mul_init(cb_x, cb_gamma);
    pack_reconfig_data_format(cb_rn);
    for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
        const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles(cb_x, cb_gamma, t0 + d, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, cb_rn);
        }
        tile_regs_release();
    }
    cb_push_back(cb_rn, KA);
    cb_pop_front(cb_x, KA);
    cb_pop_front(cb_gamma, KA);

    // Single Dst sync: mean_sq = cb_gath @ const[1], + eps, rsqrt (VectorMode::R, ITER=2).
    cb_wait_front(cb_gath, 1);
    cb_reserve_back(cb_inv, 1);
    reconfig_data_format(cb_const, cb_gath);
    matmul_init(cb_gath, cb_const, 0);
    pack_reconfig_data_format(cb_inv);
    tile_regs_acquire();
    matmul_tiles(cb_gath, cb_const, 0, 1, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    mhc::rsqrt_rows<2>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_push_back(cb_inv, 1);
    cb_pop_front(cb_gath, 1);
    cb_pop_front(cb_const, 2);

    // Final pass: cb_out = round_bf16(cb_rn * inv_rms) via mul_tiles_bcast_cols.
    cb_wait_front(cb_rn, KA);
    cb_wait_front(cb_inv, 1);
    cb_reserve_back(cb_out, KA);
    reconfig_data_format(cb_rn, cb_inv);
    mul_bcast_cols_init(cb_rn, cb_inv);
    pack_reconfig_data_format(cb_out);
    for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
        const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles_bcast_cols(cb_rn, cb_inv, t0 + d, 0, d);
        }
        add_binary_tile_init();
        for (uint32_t d = 0; d < m; ++d) {
            mhc::round_rows<2>(d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, cb_out);
        }
        tile_regs_release();
    }
    cb_push_back(cb_out, KA);
    cb_pop_front(cb_rn, KA);
    cb_pop_front(cb_inv, 1);
}
