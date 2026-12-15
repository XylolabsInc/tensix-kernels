// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute for ple_conv_ring_add_fused:
//   Pass 1: gated = sig_g @ val_row (FP32) -> local sum_sq -> cb_psum.
//   Overlap: cb_gn_pre = gated * gamma_conv (full 23-bit FP32 via UnpackToDestFp32 + SFPU mul) during gather+mcast.
//   Sync: inv_rms = rsqrt(mean_sq + eps) -> cb_inv.
//   Pass 2 (per tile k):
//     a. gn = cb_gn_pre[k] * inv_rms -> pack FP32 to cb_gn_fp32 and BF16 to cb_gn_out (ring[8]).
//     b. conv = tap0 * ring[0] + tap1 * ring[3] + tap2 * ring[6] + tap3 * gn (FP32)
//        -> SiLU(conv) + hyper[k] + gated[k] -> round_bf16 -> cb_out.

#include "ple_sfpu.h"

constexpr uint32_t cb_const = 0, cb_sig = 1, cb_val = 2, cb_gconv = 3, cb_hyper = 4, cb_taps = 5;
constexpr uint32_t cb_gated = 6, cb_sq = 7, cb_psum = 8, cb_gath = 9, cb_gn_pre = 10, cb_inv = 11;
constexpr uint32_t cb_gn_fp32 = 12, cb_ring_taps = 13, cb_gn_out = 14, cb_out = 16;

void kernel_main() {
    constexpr uint32_t KA = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t NSQ = (KA + 3) / 4;

    compute_kernel_hw_startup(cb_val, cb_sig, cb_gated);

    cb_wait_front(cb_const, 3);
    cb_wait_front(cb_sig, 1);
    cb_wait_front(cb_val, KA);

    // Pass 1a: gated = sig_g @ val_row -> cb_gated (KA FP32 tiles).
    cb_reserve_back(cb_gated, KA);
    reconfig_data_format(cb_val, cb_sig);
    matmul_init(cb_sig, cb_val, 0);
    pack_reconfig_data_format(cb_gated);
    for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
        const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            matmul_tiles(cb_sig, cb_val, 0, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, cb_gated);
        }
        tile_regs_release();
    }
    cb_push_back(cb_gated, KA);
    cb_pop_front(cb_sig, 1);
    cb_pop_front(cb_val, KA);

    // Pass 1b: local sum_sq of gated -> cb_sq -> cb_psum (1 FP32 tile).
    // Uses UnpackToDestFp32 copy_tile + SFPU square-and-sum so cb_gated is never read as an FPU operand.
    cb_wait_front(cb_gated, KA);
    cb_reserve_back(cb_sq, NSQ);
    reconfig_data_format_srca(cb_gated);
    copy_init(cb_gated);
    pack_reconfig_data_format(cb_sq);
    for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
        const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            copy_tile(cb_gated, t0 + d, d);
        }
        add_binary_tile_init();
        if (m == 4) {
            ple::sq_sum4_rows<2>();
        } else if (m == 3) {
            ple::sq_sum3_rows<2>();
        } else if (m == 2) {
            ple::sq_sum2_rows<2>();
        } else {
            ple::sq_sum1_rows<2>();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, NSQ);

    cb_wait_front(cb_sq, NSQ);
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

    // Overlap: cb_gn_pre[k] = gated[k] * gamma_conv[k] in full FP32 while Writer gathers and multicasts cb_gath.
    cb_wait_front(cb_gconv, KA);
    cb_reserve_back(cb_gn_pre, KA);
    pack_reconfig_data_format(cb_gn_pre);
    for (uint32_t k = 0; k < KA; ++k) {
        tile_regs_acquire();
        reconfig_data_format_srca(cb_gated);
        copy_init(cb_gated);
        copy_tile(cb_gated, k, 0);
        reconfig_data_format_srca(cb_gconv);
        copy_init(cb_gconv);
        copy_tile(cb_gconv, k, 1);
        add_binary_tile_init();
        ple::mul2_rows<2>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gn_pre);
        tile_regs_release();
    }
    cb_push_back(cb_gn_pre, KA);
    cb_pop_front(cb_gconv, KA);

    // Sync: inv_rms = rsqrt(mean_sq + eps) -> cb_inv.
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
    ple::rsqrt_rows<2>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    tile_regs_release();
    cb_push_back(cb_inv, 1);
    cb_pop_front(cb_gath, 1);
    cb_pop_front(cb_const, 3);

    // Pass 2: per owned tile k, compute gn, conv, SiLU(conv), and hyper_out = hyper + gated + SiLU(conv).
    cb_wait_front(cb_gn_pre, KA);
    cb_wait_front(cb_inv, 1);
    cb_wait_front(cb_hyper, KA);

    for (uint32_t k = 0; k < KA; ++k) {
        // 2a. gn = cb_gn_pre[k] * inv_rms -> pack FP32 (cb_gn_fp32) and RNE BF16 (cb_gn_out -> ring[8]).
        cb_reserve_back(cb_gn_fp32, 1);
        cb_reserve_back(cb_gn_out, 1);
        reconfig_data_format(cb_gn_pre, cb_inv);
        mul_bcast_cols_init(cb_gn_pre, cb_inv);
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_gn_pre, cb_inv, k, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_gn_fp32);
        pack_tile(0, cb_gn_fp32);
        pack_reconfig_data_format(cb_gn_out);
        pack_tile(0, cb_gn_out);
        tile_regs_release();
        cb_push_back(cb_gn_fp32, 1);
        cb_push_back(cb_gn_out, 1);

        // 2b. conv = tap0*ring0 + tap1*ring3 + tap2*ring6 + tap3*gn -> SiLU(conv) + hyper + gated -> cb_out.
        cb_wait_front(cb_taps, 4);
        cb_wait_front(cb_ring_taps, 3);
        cb_wait_front(cb_gn_fp32, 1);
        cb_reserve_back(cb_out, 1);

        tile_regs_acquire();
        reconfig_data_format(cb_taps, cb_ring_taps);
        mul_init(cb_taps, cb_ring_taps);
        mul_tiles(cb_taps, cb_ring_taps, 0, 0, 0);
        mul_tiles(cb_taps, cb_ring_taps, 1, 1, 1);
        mul_tiles(cb_taps, cb_ring_taps, 2, 2, 2);
        add_binary_tile_init();
        ple::sum3_rows<2>();

        ple::wait_sfpu();
        reconfig_data_format_srca(cb_taps);
        copy_init(cb_taps);
        copy_tile(cb_taps, 3, 1);
        reconfig_data_format_srca(cb_gn_fp32);
        copy_init(cb_gn_fp32);
        copy_tile(cb_gn_fp32, 0, 2);
        add_binary_tile_init();
        ple::fma1_rows<2>();

        ple::wait_sfpu();
        silu_tile_init();
        ple::silu_fp32_rows<2>(0);

        ple::wait_sfpu();
        reconfig_data_format_srca(cb_hyper);
        copy_init(cb_hyper);
        copy_tile(cb_hyper, k, 1);
        reconfig_data_format_srca(cb_gated);
        copy_init(cb_gated);
        copy_tile(cb_gated, k, 2);
        add_binary_tile_init();
        ple::sum3_rows<2>();
        ple::round_bf16_rows<2>(0);

        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_out);
        pack_tile(0, cb_out);
        tile_regs_release();

        cb_push_back(cb_out, 1);
        cb_pop_front(cb_taps, 4);
        cb_pop_front(cb_ring_taps, 3);
        cb_pop_front(cb_gn_fp32, 1);
    }

    cb_pop_front(cb_gn_pre, KA);
    cb_pop_front(cb_inv, 1);
    cb_pop_front(cb_hyper, KA);
    cb_pop_front(cb_gated, KA);
}
