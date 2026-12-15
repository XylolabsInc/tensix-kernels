// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute for ple_gate_fused:
//   Pass 1: local partial sum_sq for K and Q -> cb_psum (2 FP32 tiles).
//   Overlap: cb_kn = K * gamma_key and cb_qn = Q * gamma_query while Writer runs the combined 8-float gather+mcast.
//   Pass 2: dual inv_rms from cb_gath -> K_norm, Q_norm -> local partial dot product -> cb_dot_psum (1 FP32 tile).
//   Pass 3 (Core 0 only): g = dot / sqrt(H) -> sign(g) * sqrt(clamp(|g|, 1e-6, FLT_MAX)) -> sigmoid -> cb_out (BF16).

#include "ple_sfpu.h"

constexpr uint32_t cb_const = 0, cb_k = 1, cb_q = 2, cb_gk = 3, cb_gq = 4;
constexpr uint32_t cb_sq = 6, cb_psum = 7, cb_gath = 8, cb_kn = 9, cb_qn = 10;
constexpr uint32_t cb_inv = 11, cb_knorm = 12, cb_qnorm = 13, cb_dot_psum = 14, cb_dot_gath = 15;
constexpr uint32_t cb_out = 16;

static inline void compute_sum_sq_tile(uint32_t cb_x, uint32_t ka, uint32_t nsq) {
    cb_reserve_back(cb_sq, nsq);
    reconfig_data_format(cb_x, cb_x);
    mul_init(cb_x, cb_x);
    pack_reconfig_data_format(cb_sq);
    for (uint32_t t0 = 0; t0 < ka; t0 += 4) {
        const uint32_t m = (ka - t0 < 4) ? (ka - t0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles(cb_x, cb_x, t0 + d, t0 + d, d);
        }
        if (m == 4) {
            add_binary_tile_init();
            ple::sum4_rows<2>();
        } else if (m == 3) {
            add_binary_tile_init();
            ple::sum3_rows<2>();
        } else if (m == 2) {
            add_binary_tile_init();
            ple::sum2_rows<2>();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, nsq);

    cb_wait_front(cb_sq, nsq);
    reconfig_data_format(cb_const, cb_sq);
    matmul_init(cb_sq, cb_const, 0);
    pack_reconfig_data_format(cb_psum);
    tile_regs_acquire();
    for (uint32_t q = 0; q < nsq; ++q) {
        matmul_tiles(cb_sq, cb_const, q, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_psum);
    tile_regs_release();
    cb_pop_front(cb_sq, nsq);
}

void kernel_main() {
    constexpr uint32_t KA = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t NSQ = (KA + 3) / 4;
    const uint32_t cid = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_k, cb_k, cb_sq);

    cb_wait_front(cb_const, 3);
    cb_wait_front(cb_k, KA);
    cb_wait_front(cb_q, KA);

    // Pass 1: sum_sq_k and sum_sq_q -> cb_psum (2 tiles).
    cb_reserve_back(cb_psum, 2);
    compute_sum_sq_tile(cb_k, KA, NSQ);
    compute_sum_sq_tile(cb_q, KA, NSQ);
    cb_push_back(cb_psum, 2);

    // Overlap: cb_kn = K * gamma_key and cb_qn = Q * gamma_query while Writer runs Sync 1.
    cb_wait_front(cb_gk, KA);
    cb_reserve_back(cb_kn, KA);
    reconfig_data_format(cb_k, cb_gk);
    mul_init(cb_k, cb_gk);
    pack_reconfig_data_format(cb_kn);
    for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
        const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles(cb_k, cb_gk, t0 + d, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, cb_kn);
        }
        tile_regs_release();
    }
    cb_push_back(cb_kn, KA);
    cb_pop_front(cb_k, KA);
    cb_pop_front(cb_gk, KA);

    cb_wait_front(cb_gq, KA);
    cb_reserve_back(cb_qn, KA);
    reconfig_data_format(cb_q, cb_gq);
    mul_init(cb_q, cb_gq);
    pack_reconfig_data_format(cb_qn);
    for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
        const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles(cb_q, cb_gq, t0 + d, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, cb_qn);
        }
        tile_regs_release();
    }
    cb_push_back(cb_qn, KA);
    cb_pop_front(cb_q, KA);
    cb_pop_front(cb_gq, KA);

    // Sync 1 complete: dual inv_rms from cb_gath (2 tiles) in one Dst sync.
    cb_wait_front(cb_gath, 2);
    cb_reserve_back(cb_inv, 2);
    reconfig_data_format(cb_const, cb_gath);
    matmul_init(cb_gath, cb_const, 0);
    pack_reconfig_data_format(cb_inv);
    tile_regs_acquire();
    matmul_tiles(cb_gath, cb_const, 0, 1, 0);
    matmul_tiles(cb_gath, cb_const, 1, 1, 1);
    binop_with_scalar_tile_init();
    add_unary_tile(0, EPS_BITS);
    add_unary_tile(1, EPS_BITS);
    rsqrt_tile_init();
    ple::rsqrt_rows<2>(0);
    ple::rsqrt_rows<2>(1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_inv);
    pack_tile(1, cb_inv);
    tile_regs_release();
    cb_push_back(cb_inv, 2);
    cb_pop_front(cb_gath, 2);

    // Pass 2: K_norm = cb_kn * inv_k, Q_norm = cb_qn * inv_q, local dot sum -> cb_sq -> cb_dot_psum.
    cb_wait_front(cb_kn, KA);
    cb_wait_front(cb_qn, KA);
    cb_wait_front(cb_inv, 2);
    cb_reserve_back(cb_sq, NSQ);

    for (uint32_t t0 = 0; t0 < KA; t0 += 4) {
        const uint32_t m = (KA - t0 < 4) ? (KA - t0) : 4;
        cb_reserve_back(cb_knorm, m);
        cb_reserve_back(cb_qnorm, m);
        reconfig_data_format(cb_kn, cb_inv);
        mul_bcast_cols_init(cb_kn, cb_inv);
        for (uint32_t d = 0; d < m; ++d) {
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_kn, cb_inv, t0 + d, 0, 0);
            mul_tiles_bcast_cols(cb_qn, cb_inv, t0 + d, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_knorm);
            pack_tile(0, cb_knorm);
            pack_reconfig_data_format(cb_qnorm);
            pack_tile(1, cb_qnorm);
            tile_regs_release();
        }
        cb_push_back(cb_knorm, m);
        cb_push_back(cb_qnorm, m);

        cb_wait_front(cb_knorm, m);
        cb_wait_front(cb_qnorm, m);
        reconfig_data_format(cb_knorm, cb_qnorm);
        mul_init(cb_knorm, cb_qnorm);
        pack_reconfig_data_format(cb_sq);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles(cb_knorm, cb_qnorm, d, d, d);
        }
        if (m == 4) {
            add_binary_tile_init();
            ple::sum4_rows<2>();
        } else if (m == 3) {
            add_binary_tile_init();
            ple::sum3_rows<2>();
        } else if (m == 2) {
            add_binary_tile_init();
            ple::sum2_rows<2>();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_pop_front(cb_knorm, m);
        cb_pop_front(cb_qnorm, m);
    }
    cb_push_back(cb_sq, NSQ);
    cb_pop_front(cb_kn, KA);
    cb_pop_front(cb_qn, KA);
    cb_pop_front(cb_inv, 2);

    cb_wait_front(cb_sq, NSQ);
    cb_reserve_back(cb_dot_psum, 1);
    reconfig_data_format(cb_const, cb_sq);
    matmul_init(cb_sq, cb_const, 0);
    pack_reconfig_data_format(cb_dot_psum);
    tile_regs_acquire();
    for (uint32_t q = 0; q < NSQ; ++q) {
        matmul_tiles(cb_sq, cb_const, q, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_dot_psum);
    tile_regs_release();
    cb_push_back(cb_dot_psum, 1);
    cb_pop_front(cb_sq, NSQ);

    if (cid > 0) {
        cb_pop_front(cb_const, 3);
        return;
    }

    // Pass 3 (Core 0): g = dot / sqrt(H) -> sigmoid(sign(g) * sqrt(clamp(|g|, 1e-6, FLT_MAX))).
    cb_wait_front(cb_dot_gath, 1);
    cb_reserve_back(cb_out, 1);
    reconfig_data_format(cb_const, cb_dot_gath);
    matmul_init(cb_dot_gath, cb_const, 0);
    pack_reconfig_data_format(cb_out);
    tile_regs_acquire();
    matmul_tiles(cb_dot_gath, cb_const, 0, 2, 0);
    sqrt_tile_init();
    ple::signed_sqrt_rows<2>(0);
    sigmoid_tile_init<false>();
    ple::sigmoid_bf16_rows<2>(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 1);
    cb_pop_front(cb_dot_gath, 1);
    cb_pop_front(cb_const, 3);
}
