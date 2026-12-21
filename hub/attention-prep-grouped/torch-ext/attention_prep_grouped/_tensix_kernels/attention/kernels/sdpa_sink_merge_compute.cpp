// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Stage-2 compute of paged_sdpa_sink_decode (sdpa_sink.py): merges S split partial records
// (m_s, l_s, acc_s[0..D_T-1]) in FP32 Dst and emits the BF16 attention output [GQA, D].

#include "dense_ops.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_m = 0, cb_l = 1, cb_acc = 2, cb_meta = 8;
constexpr uint32_t cb_M = 10, cb_w = 11, cb_l_a = 12, cb_l_b = 13, cb_acc_a = 14;
constexpr uint32_t cb_out = 16, cb_inv_l = 17;

ALWI void load_fp32(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(cb);
    tk::copy_init(cb);
    copy_tile(cb, idx, dst);
}

void kernel_main() {
    constexpr uint32_t D_T = get_compile_time_arg_val(0);
    constexpr uint32_t S = get_compile_time_arg_val(1);
    constexpr uint32_t GQA = get_compile_time_arg_val(2);
    constexpr int EXP_ITER = (GQA <= 16) ? static_cast<int>(2u * ((GQA + 3u) / 4u)) : 0;

    auto exp_narrow = [](uint32_t idst) {
        if constexpr (EXP_ITER > 0) {
            exp_tile<false, false, InputClamping::ClampToNegative, EXP_ITER>(idst, VectorMode::R);
        } else {
            exp_tile(idst);
        }
    };

    compute_kernel_hw_startup(cb_acc, cb_w, cb_acc_a);

    cb_wait_front(cb_meta, 1);
    const uint32_t n_active = read_tile_value(cb_meta, 0, 0);
    cb_pop_front(cb_meta, 1);

    if (n_active == 1u) {
        // Fast path: only split 0 is active (w_0 = 1); compute inv_l = 1/l_0 and emit acc_0 * inv_l directly
        cb_wait_front(cb_l, 1);
        cb_reserve_back(cb_inv_l, 1);
        pack_reconfig_data_format(cb_inv_l);
        tile_regs_acquire();
        load_fp32(cb_l, 0, 0);
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv_l);
        tile_regs_release();
        cb_push_back(cb_inv_l, 1);
        cb_pop_front(cb_l, 1);

        cb_wait_front(cb_acc, D_T);
        cb_wait_front(cb_inv_l, 1);
        cb_reserve_back(cb_out, D_T);
        pack_reconfig_data_format(cb_out);
        reconfig_data_format(cb_acc, cb_inv_l);
        for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
            const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
            mul_bcast_cols_init(cb_acc, cb_inv_l);
            tile_regs_acquire();
            for (uint32_t k = 0; k < cnt; ++k) {
                mul_tiles_bcast_cols(cb_acc, cb_inv_l, d0 + k, 0, k);
            }
            binop_with_scalar_tile_init();
            for (uint32_t k = 0; k < cnt; ++k) {
                tk::round_full(k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < cnt; ++k) {
                pack_tile(k, cb_out);
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, D_T);
        cb_pop_front(cb_acc, D_T);
        cb_pop_front(cb_inv_l, 1);
        return;
    }

    // 1. M = max_{s=0..n_active-1} m_s
    cb_wait_front(cb_m, n_active);
    cb_reserve_back(cb_M, 1);
    pack_reconfig_data_format(cb_M);
    reconfig_data_format_srca(cb_m);
    tile_regs_acquire();
    tk::copy_init(cb_m);
    copy_tile(cb_m, 0, 0);
    for (uint32_t s = 1; s < n_active; ++s) {
        tk::copy_init(cb_m);
        copy_tile(cb_m, s, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_M);
    tile_regs_release();
    cb_push_back(cb_M, 1);

    // 2. Compute w_s = exp(m_s - M) (batched 2 splits/acquire) and accumulate L = sum_s l_s * w_s -> inv_l = 1/L
    cb_wait_front(cb_M, 1);
    cb_wait_front(cb_l, n_active);
    cb_reserve_back(cb_w, n_active);
    uint32_t cur_l = cb_l_a, nxt_l = cb_l_b;
    for (uint32_t s0 = 0; s0 < n_active; s0 += 2) {
        const bool has2 = (s0 + 1 < n_active);
        const bool is_last = (s0 + 2 >= n_active);
        if (s0 > 0) {
            cb_wait_front(cur_l, 1);
        }
        const uint32_t l_out = is_last ? cb_inv_l : nxt_l;
        cb_reserve_back(l_out, 1);
        pack_reconfig_data_format(cb_w);
        tile_regs_acquire();
        load_fp32(cb_M, 0, 3);
        load_fp32(cb_m, s0, 0);
        sub_binary_tile_init();
        sub_binary_tile(0, 3, 0);
        exp_tile_init();
        exp_narrow(0);
        if (has2) {
            load_fp32(cb_m, s0 + 1, 1);
            sub_binary_tile_init();
            sub_binary_tile(1, 3, 1);
            exp_tile_init();
            exp_narrow(1);
        }
        load_fp32(cb_l, s0, 2);
        mul_binary_tile_init();
        mul_binary_tile(2, 0, 2);
        if (has2) {
            load_fp32(cb_l, s0 + 1, 3);
            mul_binary_tile_init();
            mul_binary_tile(3, 1, 3);
            add_binary_tile_init();
            add_binary_tile(2, 3, 2);
        }
        if (s0 > 0) {
            load_fp32(cur_l, 0, 3);
            add_binary_tile_init();
            add_binary_tile(2, 3, 2);
        }
        if (is_last) {
            recip_tile_init();
            recip_tile(2);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_w, s0);
        if (has2) {
            pack_tile<true>(1, cb_w, s0 + 1);
        }
        pack_tile(2, l_out);
        tile_regs_release();
        cb_push_back(l_out, 1);
        if (s0 > 0) {
            cb_pop_front(cur_l, 1);
        }
        uint32_t tl = cur_l;
        cur_l = nxt_l;
        nxt_l = tl;
    }
    cb_push_back(cb_w, n_active);
    cb_pop_front(cb_m, n_active);
    cb_pop_front(cb_M, 1);
    cb_pop_front(cb_l, n_active);

    // Keep sums in Dst 0..1. A broadcast multiply may clear its output, so
    // each later split gets a separate product in Dst 2..3 and an FP32 add.
    cb_wait_front(cb_w, n_active);
    cb_wait_front(cb_acc, n_active * D_T);
    cb_reserve_back(cb_acc_a, D_T);
    pack_reconfig_data_format(cb_acc_a);
    reconfig_data_format(cb_acc, cb_w);
    for (uint32_t d0 = 0; d0 < D_T; d0 += 2) {
        const uint32_t cnt = (D_T - d0 < 2) ? (D_T - d0) : 2;
        tile_regs_acquire();
        mul_bcast_cols_init(cb_acc, cb_w);
        for (uint32_t k = 0; k < cnt; ++k) {
            mul_tiles_bcast_cols(cb_acc, cb_w, d0 + k, 0, k);
        }
        for (uint32_t s = 1; s < n_active; ++s) {
            mul_bcast_cols_init(cb_acc, cb_w);
            for (uint32_t k = 0; k < cnt; ++k) {
                mul_tiles_bcast_cols(cb_acc, cb_w, s * D_T + d0 + k, s, 2 + k);
            }
            add_binary_tile_init();
            for (uint32_t k = 0; k < cnt; ++k) {
                add_binary_tile(k, 2 + k, k);
            }
            if (s + 1 < n_active) {
                // Also handle an accumulating multiply implementation.
                sub_binary_tile_init();
                for (uint32_t k = 0; k < cnt; ++k) {
                    sub_binary_tile(2 + k, 2 + k, 2 + k);
                }
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < cnt; ++k) {
            pack_tile(k, cb_acc_a);
        }
        tile_regs_release();
    }
    cb_push_back(cb_acc_a, D_T);
    cb_pop_front(cb_acc, n_active * D_T);
    cb_pop_front(cb_w, n_active);

    // 4. Final out[d] = ACC[d] * inv_l -> BF16 cb_out (batched up to 4 tiles)
    cb_wait_front(cb_acc_a, D_T);
    cb_wait_front(cb_inv_l, 1);
    cb_reserve_back(cb_out, D_T);
    pack_reconfig_data_format(cb_out);
    reconfig_data_format(cb_acc_a, cb_inv_l);
    for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
        const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
        mul_bcast_cols_init(cb_acc_a, cb_inv_l);
        tile_regs_acquire();
        for (uint32_t k = 0; k < cnt; ++k) {
            mul_tiles_bcast_cols(cb_acc_a, cb_inv_l, d0 + k, 0, k);
        }
        binop_with_scalar_tile_init();
        for (uint32_t k = 0; k < cnt; ++k) {
            tk::round_full(k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < cnt; ++k) {
            pack_tile(k, cb_out);
        }
        tile_regs_release();
    }
    cb_push_back(cb_out, D_T);
    cb_pop_front(cb_acc_a, D_T);
    cb_pop_front(cb_inv_l, 1);
    (void)S;
}
