// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of paged_sdpa_sink_decode (sdpa_sink.py): online FlashAttention in FP32 Dst over
// a core's assigned paged KV blocks, initialized from (cb_m0, cb_l0) so per-head attention
// sinks fold cleanly into the initial softmax state.

#include "dense_ops.h"
#include "api/compute/reduce.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_m0 = 3, cb_l0 = 4, cb_mask = 5, cb_one = 6;
constexpr uint32_t cb_meta = 8;
constexpr uint32_t cb_s = 10, cb_m_cur = 11, cb_m_a = 12, cb_m_b = 13, cb_p = 15;
constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_l_a = 18, cb_l_b = 19, cb_acc_a = 20, cb_acc_b = 21, cb_inv_l = 23;
constexpr uint32_t cb_m_fpu = 26, cb_alpha_fpu = 27;

ALWI void load_fp32(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(cb);
    tk::copy_init(cb);
    copy_tile(cb, idx, dst);
}

// Broadcast the row scale once. Unpack the running numerator directly
// to FP32 Dst instead of converting it to a matmul input on every block.
ALWI void scale_numerator(uint32_t acc, uint32_t scale, uint32_t d0, uint32_t cnt) {
    reconfig_data_format(cb_one, scale);
    mul_bcast_cols_init(cb_one, scale);
    mul_tiles_bcast_cols(cb_one, scale, 0, 0, 3);
    for (uint32_t k = 0; k < cnt; ++k) {
        load_fp32(acc, d0 + k, k);
    }
    mul_binary_tile_init();
    for (uint32_t k = 0; k < cnt; ++k) {
        mul_binary_tile(k, 3, k);
    }
}

void kernel_main() {
    constexpr uint32_t D_T = get_compile_time_arg_val(0);
    constexpr uint32_t SCALE_BITS = get_compile_time_arg_val(1);
    constexpr bool SPLIT_OUT = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t GQA = get_compile_time_arg_val(3);
    constexpr int EXP_ITER = (GQA <= 16) ? static_cast<int>(2u * ((GQA + 3u) / 4u)) : 0;

    auto exp_narrow = [](uint32_t idst) {
        if constexpr (EXP_ITER > 0) {
            exp_tile<false, false, InputClamping::ClampToNegative, EXP_ITER>(idst, VectorMode::R);
        } else {
            exp_tile(idst);
        }
    };

    compute_kernel_hw_startup(cb_q, cb_k, cb_s);

    cb_wait_front(cb_meta, 1);
    const uint32_t my_n = read_tile_value(cb_meta, 0, 0);
    const uint32_t m_first = read_tile_value(cb_meta, 0, 1);
    const uint32_t m_last = read_tile_value(cb_meta, 0, 2);
    cb_pop_front(cb_meta, 1);

    cb_wait_front(cb_m0, 1);
    cb_wait_front(cb_l0, 1);

    if (my_n == 0) {
        if constexpr (SPLIT_OUT) {
            cb_reserve_back(cb_out, 2 + D_T);
            pack_reconfig_data_format(cb_out);
            tile_regs_acquire();
            load_fp32(cb_m0, 0, 0);
            load_fp32(cb_l0, 0, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            pack_tile(1, cb_out);
            tile_regs_release();
            for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
                const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
                tile_regs_acquire();
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < cnt; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, 2 + D_T);
        } else {
            cb_reserve_back(cb_out, D_T);
            pack_reconfig_data_format(cb_out);
            for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
                const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
                tile_regs_acquire();
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < cnt; ++k) {
                    pack_tile(k, cb_out);
                }
                tile_regs_release();
            }
            cb_push_back(cb_out, D_T);
        }
        cb_wait_front(cb_one, 1);
        cb_wait_front(cb_q, D_T);
        cb_pop_front(cb_one, 1);
        cb_pop_front(cb_q, D_T);
        cb_pop_front(cb_m0, 1);
        cb_pop_front(cb_l0, 1);
        return;
    }

    // Seed running (m, l) in cb_m_a / cb_l_a from (cb_m0, cb_l0)
    cb_reserve_back(cb_m_a, 1);
    cb_reserve_back(cb_l_a, 1);
    pack_reconfig_data_format(cb_m_a);
    tile_regs_acquire();
    load_fp32(cb_m0, 0, 0);
    load_fp32(cb_l0, 0, 1);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_m_a);
    pack_tile(1, cb_l_a);
    tile_regs_release();
    cb_push_back(cb_m_a, 1);
    cb_push_back(cb_l_a, 1);
    cb_pop_front(cb_m0, 1);
    cb_pop_front(cb_l0, 1);

    cb_wait_front(cb_one, 1);
    cb_wait_front(cb_q, D_T);

    uint32_t cur_m = cb_m_a, nxt_m = cb_m_b;
    uint32_t cur_l = cb_l_a, nxt_l = cb_l_b;
    uint32_t cur_acc = cb_acc_a, nxt_acc = cb_acc_b;

    for (uint32_t bi = 0; bi < my_n; ++bi) {
        const bool has_mask = (bi == 0 && m_first != 0) || (bi == my_n - 1 && m_last != 0);

        // 1. S = (Q @ K^T) * scale (+ mask in-Dst if partial block)
        cb_wait_front(cb_k, D_T);
        if (has_mask) {
            cb_wait_front(cb_mask, 1);
        }
        cb_reserve_back(cb_s, 1);
        pack_reconfig_data_format(cb_s);
        reconfig_data_format(cb_k, cb_q);
        matmul_init(cb_q, cb_k, 1);
        tile_regs_acquire();
        for (uint32_t d = 0; d < D_T; ++d) {
            matmul_tiles(cb_q, cb_k, d, d, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, SCALE_BITS);
        if (has_mask) {
            load_fp32(cb_mask, 0, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_s);
        tile_regs_release();
        cb_push_back(cb_s, 1);
        cb_pop_front(cb_k, D_T);
        if (has_mask) {
            cb_pop_front(cb_mask, 1);
        }

        // 2. m_cur = rowmax(S)
        cb_wait_front(cb_s, 1);
        cb_reserve_back(cb_m_cur, 1);
        reconfig_data_format(cb_s, cb_one);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_one, cb_m_cur);
        tile_regs_acquire();
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_one, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_m_cur);
        tile_regs_release();
        reduce_uninit();
        cb_push_back(cb_m_cur, 1);

        // 3. m_new = max(m_prev, m_cur), alpha = exp(m_prev - m_new)
        cb_wait_front(cur_m, 1);
        cb_wait_front(cb_m_cur, 1);
        cb_reserve_back(nxt_m, 1);
        cb_reserve_back(cb_m_fpu, 1);
        cb_reserve_back(cb_alpha_fpu, 1);
        tile_regs_acquire();
        load_fp32(cur_m, 0, 0);
        load_fp32(cb_m_cur, 0, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 2);
        sub_binary_tile_init();
        sub_binary_tile(0, 2, 3);
        exp_tile_init();
        exp_narrow(3);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(2, nxt_m);
        pack_tile(2, cb_m_fpu);
        pack_tile(3, cb_alpha_fpu);
        tile_regs_release();
        cb_push_back(nxt_m, 1);
        cb_push_back(cb_m_fpu, 1);
        cb_push_back(cb_alpha_fpu, 1);
        cb_pop_front(cur_m, 1);
        cb_pop_front(cb_m_cur, 1);

        // 4. P = exp(S - m_new)
        cb_wait_front(cb_m_fpu, 1);
        cb_reserve_back(cb_p, 1);
        reconfig_data_format(cb_s, cb_m_fpu);
        sub_bcast_cols_init(cb_s, cb_m_fpu);
        tile_regs_acquire();
        sub_tiles_bcast_cols(cb_s, cb_m_fpu, 0, 0, 0);
        exp_tile_init();
        exp_narrow(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_p);
        tile_regs_release();
        cb_push_back(cb_p, 1);
        cb_pop_front(cb_s, 1);
        cb_pop_front(cb_m_fpu, 1);

        // 5. l_new = P @ ones + l_prev * alpha (fused in-Dst). alpha comes through the same
        //    broadcast as in step 6, so l and the numerator are rescaled by the same value.
        cb_wait_front(cb_p, 1);
        cb_wait_front(cur_l, 1);
        cb_wait_front(cb_alpha_fpu, 1);
        cb_reserve_back(nxt_l, 1);
        tile_regs_acquire();
        reconfig_data_format(cb_one, cb_alpha_fpu);
        mul_bcast_cols_init(cb_one, cb_alpha_fpu);
        mul_tiles_bcast_cols(cb_one, cb_alpha_fpu, 0, 0, 2);
        reconfig_data_format(cb_one, cb_p);
        matmul_init(cb_p, cb_one, 0);
        matmul_tiles(cb_p, cb_one, 0, 0, 0);
        load_fp32(cur_l, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, nxt_l);
        tile_regs_release();
        cb_push_back(nxt_l, 1);
        cb_pop_front(cur_l, 1);

        // 6. acc_new = (bi == 0 ? 0 : acc_prev * alpha) + P @ V (fused in-Dst, batched up to 4 tiles)
        cb_wait_front(cb_v, D_T);
        cb_wait_front(cb_alpha_fpu, 1);
        if (bi == 0) {
            cb_reserve_back(nxt_acc, D_T);
            reconfig_data_format(cb_v, cb_p);
            matmul_init(cb_p, cb_v, 0);
            for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
                const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
                tile_regs_acquire();
                for (uint32_t k = 0; k < cnt; ++k) {
                    matmul_tiles(cb_p, cb_v, 0, d0 + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < cnt; ++k) {
                    pack_tile(k, nxt_acc);
                }
                tile_regs_release();
            }
            cb_push_back(nxt_acc, D_T);
        } else {
            cb_wait_front(cur_acc, D_T);
            cb_reserve_back(nxt_acc, D_T);
            for (uint32_t d0 = 0; d0 < D_T; d0 += 3) {
                const uint32_t cnt = (D_T - d0 < 3) ? (D_T - d0) : 3;
                tile_regs_acquire();
                scale_numerator(cur_acc, cb_alpha_fpu, d0, cnt);
                reconfig_data_format(cb_v, cb_p);
                matmul_init(cb_p, cb_v, 0);
                for (uint32_t k = 0; k < cnt; ++k) {
                    matmul_tiles(cb_p, cb_v, 0, d0 + k, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < cnt; ++k) {
                    pack_tile(k, nxt_acc);
                }
                tile_regs_release();
            }
            cb_push_back(nxt_acc, D_T);
            cb_pop_front(cur_acc, D_T);
        }
        cb_pop_front(cb_p, 1);
        cb_pop_front(cb_v, D_T);
        cb_pop_front(cb_alpha_fpu, 1);

        uint32_t tmp;
        tmp = cur_m; cur_m = nxt_m; nxt_m = tmp;
        tmp = cur_l; cur_l = nxt_l; nxt_l = tmp;
        tmp = cur_acc; cur_acc = nxt_acc; nxt_acc = tmp;
    }

    cb_pop_front(cb_q, D_T);

    cb_wait_front(cur_m, 1);
    cb_wait_front(cur_l, 1);
    cb_wait_front(cur_acc, D_T);

    if constexpr (SPLIT_OUT) {
        cb_reserve_back(cb_out, 2 + D_T);
        pack_reconfig_data_format(cb_out);
        tile_regs_acquire();
        load_fp32(cur_m, 0, 0);
        load_fp32(cur_l, 0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        pack_tile(1, cb_out);
        tile_regs_release();
        for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
            const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
            tile_regs_acquire();
            for (uint32_t k = 0; k < cnt; ++k) {
                load_fp32(cur_acc, d0 + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < cnt; ++k) {
                pack_tile(k, cb_out);
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, 2 + D_T);
    } else {
        cb_reserve_back(cb_inv_l, 1);
        pack_reconfig_data_format(cb_inv_l);
        tile_regs_acquire();
        load_fp32(cur_l, 0, 0);
        recip_tile_init();
        recip_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv_l);
        tile_regs_release();
        cb_push_back(cb_inv_l, 1);

        cb_wait_front(cb_inv_l, 1);
        cb_reserve_back(cb_out, D_T);
        pack_reconfig_data_format(cb_out);
        for (uint32_t d0 = 0; d0 < D_T; d0 += 3) {
            const uint32_t cnt = (D_T - d0 < 3) ? (D_T - d0) : 3;
            tile_regs_acquire();
            scale_numerator(cur_acc, cb_inv_l, d0, cnt);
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
        cb_pop_front(cb_inv_l, 1);
    }

    cb_pop_front(cb_one, 1);
    cb_pop_front(cur_m, 1);
    cb_pop_front(cur_l, 1);
    cb_pop_front(cur_acc, D_T);
}
