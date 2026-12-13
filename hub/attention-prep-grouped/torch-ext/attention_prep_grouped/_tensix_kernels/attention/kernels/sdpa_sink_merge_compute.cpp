// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Stage-2 compute of paged_sdpa_sink_decode (sdpa_sink.py): merges S split partial records
// (m_s, l_s, acc_s[0..D_T-1]) in FP32 Dst and emits the BF16 attention output [GQA, D].

#include "dense_ops.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"

constexpr uint32_t cb_m = 0, cb_l = 1, cb_acc = 2;
constexpr uint32_t cb_M = 10, cb_w = 11, cb_l_a = 12, cb_l_b = 13, cb_acc_a = 14, cb_acc_b = 15;
constexpr uint32_t cb_out = 16, cb_inv_l = 17, cb_acc_sc = 18;

ALWI void load_fp32(uint32_t cb, uint32_t idx, uint32_t dst) {
    reconfig_data_format_srca(cb);
    tk::copy_init(cb);
    copy_tile(cb, idx, dst);
}

void kernel_main() {
    constexpr uint32_t D_T = get_compile_time_arg_val(0);
    constexpr uint32_t S = get_compile_time_arg_val(1);

    compute_kernel_hw_startup(cb_acc, cb_w, cb_acc_a);

    // 1. M = max_{s=0..S-1} m_s
    cb_wait_front(cb_m, S);
    cb_reserve_back(cb_M, 1);
    pack_reconfig_data_format(cb_M);
    tile_regs_acquire();
    load_fp32(cb_m, 0, 0);
    for (uint32_t s = 1; s < S; ++s) {
        load_fp32(cb_m, s, 1);
        binary_max_tile_init();
        binary_max_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_M);
    tile_regs_release();
    cb_push_back(cb_M, 1);

    cb_wait_front(cb_M, 1);
    uint32_t cur_l = cb_l_a, nxt_l = cb_l_b;
    uint32_t cur_acc = cb_acc_a, nxt_acc = cb_acc_b;

    for (uint32_t s = 0; s < S; ++s) {
        cb_wait_front(cb_l, 1);
        cb_wait_front(cb_acc, D_T);
        if (s > 0) {
            cb_wait_front(cur_l, 1);
        }

        // w = exp(m_s - M), L_new = (s == 0 ? 0 : L_prev) + l_s * w
        cb_reserve_back(cb_w, 1);
        cb_reserve_back(nxt_l, 1);
        pack_reconfig_data_format(cb_w);
        tile_regs_acquire();
        load_fp32(cb_m, s, 0);
        load_fp32(cb_M, 0, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);
        exp_tile_init();
        exp_tile(0);
        load_fp32(cb_l, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(1, 0, 1);
        if (s > 0) {
            load_fp32(cur_l, 0, 2);
            add_binary_tile_init();
            add_binary_tile(1, 2, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_w);
        pack_tile(1, nxt_l);
        tile_regs_release();
        cb_push_back(cb_w, 1);
        cb_push_back(nxt_l, 1);
        cb_pop_front(cb_l, 1);
        if (s > 0) {
            cb_pop_front(cur_l, 1);
        }

        // ACC_new[d] = (s == 0 ? 0 : ACC_prev[d]) + acc_s[d] * w (batched up to 4 tiles)
        cb_wait_front(cb_w, 1);
        if (s == 0) {
            cb_reserve_back(nxt_acc, D_T);
            reconfig_data_format(cb_acc, cb_w);
            mul_bcast_cols_init(cb_acc, cb_w);
            for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
                const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
                tile_regs_acquire();
                for (uint32_t k = 0; k < cnt; ++k) {
                    mul_tiles_bcast_cols(cb_acc, cb_w, d0 + k, 0, k);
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
            cb_reserve_back(cb_acc_sc, D_T);
            reconfig_data_format(cb_acc, cb_w);
            mul_bcast_cols_init(cb_acc, cb_w);
            for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
                const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
                tile_regs_acquire();
                for (uint32_t k = 0; k < cnt; ++k) {
                    mul_tiles_bcast_cols(cb_acc, cb_w, d0 + k, 0, k);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t k = 0; k < cnt; ++k) {
                    pack_tile(k, cb_acc_sc);
                }
                tile_regs_release();
            }
            cb_push_back(cb_acc_sc, D_T);

            cb_wait_front(cur_acc, D_T);
            cb_wait_front(cb_acc_sc, D_T);
            cb_reserve_back(nxt_acc, D_T);
            reconfig_data_format(cur_acc, cb_acc_sc);
            add_init(cur_acc, cb_acc_sc);
            for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
                const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
                tile_regs_acquire();
                for (uint32_t k = 0; k < cnt; ++k) {
                    add_tiles(cur_acc, cb_acc_sc, d0 + k, d0 + k, k);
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
            cb_pop_front(cb_acc_sc, D_T);
        }
        cb_pop_front(cb_acc, D_T);
        cb_pop_front(cb_w, 1);

        uint32_t tmp;
        tmp = cur_l; cur_l = nxt_l; nxt_l = tmp;
        tmp = cur_acc; cur_acc = nxt_acc; nxt_acc = tmp;
    }

    cb_pop_front(cb_m, S);
    cb_pop_front(cb_M, 1);

    cb_wait_front(cur_l, 1);
    cb_wait_front(cur_acc, D_T);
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
    reconfig_data_format(cur_acc, cb_inv_l);
    mul_bcast_cols_init(cur_acc, cb_inv_l);
    for (uint32_t d0 = 0; d0 < D_T; d0 += 4) {
        const uint32_t cnt = (D_T - d0 < 4) ? (D_T - d0) : 4;
        tile_regs_acquire();
        for (uint32_t k = 0; k < cnt; ++k) {
            mul_tiles_bcast_cols(cur_acc, cb_inv_l, d0 + k, 0, k);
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
    cb_pop_front(cur_l, 1);
    cb_pop_front(cur_acc, D_T);
}
