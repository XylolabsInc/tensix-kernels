// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of moe/moe_fast.py's down_fast kernel: accumulates K chosen experts' down projections
// in FP32 Dst registers with optional fused residual preload (HAS_RES) and fused weighted
// down_bias matmul (HAS_BIAS: sum_s scores[s] * down_bias[ids[s]]), rounded once to BF16.

#include "dense_ops.h"
#include "split.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_meta = 3, cb_w2 = 4;
constexpr uint32_t cb_bscale = 6, cb_dbias = 7, cb_res = 8, cb_out = 16;

void kernel_main() {
    constexpr uint32_t KTOT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr bool DYN = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(4);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr bool FULL = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t KBLOCK = get_compile_time_arg_val(6);
    constexpr bool HAS_RES = get_compile_time_arg_val(7) != 0;
    constexpr bool HAS_BIAS = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t ET = get_compile_time_arg_val(9);
    constexpr uint32_t IT = get_compile_time_arg_val(10);
    constexpr uint32_t CH_PER_E = (IT > 0u) ? ((IT + KW - 1u) / KW) : (KTOT / KW);
    constexpr uint32_t TAIL_K = (IT > 0u) ? (IT % KW) : 0u;
    constexpr uint32_t K = (IT > 0u) ? (KTOT / IT) : 1u;
    static_assert(KBLOCK <= 1, "moe_fast_dn: KBLOCK is 0 or 1");
    static_assert(
        (TAIL_K == 0u || !DYN) && (IT == 0u ? (KTOT % KW == 0u) : (KTOT % IT == 0u && KW >= 1u && KW <= IT)) &&
            NC <= (FULL ? 8 : 4),
        "moe_fast_dn: blocks");

    uint32_t chunks = (IT > 0u) ? (K * CH_PER_E) : (KTOT / KW);
    if constexpr (DYN) {
        cb_wait_front(cb_meta, 1);
        chunks = read_tile_value(cb_meta, 0, 0);
        cb_pop_front(cb_meta, 1);
    }
    tk::mm_init(cb_x, cb_w, cb_out, NC, 1, KW, KBLOCK);
    tile_regs_acquire();
    if constexpr (HAS_RES) {
        cb_wait_front(cb_res, NC);
        reconfig_data_format_srca(cb_w, cb_res);
        tk::copy_init(cb_res);
        for (uint32_t j = 0; j < NC; ++j) {
            copy_tile(cb_res, j, j);
        }
        cb_pop_front(cb_res, NC);
        reconfig_data_format_srca(cb_res, cb_w);
        tk::mm_init_short(cb_x, cb_w, NC, 1, KW, KBLOCK);
    }
    uint32_t c_e = 0;
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t cw = (SPLIT && tk::split_writer<SPLIT_ARG>(c)) ? cb_w2 : cb_w;
        cb_wait_front(cb_x, KW);
        cb_wait_front(cw, KW * NC);
        if constexpr (TAIL_K == 0u) {
            for (uint32_t k = 0; k < KW; ++k) {
                matmul_block(cb_x, cw, k, k * NC, 0, KBLOCK, NC, 1, KW);
            }
        } else {
            const uint32_t ck = (c_e + 1u == CH_PER_E) ? TAIL_K : KW;
            for (uint32_t k = 0; k < ck; ++k) {
                matmul_block(cb_x, cw, k, k * NC, 0, KBLOCK, NC, 1, KW);
            }
            if (++c_e == CH_PER_E) {
                c_e = 0;
            }
        }
        tk::pop(cw, KW * NC);
        tk::pop(cb_x, KW);
    }
    if constexpr (HAS_BIAS) {
        cb_wait_front(cb_bscale, ET);
        cb_wait_front(cb_dbias, ET * NC);
        reconfig_data_format_srca(cb_w, cb_dbias);
        tk::mm_init_short(cb_bscale, cb_dbias, NC, 1, ET, 0);
        for (uint32_t et = 0; et < ET; ++et) {
            matmul_block(cb_bscale, cb_dbias, et, et * NC, 0, 0, NC, 1, ET);
        }
        cb_pop_front(cb_bscale, ET);
        cb_pop_front(cb_dbias, ET * NC);
    }
    if constexpr (HAS_RES || HAS_BIAS) {
        silu_tile_init();
        for (uint32_t j = 0; j < NC; ++j) {
            tk::round_full(j);
        }
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(cb_out, NC);
    for (uint32_t j = 0; j < NC; ++j) {
        pack_tile(j, cb_out);
    }
    tile_regs_release();
    cb_push_back(cb_out, NC);
}
