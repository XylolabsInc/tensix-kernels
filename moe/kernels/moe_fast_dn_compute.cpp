// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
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
    static_assert(KBLOCK <= 1, "moe_fast_dn: KBLOCK is 0 or 1");
    static_assert(KTOT % KW == 0 && NC <= (FULL ? 8 : 4), "moe_fast_dn: blocks");

    uint32_t chunks = KTOT / KW;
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
    for (uint32_t c = 0; c < chunks; ++c) {
        const uint32_t cw = (SPLIT && tk::split_writer<SPLIT_ARG>(c)) ? cb_w2 : cb_w;
        cb_wait_front(cb_x, KW);
        cb_wait_front(cw, KW * NC);
        for (uint32_t k = 0; k < KW; ++k) {
            matmul_block(cb_x, cw, k, k * NC, 0, KBLOCK, NC, 1, KW);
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
