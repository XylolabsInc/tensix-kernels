// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of moe/moe_relu2.py's up_relu2_rows kernel (R <= 32 rows): accumulates NC <= 4 tiles
// into FP32 Dst 0 .. NC - 1 (full sync = 8 FP32 Dst tiles), applies ReLU^2 across all 32 rows,
// copies the per-row routing weight tile from cb_ws into Dst NC (<= 4), multiplies, and packs.

#include "dense_ops.h"
#include "split.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_ws = 2, cb_meta = 3, cb_w2 = 4, cb_out = 16;

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(3);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t LIM_BITS = get_compile_time_arg_val(4);
    constexpr uint32_t TWO_INV_LIM_BITS = get_compile_time_arg_val(5);
    static_assert(NC >= 1 && NC <= 4 && KT % KW == 0, "moe_upr compute");

    cb_wait_front(cb_meta, 1);
    const uint32_t units = read_tile_value(cb_meta, 0, 0);
    cb_pop_front(cb_meta, 1);

    tk::mm_init(cb_x, cb_w, cb_out, NC, 1, KT, 0);
    cb_wait_front(cb_x, KT);
    uint32_t g = 0;
    for (uint32_t u = 0; u < units; ++u) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT / KW; ++c, ++g) {
            const uint32_t cw = (SPLIT && tk::split_writer<SPLIT_ARG>(g)) ? cb_w2 : cb_w;
            cb_wait_front(cw, KW * NC);
            for (uint32_t k = 0; k < KW; ++k) {
                matmul_block(cb_x, cw, c * KW + k, k * NC, 0, 0, NC, 1, KT);
            }
            tk::pop(cw, KW * NC);
        }
        silu_tile_init();
        for (uint32_t p = 0; p < NC; ++p) {
            if constexpr (LIM_BITS == 0u) {
                tk::relu2_full(p);
            } else {
                tk::clamped_relu2_full<LIM_BITS, TWO_INV_LIM_BITS>(p);
            }
        }
        reconfig_data_format_srca(cb_w, cb_ws);
        tk::copy_init(cb_ws);
        cb_wait_front(cb_ws, 1);
        copy_tile(cb_ws, 0, NC);
        mul_binary_tile_init();
        for (uint32_t p = 0; p < NC; ++p) {
            mul_binary_tile(p, NC, p);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, NC);
        for (uint32_t p = 0; p < NC; ++p) {
            pack_tile(p, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, NC);
        tk::pop(cb_ws, 1);

        reconfig_data_format_srca(cb_ws, cb_w);
        tk::mm_init_short(cb_x, cb_w, NC, 1, KT, 0);
    }
    tk::pop(cb_x, KT);
}
