// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute for moe_router_fused (router_fused.py):
// Phase 1a: Split-K HiFi4 matmul of core's nk x-tiles against NS subblocks of SBW router weight tiles (cb_w0 for even
//           subblocks, cb_w1 for odd subblocks), packing FP32 partials to cb_part.
// Phase 1b (cores 0..NT-1): exact FP32 G-way SFPU reduction over row 0 (VectorMode::R, ITER=2 covers all 32 columns of
//           row 0 across faces 0 and 1) using batched sum4 + remainder in Dst -> cb_red_out.

#include "dense_ops.h"

constexpr uint32_t cb_x = 0, cb_w0 = 1, cb_w1 = 2, cb_recv = 3;
constexpr uint32_t cb_part = 16, cb_red_out = 17;

#if defined(TRISC_MATH)
namespace ckernel::sfpu {
template <int ITER>
inline void rf_sum4() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::vFloat v2 = sfpi::dst_reg[2 * S];
        sfpi::vFloat v3 = sfpi::dst_reg[3 * S];
        sfpi::dst_reg[0] = (v0 + v1) + (v2 + v3);
        sfpi::dst_reg++;
    }
}
template <int ITER>
inline void rf_sum3() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::vFloat v2 = sfpi::dst_reg[2 * S];
        sfpi::dst_reg[0] = (v0 + v1) + v2;
        sfpi::dst_reg++;
    }
}
template <int ITER>
inline void rf_sum2() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::dst_reg[0] = v0 + v1;
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

ALWI void wait_sfpu() {
#ifdef TRISC_MATH
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_MATH, ckernel::p_stall::WAIT_SFPU);
#endif
}

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t SBW = get_compile_time_arg_val(1);
    constexpr uint32_t NS = get_compile_time_arg_val(2);
    constexpr uint32_t G = get_compile_time_arg_val(3);

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t nk = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w0, cb_part);

    if (nk > 0) {
        const uint32_t sb_tiles = nk * SBW;
        cb_wait_front(cb_x, nk);
        pack_reconfig_data_format(cb_part);
        matmul_init(cb_x, cb_w0, 0);

        for (uint32_t sb = 0; sb < NS; ++sb) {
            const uint32_t cw = (sb & 1u) ? cb_w1 : cb_w0;
            cb_wait_front(cw, sb_tiles);
            cb_reserve_back(cb_part, SBW);
            tile_regs_acquire();
            for (uint32_t k = 0; k < nk; ++k) {
                for (uint32_t j = 0; j < SBW; ++j) {
                    matmul_tiles(cb_x, cw, k, k * SBW + j, j);
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < SBW; ++j) {
                pack_tile(j, cb_part);
            }
            tile_regs_release();
            cb_push_back(cb_part, SBW);
            cb_pop_front(cw, sb_tiles);
        }
        cb_pop_front(cb_x, nk);
    }

    if (cid < NT) {
        cb_wait_front(cb_recv, G);
        cb_reserve_back(cb_red_out, 1);
        reconfig_data_format_srca(cb_recv);
        pack_reconfig_data_format(cb_red_out);
        copy_init(cb_recv);

        tile_regs_acquire();
        copy_tile(cb_recv, 0, 0);
        uint32_t g = 1;
        while (g + 3 <= G) {
            copy_tile(cb_recv, g, 1);
            copy_tile(cb_recv, g + 1, 2);
            copy_tile(cb_recv, g + 2, 3);
            add_binary_tile_init();
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, rf_sum4, (2), 0, VectorMode::R));
            wait_sfpu();
            g += 3;
        }
        if (g + 2 == G) {
            copy_tile(cb_recv, g, 1);
            copy_tile(cb_recv, g + 1, 2);
            add_binary_tile_init();
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, rf_sum3, (2), 0, VectorMode::R));
            wait_sfpu();
        } else if (g + 1 == G) {
            copy_tile(cb_recv, g, 1);
            add_binary_tile_init();
            MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, rf_sum2, (2), 0, VectorMode::R));
            wait_sfpu();
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_red_out);
        tile_regs_release();
        cb_push_back(cb_red_out, 1);
        cb_pop_front(cb_recv, G);
    }
}
