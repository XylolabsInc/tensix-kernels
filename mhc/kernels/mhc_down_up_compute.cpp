// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute for mhc_down_mid (MODE=0), mhc_up_combine (MODE=1), and fused mhc_down_up (MODE=2):
// - Phase 1a (MODE 0/2): Split-K matmul of cb_x (4*nj tiles) against NS subblocks of SBW W_down tiles -> FP32 cb_part.
// - Phase 1b (MODE 0/2, cores 0..NT-1): G-way exact FP32 SFPU row-0 sum (VectorMode::R, ITER=2) using sum4 batches +
//   remainder; cores 0..LR_T-1 apply *0.25 + SiLU -> cb_act_local; core LR_T (if USE_COMBINE) applies *0.25 + sigmoid
//   + *2.0 -> cb_inj_local.
// - Phase 2a/2b (MODE 1/2): per hidden tile t in 0..nj-1, act_all @ W_up (4 streams into Dst 0..3) + in-Dst sigmoid
//   -> cb_sig; then combine with cb_ns (0.25 * normed) via exact FP32 SFPU dot2 + fma1 + fma1 (FPU_COMBINE=0) or BF16
//   FPU mul_tiles + sum4 (FPU_COMBINE=1) -> cb_out.

#include "mhc_sfpu.h"

constexpr uint32_t cb_x = 0, cb_wd0 = 1, cb_wd1 = 2, cb_part = 3, cb_recv = 4;
constexpr uint32_t cb_act_local = 5, cb_inj_local = 6, cb_act_all = 7;
constexpr uint32_t cb_wup0 = 8, cb_wup1 = 9, cb_ns = 10, cb_sig = 11, cb_out = 16;

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t LR_T = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NS = get_compile_time_arg_val(3);
    constexpr uint32_t SBW = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr bool USE_COMBINE = get_compile_time_arg_val(6) != 0;
    constexpr bool FPU_COMBINE = get_compile_time_arg_val(7) != 0;

    const uint32_t cid = get_arg_val<uint32_t>(0);
    const uint32_t nj = get_arg_val<uint32_t>(1);
    const uint32_t nk = 4 * nj;

    if constexpr (MODE == 1) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_all, cb_wup0, cb_sig);
    } else {
        compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_wd0, cb_part);
    }

    // Phase 1a + 1b: Split-K W_down + G-way FP32 reduction + activations.
    if constexpr (MODE == 0 || MODE == 2) {
        if (nj > 0) {
            const uint32_t sb_tiles = nk * SBW;
            cb_wait_front(cb_x, nk);
            pack_reconfig_data_format(cb_part);
            reconfig_data_format(cb_wd0, cb_x);
            matmul_init(cb_x, cb_wd0, 0);

            for (uint32_t sb = 0; sb < NS; ++sb) {
                const uint32_t cw = (sb & 1u) ? cb_wd1 : cb_wd0;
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
            const bool is_act = cid < LR_T;
            const bool is_inj = USE_COMBINE && (cid == LR_T);
            const uint32_t out_cb = is_act ? cb_act_local : cb_inj_local;
            if (is_act || is_inj) {
                cb_reserve_back(out_cb, 1);
                reconfig_data_format_srca(cb_recv);
                pack_reconfig_data_format(out_cb);
                copy_init(cb_recv);

                tile_regs_acquire();
                copy_tile(cb_recv, 0, 0);
                uint32_t g = 1;
                while (g + 3 <= G) {
                    copy_tile(cb_recv, g, 1);
                    copy_tile(cb_recv, g + 1, 2);
                    copy_tile(cb_recv, g + 2, 3);
                    add_binary_tile_init();
                    mhc::sum4_rows<2>();
                    mhc::wait_sfpu();
                    g += 3;
                }
                if (g + 2 == G) {
                    copy_tile(cb_recv, g, 1);
                    copy_tile(cb_recv, g + 1, 2);
                    add_binary_tile_init();
                    mhc::sum3_rows<2>();
                    mhc::wait_sfpu();
                } else if (g + 1 == G) {
                    copy_tile(cb_recv, g, 1);
                    add_binary_tile_init();
                    mhc::sum2_rows<2>();
                    mhc::wait_sfpu();
                }
                if (is_act) {
                    silu_tile_init();
                    mhc::quarter_silu_rows<2>(0);
                } else {
                    sigmoid_tile_init();
                    mhc::quarter_sig2_rows<2>(0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, out_cb);
                tile_regs_release();
                cb_push_back(out_cb, 1);
            }
            cb_pop_front(cb_recv, G);
        }
    }

    // Phase 2a + 2b: W_up + sigmoid + 4-stream combine.
    if constexpr (MODE == 1 || MODE == 2) {
        if (nj > 0) {
            constexpr uint32_t WU_TILES = 4 * LR_T;
            cb_wait_front(cb_act_all, LR_T);
            cb_wait_front(cb_ns, nk);

            for (uint32_t t = 0; t < nj; ++t) {
                const uint32_t cw = (t & 1u) ? cb_wup1 : cb_wup0;
                cb_wait_front(cw, WU_TILES);
                cb_reserve_back(cb_sig, 4);

                // Phase 2a: up[0..3] = act_all @ W_up[t] + in-Dst sigmoid -> cb_sig
                reconfig_data_format(cw, cb_act_all);
                matmul_init(cb_act_all, cw, 0);
                pack_reconfig_data_format(cb_sig);
                tile_regs_acquire();
                for (uint32_t s = 0; s < 4; ++s) {
                    for (uint32_t k = 0; k < LR_T; ++k) {
                        matmul_tiles(cb_act_all, cw, k, s * LR_T + k, s);
                    }
                }
                sigmoid_tile_init();
                for (uint32_t s = 0; s < 4; ++s) {
                    mhc::sigmoid_rows<FPU_COMBINE, 2>(s);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t s = 0; s < 4; ++s) {
                    pack_tile(s, cb_sig);
                }
                tile_regs_release();
                cb_push_back(cb_sig, 4);
                cb_pop_front(cw, WU_TILES);

                // Phase 2b: mixed[t] = sum_{s=0..3} sig[s] * (0.25 * normed[t, s]) -> cb_out
                cb_wait_front(cb_sig, 4);
                cb_reserve_back(cb_out, 1);
                pack_reconfig_data_format(cb_out);

                if constexpr (FPU_COMBINE) {
                    reconfig_data_format(cb_sig, cb_ns);
                    mul_init(cb_sig, cb_ns);
                    tile_regs_acquire();
                    for (uint32_t s = 0; s < 4; ++s) {
                        mul_tiles(cb_sig, cb_ns, s, t * 4 + s, s);
                    }
                    add_binary_tile_init();
                    mhc::sum4_rows<2>();
                    mhc::round_rows<2>(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_out);
                    tile_regs_release();
                } else {
                    tile_regs_acquire();
                    reconfig_data_format_srca(cb_sig);
                    copy_init(cb_sig);
                    copy_tile(cb_sig, 0, 0);
                    copy_tile(cb_sig, 1, 1);
                    reconfig_data_format_srca(cb_ns);
                    copy_init(cb_ns);
                    copy_tile(cb_ns, t * 4 + 0, 2);
                    copy_tile(cb_ns, t * 4 + 1, 3);
                    add_binary_tile_init();
                    mhc::dot2_rows<2>();
                    mhc::wait_sfpu();

                    reconfig_data_format_srca(cb_sig);
                    copy_init(cb_sig);
                    copy_tile(cb_sig, 2, 1);
                    reconfig_data_format_srca(cb_ns);
                    copy_init(cb_ns);
                    copy_tile(cb_ns, t * 4 + 2, 2);
                    add_binary_tile_init();
                    mhc::fma1_rows<2>();
                    mhc::wait_sfpu();

                    reconfig_data_format_srca(cb_sig);
                    copy_init(cb_sig);
                    copy_tile(cb_sig, 3, 1);
                    reconfig_data_format_srca(cb_ns);
                    copy_init(cb_ns);
                    copy_tile(cb_ns, t * 4 + 3, 2);
                    add_binary_tile_init();
                    mhc::fma1_rows<2>();
                    mhc::round_rows<2>(0);
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_tile(0, cb_out);
                    tile_regs_release();
                }

                cb_push_back(cb_out, 1);
                cb_pop_front(cb_sig, 4);
            }

            cb_pop_front(cb_act_all, LR_T);
            cb_pop_front(cb_ns, nk);
        }
    }
}
