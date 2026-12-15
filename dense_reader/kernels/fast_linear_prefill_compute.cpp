// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute for K-chunked M-blocked prefill of fast_linear (v2: hardware packer L1 FP32 accumulation
// via pack_reconfig_l1_acc + full 32-bit FP32 final readback via UnpackToDestFp32).
// ZERO copy_tile and ZERO format reconfig inside the K-loop!

#pragma GCC optimize("O2")

#include "dense_ops.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t MT_SUB = get_compile_time_arg_val(3);
    constexpr uint32_t M_SUBS = get_compile_time_arg_val(4);
    constexpr uint32_t S_GRP = get_compile_time_arg_val(5);
    constexpr bool GLU = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t GLU_ACT = get_compile_time_arg_val(7);
    constexpr bool HAS_RES = get_compile_time_arg_val(8) != 0;
    constexpr bool OUT32 = get_compile_time_arg_val(9) != 0;

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t M_BLK = M_SUBS * MT_SUB;
    constexpr uint32_t X_CHUNK = M_BLK * KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    constexpr uint32_t W_PUSH = S_GRP * CH_TILES;
    constexpr uint32_t B = MT_SUB * SBW;
    constexpr uint32_t ACC_CAP = S_GRP * M_SUBS * B;
    constexpr uint32_t OUT_SBW = GLU ? (SBW / 2) : SBW;
    constexpr uint32_t B_OUT = MT_SUB * OUT_SBW;
    static_assert(KT % KW == 0 && CHUNKS >= 2 && B <= 8, "fast_linear_prefill compute: KT % KW == 0, CHUNKS >= 2, B <= 8");
    static_assert(!GLU || (SBW % 2 == 0 && !HAS_RES), "fast_linear_prefill compute: GLU rules");

    const uint32_t n_sb = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_acc = 2, cb_res = 8, cb_out = 16;

    tk::mm_init(cb_x, cb_w, cb_out, SBW, MT_SUB, KW);

    for (uint32_t sb_base = 0; sb_base < n_sb; sb_base += S_GRP) {
        const uint32_t sg_cur = (n_sb - sb_base < S_GRP) ? (n_sb - sb_base) : S_GRP;

        // Phase 0 (HAS_RES): seed c_2 from c_8 (BF16 -> FP32) once before K-loop
        if constexpr (HAS_RES) {
            pack_reconfig_data_format(cb_acc);
            pack_reconfig_l1_acc(0);
            cb_reserve_back(cb_acc, ACC_CAP);
            reconfig_data_format_srca(cb_w, cb_res);
            tk::copy_init(cb_res);
            uint32_t slot = 0;
            for (uint32_t sg = 0; sg < sg_cur; ++sg) {
                for (uint32_t ms = 0; ms < M_SUBS; ++ms, ++slot) {
                    cb_wait_front(cb_res, B);
                    tile_regs_acquire();
                    for (uint32_t idx = 0; idx < B; ++idx) {
                        copy_tile(cb_res, idx, idx);
                    }
                    cb_pop_front(cb_res, B);
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t idx = 0; idx < B; ++idx) {
                        pack_tile<true>(idx, cb_acc, slot * B + idx);
                    }
                    tile_regs_release();
                }
            }
            cb_push_back(cb_acc, ACC_CAP);
            reconfig_data_format_srca(cb_res, cb_w);
            tk::mm_init_short(cb_x, cb_w, SBW, MT_SUB, KW);
        }

        // Phase 1: pure K-loop accumulating directly into FP32 L1 c_2 via hardware packer L1 acc
        pack_reconfig_data_format(cb_acc);
        for (uint32_t c = 0; c < CHUNKS; ++c) {
            cb_wait_front(cb_x, X_CHUNK);
            cb_wait_front(cb_w, W_PUSH);

            const bool do_l1_acc = HAS_RES || (c > 0);
            if (do_l1_acc) {
                cb_wait_front(cb_acc, ACC_CAP);
                cb_pop_front(cb_acc, ACC_CAP);
            }
            pack_reconfig_l1_acc(do_l1_acc ? 1 : 0);
            cb_reserve_back(cb_acc, ACC_CAP);

            uint32_t slot = 0;
            for (uint32_t sg = 0; sg < sg_cur; ++sg) {
                const uint32_t w_base = sg * CH_TILES;
                for (uint32_t ms = 0; ms < M_SUBS; ++ms, ++slot) {
                    const uint32_t x_base = ms * MT_SUB * KW;
                    tile_regs_acquire();
                    for (uint32_t k = 0; k < KW; ++k) {
                        matmul_block(cb_x, cb_w, x_base + k, w_base + k * SBW, 0, 0, SBW, MT_SUB, KW);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t idx = 0; idx < B; ++idx) {
                        pack_tile<true>(idx, cb_acc, slot * B + idx);
                    }
                    tile_regs_release();
                }
            }

            cb_push_back(cb_acc, ACC_CAP);
            cb_pop_front(cb_x, X_CHUNK);
            cb_pop_front(cb_w, W_PUSH);
        }

        // Phase 2: single finalization pass reading full 32-bit FP32 c_2 via UnpackToDestFp32 -> c_16
        pack_reconfig_l1_acc(0);
        pack_reconfig_data_format(cb_out);
        cb_wait_front(cb_acc, ACC_CAP);
        reconfig_data_format_srca(cb_w, cb_acc);
        tk::copy_init(cb_acc);

        uint32_t slot = 0;
        for (uint32_t sg = 0; sg < sg_cur; ++sg) {
            for (uint32_t ms = 0; ms < M_SUBS; ++ms, ++slot) {
                tile_regs_acquire();
                if constexpr (GLU || (HAS_RES && !OUT32)) {
                    if (slot > 0) {
                        tk::copy_init(cb_acc);
                    }
                }
                for (uint32_t idx = 0; idx < B; ++idx) {
                    copy_tile(cb_acc, slot * B + idx, idx);
                }
                if constexpr (GLU) {
                    constexpr uint32_t H = SBW / 2;
                    silu_tile_init();
                    for (uint32_t m = 0; m < MT_SUB; ++m) {
                        for (uint32_t p = 0; p < H; ++p) {
                            const uint32_t dg = m * SBW + 2 * p;
                            if constexpr (GLU_ACT == 1) {
                                tk::gelu_full(dg);
                            } else {
                                silu_tile(dg);
                            }
                        }
                    }
                    mul_binary_tile_init();
                    for (uint32_t m = 0; m < MT_SUB; ++m) {
                        for (uint32_t p = 0; p < H; ++p) {
                            const uint32_t dg = m * SBW + 2 * p;
                            mul_binary_tile(dg, dg + 1, m * H + p);
                        }
                    }
                } else if constexpr (HAS_RES && !OUT32) {
                    silu_tile_init();
                    for (uint32_t idx = 0; idx < B; ++idx) {
                        tk::round_full(idx);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, B_OUT);
                for (uint32_t idx = 0; idx < B_OUT; ++idx) {
                    pack_tile(idx, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, B_OUT);
            }
        }
        cb_pop_front(cb_acc, ACC_CAP);

        if (sb_base + S_GRP < n_sb) {
            reconfig_data_format_srca(cb_acc, cb_w);
            tk::mm_init_short(cb_x, cb_w, SBW, MT_SUB, KW);
        }
    }
}
