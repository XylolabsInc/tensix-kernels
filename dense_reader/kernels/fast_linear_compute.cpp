// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of dense_reader/fast_linear.py: K-innermost matmul_block accumulation directly in
// FP32 Dst registers across subblocks of MT x SBW output tiles with zero L1 accumulator traffic.
// Optional fused output stages in-place in Dst:
//   - GLU (interleaved [g0, u0, ...] weight subblocks -> act(gate) * up, SBW / 2 tiles out)
//   - HAS_RES (preload residual tiles into FP32 Dst before matmul_block, round_full -> bf16)
//   - OUT32 (pack FP32 Dst directly without bf16 rounding)

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "split.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t MT = get_compile_time_arg_val(3);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(4);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr bool X_STREAM = get_compile_time_arg_val(5) != 0;
    constexpr bool GLU = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t GLU_ACT = get_compile_time_arg_val(7);
    constexpr int GLU_ITER = get_compile_time_arg_val(8);
    constexpr bool HAS_RES = get_compile_time_arg_val(9) != 0;
    constexpr bool OUT32 = get_compile_time_arg_val(10) != 0;
    constexpr bool HAS_SCALE = get_compile_time_arg_val(11) != 0;
    constexpr bool HAS_RES2 = get_compile_time_arg_val(12) != 0;

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    constexpr uint32_t X_STRIDE = X_STREAM ? KW : KT;
    constexpr uint32_t OUT_SBW = GLU ? (SBW / 2) : SBW;
    static_assert(KT % KW == 0 && MT * SBW <= 8, "fast_linear compute: KT % KW == 0 and MT * SBW <= 8");
    static_assert(X_STREAM || MT == 1, "fast_linear compute: resident X requires MT == 1");
    static_assert(!GLU || (SBW % 2 == 0 && !HAS_RES), "fast_linear compute: GLU requires even SBW and no HAS_RES");
    static_assert(!HAS_RES2 || (HAS_RES && !GLU && !OUT32 && MT * SBW <= 7), "fast_linear compute: HAS_RES2 requires HAS_RES, !GLU, !OUT32, MT*SBW<=7");
    static_assert(!(HAS_RES && GLU_ACT == 2), "fast_linear compute: HAS_RES cannot combine with relu2");
    static_assert(!HAS_SCALE || GLU, "fast_linear compute: HAS_SCALE requires GLU");

    const uint32_t n_sb = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 4, cb_sc = 5, cb_res = 8, cb_res2 = 9, cb_out = 16;

    tk::mm_init(cb_x, cb_w, cb_out, SBW, MT, X_STRIDE);
    if constexpr (!X_STREAM) {
        cb_wait_front(cb_x, KT);
    }
    if constexpr (HAS_SCALE) {
        cb_wait_front(cb_sc, 1);
    }

    uint32_t g = 0;
    for (uint32_t s = 0; s < n_sb; ++s) {
        tile_regs_acquire();
        if constexpr (HAS_RES) {
            cb_wait_front(cb_res, MT * SBW);
            reconfig_data_format_srca(cb_w, cb_res);
            tk::copy_init(cb_res);
            for (uint32_t idx = 0; idx < MT * SBW; ++idx) {
                copy_tile(cb_res, idx, idx);
            }
            cb_pop_front(cb_res, MT * SBW);
            reconfig_data_format_srca(cb_res, cb_w);
            tk::mm_init_short(cb_x, cb_w, SBW, MT, X_STRIDE);
        } else if constexpr (GLU || GLU_ACT == 2) {
            if (s > 0) {
                tk::mm_init_short(cb_x, cb_w, SBW, MT, X_STRIDE);
            }
        }

        for (uint32_t c = 0; c < CHUNKS; ++c, ++g) {
            const uint32_t cw = (SPLIT && tk::split_writer<SPLIT_ARG>(g)) ? cb_w2 : cb_w;
            if constexpr (X_STREAM) {
                cb_wait_front(cb_x, MT * KW);
            }
            cb_wait_front(cw, CH_TILES);
            for (uint32_t k = 0; k < KW; ++k) {
                const uint32_t x_idx = X_STREAM ? k : (c * KW + k);
                matmul_block(cb_x, cw, x_idx, k * SBW, 0, 0, SBW, MT, X_STRIDE);
            }
            cb_pop_front(cw, CH_TILES);
            if constexpr (X_STREAM) {
                cb_pop_front(cb_x, MT * KW);
            }
        }

        if constexpr (GLU) {
            constexpr uint32_t H = SBW / 2;
            silu_tile_init();
            for (uint32_t m = 0; m < MT; ++m) {
                for (uint32_t p = 0; p < H; ++p) {
                    const uint32_t dg = m * SBW + 2 * p;
                    if constexpr (GLU_ACT == 1) {
                        if constexpr (GLU_ITER > 0) {
                            tk::gelu_rows<GLU_ITER>(dg);
                        } else {
                            tk::gelu_full(dg);
                        }
                    } else if constexpr (GLU_ITER > 0) {
                        tk::silu_rows<GLU_ITER>(dg);
                    } else {
                        silu_tile(dg);
                    }
                }
            }
            mul_binary_tile_init();
            for (uint32_t m = 0; m < MT; ++m) {
                for (uint32_t p = 0; p < H; ++p) {
                    const uint32_t dg = m * SBW + 2 * p;
                    const uint32_t du = dg + 1;
                    const uint32_t dout = m * H + p;
                    if constexpr (GLU_ITER > 0) {
                        tk::mul_rows(dg, du, dout);
                    } else {
                        mul_binary_tile(dg, du, dout);
                    }
                }
            }
            if constexpr (HAS_SCALE) {
                constexpr uint32_t SC_DST = MT * H;
                reconfig_data_format_srca(cb_w, cb_sc);
                tk::copy_init(cb_sc);
                copy_tile(cb_sc, 0, SC_DST);
                mul_binary_tile_init();
                for (uint32_t m = 0; m < MT; ++m) {
                    for (uint32_t p = 0; p < H; ++p) {
                        const uint32_t dout = m * H + p;
                        if constexpr (GLU_ITER > 0) {
                            tk::mul_rows(dout, SC_DST, dout);
                        } else {
                            mul_binary_tile(dout, SC_DST, dout);
                        }
                    }
                }
                reconfig_data_format_srca(cb_sc, cb_w);
            }
        } else if constexpr (GLU_ACT == 2) {
            silu_tile_init();
            for (uint32_t idx = 0; idx < MT * SBW; ++idx) {
                if constexpr (GLU_ITER > 0) {
                    tk::relu2_rows<GLU_ITER>(idx);
                } else {
                    tk::relu2_full(idx);
                }
            }
        } else if constexpr (HAS_RES && !OUT32) {
            silu_tile_init();
            for (uint32_t idx = 0; idx < MT * SBW; ++idx) {
                tk::round_full(idx);
            }
            if constexpr (HAS_RES2) {
                constexpr uint32_t R2_DST = MT * SBW;
                cb_wait_front(cb_res2, MT * SBW);
                reconfig_data_format_srca(cb_w, cb_res2);
                for (uint32_t idx = 0; idx < MT * SBW; ++idx) {
                    tk::copy_init(cb_res2);
                    copy_tile(cb_res2, idx, R2_DST);
                    add_binary_tile_init();
                    add_binary_tile(idx, R2_DST, idx);
                    silu_tile_init();
                    tk::round_full(idx);
                }
                cb_pop_front(cb_res2, MT * SBW);
                reconfig_data_format_srca(cb_res2, cb_w);
            }
        }

        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, MT * OUT_SBW);
        for (uint32_t idx = 0; idx < MT * OUT_SBW; ++idx) {
            pack_tile(idx, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, MT * OUT_SBW);
    }

    if constexpr (HAS_SCALE) {
        cb_pop_front(cb_sc, 1);
    }
    if constexpr (!X_STREAM) {
        cb_pop_front(cb_x, KT);
    }
}
