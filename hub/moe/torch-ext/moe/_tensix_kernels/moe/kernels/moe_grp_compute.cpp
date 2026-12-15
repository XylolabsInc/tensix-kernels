// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// Modified by Xylolabs, 2026: the matmul_block loop rewritten for the grouped experts' MB row tiles of gathered rows,
// the GLU and the routing coefficients in dest, then the down projection of the unit's h. Adapted from
// tenstorrent/tt-metal v0.81.1,
// ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp.
// SPDX-License-Identifier: Apache-2.0
//
// Compute of moe_grouped.experts (moe_grouped.py; the walk of moe_grp.h, read as moe_grp_reader.cpp reads it). Per
// sub-unit (expert e, part j of the I split):
// - gate/up: per block of w tiles (gate p, up p, ...) an MB x w block of float32 dest (full sync, at most 8 tiles),
//   started from the bias tiles (BIAS), accumulated over all of K (x's MB row tiles in c_0 times the weight chunks
//   of c_1); then per pair act(gate) * up (ACT as moe_gu_compute.cpp: silu, gelu_tanh, swiglu_oai) times the row
//   tile's coefficient tile (c_2), packed as bf16 into h (c_24: MB rows of ITJ tiles, at the pair's column);
// - down: per block of w down columns an MB x w block of float32 dest accumulated over part j's I rows in increasing
//   order (h times the weight chunks), packed as float32 (c_16) for the writer.
//
// CBs: c_0 x (MB x KT, bf16), c_1 the weight ring (BFP4_b, SLOT tiles a chunk), c_2 the coefficient tiles (MB,
//      bf16), c_3 the sub-unit count and each sub-unit's [e, j, v], c_5 bias tiles (BIAS, SB a block), c_16 out
//      (float32, MB x SBD a block), c_24 h (bf16, MB x ITJ).

#include "dense_ops.h"
#include "moe_grp.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_c = 2, cb_meta = 3, cb_b = 5, cb_out = 16, cb_h = 24;

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(2);
    constexpr uint32_t BANKS = get_compile_time_arg_val(3);
    constexpr uint32_t CPB = get_compile_time_arg_val(4);
    constexpr uint32_t MB = get_compile_time_arg_val(5);
    constexpr uint32_t SB = get_compile_time_arg_val(6);
    constexpr uint32_t SBD = get_compile_time_arg_val(7);
    constexpr uint32_t KWD = get_compile_time_arg_val(8);
    constexpr uint32_t NH = get_compile_time_arg_val(9);
    constexpr bool BIAS = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t ACT = get_compile_time_arg_val(11);
    constexpr uint32_t KBLOCK = get_compile_time_arg_val(12);
    constexpr bool ROT = get_compile_time_arg_val(13) != 0;
    constexpr uint32_t SLOT = get_compile_time_arg_val(14);
    constexpr uint32_t ITJ = get_compile_time_arg_val(15);  // h's row stride: the most pairs a part holds
    static_assert(ACT <= 3 && KBLOCK <= 1, "moe_grouped experts: act, kblock");
    static_assert(
        (ACT == 3 ? (MB * SB + MB <= 8) : (MB * SB <= 8 && SB % 2 == 0)) && MB * SBD <= 8 && KT % KW == 0,
        "moe_grouped experts: blocks");
    using Part = grp::Part<PAIRS, BANKS, NH>;
    const uint32_t sl = 0;  // runtime args: the down slices, as the reader's

    cb_wait_front(cb_meta, 1);
    const uint32_t mine = read_tile_value(cb_meta, 0, 0);
    cb_pop_front(cb_meta, 1);

    tk::mm_init(cb_x, cb_w, cb_h, SB, MB, KT, KBLOCK);
    for (uint32_t n = 0; n < mine; ++n) {
        cb_wait_front(cb_meta, 1);
        const uint32_t e = read_tile_value(cb_meta, 0, 0);
        const uint32_t j = read_tile_value(cb_meta, 0, 1);
        const uint32_t v = read_tile_value(cb_meta, 0, 2);
        cb_pop_front(cb_meta, 1);
        const Part part(j);
        const uint32_t sb = grp::start_bank<BANKS, ROT>(v);

        cb_wait_front(cb_x, MB * KT);
        cb_wait_front(cb_c, MB);
        cb_reserve_back(cb_h, MB * ITJ);
        for (uint32_t bi = 0; bi < BANKS; ++bi) {
            const uint32_t b = (sb + bi) % BANKS;
            const uint32_t rank = grp::rank_of<BANKS>(b, e);
            if (rank < part.r0 || rank >= part.r1) {
                continue;
            }
            const uint32_t cnt = (ACT == 3) ? grp::pair_count<PAIRS, BANKS>(rank) : 2 * grp::pair_count<PAIRS, BANKS>(rank);
            const uint32_t pbase = grp::pair_first<PAIRS, BANKS>(rank) - part.p0;  // the bank's first pair in h
            for (uint32_t c0 = 0; c0 < cnt; c0 += SB) {
                const uint32_t w = grp::min_u(SB, cnt - c0);
                const uint32_t np = w / 2;
                tile_regs_acquire();
                if constexpr (BIAS) {
                    // the block's bias into dest, the same tiles for each row tile; the K loop accumulates on it
                    reconfig_data_format_srca(cb_w, cb_b);
                    tk::copy_init(cb_b);
                    cb_wait_front(cb_b, SB);
                    for (uint32_t m = 0; m < MB; ++m) {
                        for (uint32_t t = 0; t < w; ++t) {
                            copy_tile(cb_b, t, m * w + t);
                        }
                    }
                    tk::pop(cb_b, SB);
                    reconfig_data_format_srca(cb_b, cb_w);
                }
                tk::mm_init_short(cb_x, cb_w, w, MB, KT, KBLOCK);
                for (uint32_t kc = 0; kc < KT; kc += KW) {
                    cb_wait_front(cb_w, SLOT);
                    for (uint32_t k = 0; k < KW; ++k) {
                        matmul_block(cb_x, cb_w, kc + k, k * w, 0, KBLOCK, w, MB, KT);
                    }
                    tk::pop(cb_w, SLOT);
                }
                if constexpr (ACT == 3) {
                    silu_tile_init();
                    for (uint32_t m = 0; m < MB; ++m) {
                        for (uint32_t t = 0; t < w; ++t) {
                            tk::relu2_full(m * w + t);
                        }
                    }
                    reconfig_data_format_srca(cb_w, cb_c);
                    tk::copy_init(cb_c);
                    for (uint32_t m = 0; m < MB; ++m) {
                        copy_tile(cb_c, m, MB * w + m);
                    }
                    mul_binary_tile_init();
                    for (uint32_t m = 0; m < MB; ++m) {
                        for (uint32_t t = 0; t < w; ++t) {
                            mul_binary_tile(m * w + t, MB * w + m, m * w + t);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t m = 0; m < MB; ++m) {
                        for (uint32_t t = 0; t < w; ++t) {
                            pack_tile<true>(m * w + t, cb_h, m * ITJ + pbase + c0 + t);
                        }
                    }
                    tile_regs_release();
                    reconfig_data_format_srca(cb_c, cb_w);
                } else {
                    // act(gate) * up into the gate's dest tile (gelu_tanh with ACT 1; swiglu_oai's halves with ACT 2)
                    silu_tile_init();  // (gelu_tanh's and swiglu_oai's sigmoid is silu's)
                    for (uint32_t m = 0; m < MB; ++m) {
                        for (uint32_t p = 0; p < np; ++p) {
                            const uint32_t g = m * w + 2 * p;
                            if constexpr (ACT == 2) {
                                tk::oai_gate_full(g);
                                tk::oai_up_full(g + 1);
                            } else if constexpr (ACT == 1) {
                                tk::gelu_full(g);
                            } else {
                                silu_tile(g);
                            }
                        }
                    }
                    mul_binary_tile_init();
                    for (uint32_t m = 0; m < MB; ++m) {
                        for (uint32_t p = 0; p < np; ++p) {
                            mul_binary_tile(m * w + 2 * p, m * w + 2 * p + 1, m * w + 2 * p);
                        }
                    }
                    // times the row tile's coefficients: its tile into the free dest m x w + 1
                    reconfig_data_format_srca(cb_w, cb_c);
                    tk::copy_init(cb_c);
                    for (uint32_t m = 0; m < MB; ++m) {
                        copy_tile(cb_c, m, m * w + 1);
                    }
                    mul_binary_tile_init();
                    for (uint32_t m = 0; m < MB; ++m) {
                        for (uint32_t p = 0; p < np; ++p) {
                            mul_binary_tile(m * w + 2 * p, m * w + 1, m * w + 2 * p);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t m = 0; m < MB; ++m) {
                        for (uint32_t p = 0; p < np; ++p) {
                            pack_tile<true>(m * w + 2 * p, cb_h, m * ITJ + pbase + c0 / 2 + p);
                        }
                    }
                    tile_regs_release();
                    reconfig_data_format_srca(cb_c, cb_w);
                }
            }
        }
        cb_push_back(cb_h, MB * ITJ);
        tk::pop(cb_x, MB * KT);
        tk::pop(cb_c, MB);

        // down: h's part j rows times the expert's down blocks, float32 out
        cb_wait_front(cb_h, MB * ITJ);
        pack_reconfig_data_format(cb_h, cb_out);
        for (uint32_t si = 0; si < BANKS * CPB; ++si) {
            const uint32_t s = (sb * CPB + si) % (BANKS * CPB);
            const uint32_t jc = get_arg_val<uint32_t>(sl + 3 * s + 1);
            for (uint32_t c = 0; c < jc; c += SBD) {
                const uint32_t w = grp::min_u(SBD, jc - c);
                tk::mm_init_short(cb_h, cb_w, w, MB, ITJ, KBLOCK);
                tile_regs_acquire();
                for (uint32_t kk = 0; kk < part.np; kk += KWD) {
                    const uint32_t nr = grp::min_u(KWD, part.np - kk);
                    cb_wait_front(cb_w, SLOT);
                    for (uint32_t t = 0; t < nr; ++t) {
                        matmul_block(cb_h, cb_w, kk + t, t * w, 0, KBLOCK, w, MB, ITJ);
                    }
                    tk::pop(cb_w, SLOT);
                }
                tile_regs_commit();
                tile_regs_wait();
                cb_reserve_back(cb_out, MB * SBD);
                for (uint32_t t = 0; t < MB * w; ++t) {
                    pack_tile(t, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, MB * SBD);
            }
        }
        pack_reconfig_data_format(cb_out, cb_h);
        tk::pop(cb_h, MB * ITJ);
    }
}
