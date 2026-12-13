// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Compact compute of moe/moe_fast.py gate_up_fast kernel (COMPACT=1, SiLU SwiGLU):
// reads each unit pair count hp and routing weight scalar bits from cb_meta, executes
// exact-width matmul_block(sg = 2*hp), fuses SiLU + pair multiply + scalar routing weight in
// FP32 Dst over active row iterations, and packs hp output tiles to cb_out. Supports incremental
// KW-tile cb_x streaming on the first unit.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "split.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int ITER>
inline void mfast_mul_pairs_face(uint32_t hp) {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::dst_reg[0] = sfpi::dst_reg[0] * sfpi::dst_reg[1 * T];
        if (hp >= 2u) {
            sfpi::dst_reg[1 * T] = sfpi::dst_reg[2 * T] * sfpi::dst_reg[3 * T];
        }
        if (hp >= 3u) {
            sfpi::dst_reg[2 * T] = sfpi::dst_reg[4 * T] * sfpi::dst_reg[5 * T];
        }
        if (hp >= 4u) {
            sfpi::dst_reg[3 * T] = sfpi::dst_reg[6 * T] * sfpi::dst_reg[7 * T];
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace mfast_c {

template <int ITER>
ALWI void mul_pairs_rows([[maybe_unused]] uint32_t hp) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::mfast_mul_pairs_face<ITER>, 0, ckernel::VectorMode::R, hp)));
}

template <int ITER>
ALWI void mul_s_rows([[maybe_unused]] uint32_t d, [[maybe_unused]] uint32_t w_bits) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, ITER, DST_ACCUM_MODE),
        d,
        ckernel::VectorMode::R,
        w_bits));
}

}  // namespace mfast_c

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr int ITER = get_compile_time_arg_val(3);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(4);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr bool X_INCR = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t ACT = get_compile_time_arg_val(6);
    static_assert(NC % 2 == 0 && NC <= 8 && KT % KW == 0 && ITER >= 1 && ACT <= 1u, "moe_fast_gu compact compute");

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_meta = 3, cb_w2 = 4, cb_out = 16;
    const uint32_t units = get_arg_val<uint32_t>(0);

    cb_wait_front(cb_meta, 1);
    uint32_t hp_arr[16];
    uint32_t w_bits[16];
    uint32_t sg_prev = NC;
    bool found_init = false;
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t entry = read_tile_value(cb_meta, 0, u);
        hp_arr[u] = entry & 0xFFFFu;
        w_bits[u] = entry & 0xFFFF0000u;
        if (!found_init && hp_arr[u] > 0u) {
            sg_prev = 2u * hp_arr[u];
            found_init = true;
        }
    }
    cb_pop_front(cb_meta, 1);

    if constexpr (X_INCR) {
        if (units == 0u) {
            return;
        }
    }

    tk::mm_init(cb_x, cb_w, cb_out, sg_prev, 1, KT);
    if constexpr (!X_INCR) {
        cb_wait_front(cb_x, KT);
    }

    uint32_t g = 0;
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t hp = hp_arr[u];
        if (hp == 0u) {
            for (uint32_t c = 0; c < KT / KW; ++c, ++g) {
                if constexpr (X_INCR) {
                    if (u == 0u) {
                        cb_wait_front(cb_x, (c + 1u) * KW);
                    }
                }
                const uint32_t cw = (SPLIT && tk::split_writer<SPLIT_ARG>(g)) ? cb_w2 : cb_w;
                cb_wait_front(cw, KW * NC);
                cb_pop_front(cw, KW * NC);
            }
            continue;
        }
        const uint32_t sg = 2u * hp;
        if (sg != sg_prev) {
            tk::mm_init_short(cb_x, cb_w, sg, 1, KT);
            sg_prev = sg;
        }
        tile_regs_acquire();
        for (uint32_t c = 0; c < KT / KW; ++c, ++g) {
            if constexpr (X_INCR) {
                if (u == 0u) {
                    cb_wait_front(cb_x, (c + 1u) * KW);
                }
            }
            const uint32_t cw = (SPLIT && tk::split_writer<SPLIT_ARG>(g)) ? cb_w2 : cb_w;
            cb_wait_front(cw, KW * NC);
            for (uint32_t k = 0; k < KW; ++k) {
                matmul_block(cb_x, cw, c * KW + k, k * sg, 0, 0, sg, 1, KT);
            }
            cb_pop_front(cw, KW * NC);
        }
        silu_tile_init();
        for (uint32_t p = 0; p < hp; ++p) {
            if constexpr (ACT == 1u) {
                tk::gelu_rows<ITER>(2u * p);
            } else {
                tk::silu_rows<ITER>(2u * p);
            }
        }
        mfast_c::mul_pairs_rows<ITER>(hp);
        binop_with_scalar_tile_init();
        const uint32_t wb = w_bits[u];
        for (uint32_t p = 0; p < hp; ++p) {
            mfast_c::mul_s_rows<ITER>(p, wb);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, hp);
        for (uint32_t p = 0; p < hp; ++p) {
            pack_tile(p, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, hp);
    }
    cb_pop_front(cb_x, KT);
}
