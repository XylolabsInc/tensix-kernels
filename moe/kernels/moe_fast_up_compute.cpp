// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compact compute of moe/moe_relu2.py up_relu2_fast kernel: reads each unit tile count gcnt
// (<= 4) and routing weight scalar bits from cb_meta, accumulates exact-width matmul_block into
// FP32 Dst, fuses ReLU^2 and scalar routing weight multiply over the active row iterations, and
// packs gcnt tiles to cb_out. Supports incremental KW-tile cb_x streaming on the first unit.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "split.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int ITER, uint32_t LIM_BITS>
inline void mup_relu2_mul_s_face(uint32_t sg, uint32_t wb) {
    constexpr uint T = 32;
    const sfpi::vFloat w = Converter::as_float(wb);
    const sfpi::vFloat lim = sfpi::as<sfpi::vFloat>(sfpi::vInt(LIM_BITS));
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        {
            sfpi::vFloat x = sfpi::dst_reg[0];
            v_if(x < 0.0f) { x = 0.0f; }
            v_endif;
            if constexpr (LIM_BITS != 0u) { x = sfpi::min(x, lim); }
            sfpi::dst_reg[0] = (x * x) * w;
        }
        if (sg >= 2u) {
            sfpi::vFloat x = sfpi::dst_reg[1 * T];
            v_if(x < 0.0f) { x = 0.0f; }
            v_endif;
            if constexpr (LIM_BITS != 0u) { x = sfpi::min(x, lim); }
            sfpi::dst_reg[1 * T] = (x * x) * w;
        }
        if (sg >= 3u) {
            sfpi::vFloat x = sfpi::dst_reg[2 * T];
            v_if(x < 0.0f) { x = 0.0f; }
            v_endif;
            if constexpr (LIM_BITS != 0u) { x = sfpi::min(x, lim); }
            sfpi::dst_reg[2 * T] = (x * x) * w;
        }
        if (sg >= 4u) {
            sfpi::vFloat x = sfpi::dst_reg[3 * T];
            v_if(x < 0.0f) { x = 0.0f; }
            v_endif;
            if constexpr (LIM_BITS != 0u) { x = sfpi::min(x, lim); }
            sfpi::dst_reg[3 * T] = (x * x) * w;
        }
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace mup_c {

template <int ITER, uint32_t LIM_BITS>
ALWI void relu2_mul_s_rows([[maybe_unused]] uint32_t sg, [[maybe_unused]] uint32_t wb) {
    MATH((_llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::mup_relu2_mul_s_face<ITER, LIM_BITS>, 0, ckernel::VectorMode::R, sg, wb)));
}

}  // namespace mup_c

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr int ITER = get_compile_time_arg_val(3);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(4);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr bool X_INCR = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t LIM_BITS = get_compile_time_arg_val(6);
    static_assert(NC >= 1 && NC <= 4 && KT % KW == 0 && ITER >= 1, "moe_fast_up compute");

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_meta = 3, cb_w2 = 4, cb_out = 16;
    const uint32_t units = get_arg_val<uint32_t>(0);

    cb_wait_front(cb_meta, 1);
    uint32_t nc_arr[64];
    uint32_t w_bits[64];
    uint32_t sg_prev = NC;
    bool found_init = false;
    for (uint32_t u = 0; u < units; ++u) {
        const uint32_t entry = read_tile_value(cb_meta, 0, u);
        nc_arr[u] = entry & 0xFFFFu;
        w_bits[u] = entry & 0xFFFF0000u;
        if (!found_init && nc_arr[u] > 0u) {
            sg_prev = nc_arr[u];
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
        const uint32_t sg = nc_arr[u];
        if (sg == 0u) {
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
        binop_with_scalar_tile_init();
        mup_c::relu2_mul_s_rows<ITER, LIM_BITS>(sg, w_bits[u]);
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, sg);
        for (uint32_t p = 0; p < sg; ++p) {
            pack_tile(p, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, sg);
    }
    cb_pop_front(cb_x, KT);
}
