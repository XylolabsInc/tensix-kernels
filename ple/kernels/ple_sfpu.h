// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// ple_sfpu.h: SFPU helpers for the fused PLE decode kernels (ple_gate_fused and ple_conv_ring_add_fused).
// Uses VectorMode::R with ITER=2 to cover all 32 columns of stream rows 0..3 across faces 0 and 1.

#pragma once

#include "dense_ops.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#if defined(TRISC_MATH)
namespace ckernel::sfpu {

template <int ITER>
inline void ple_sum4() {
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
inline void ple_sum3() {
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
inline void ple_sum2() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::dst_reg[0] = v0 + v1;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void ple_sq_sum4() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::vFloat v2 = sfpi::dst_reg[2 * S];
        sfpi::vFloat v3 = sfpi::dst_reg[3 * S];
        sfpi::dst_reg[0] = (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void ple_sq_sum3() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::vFloat v2 = sfpi::dst_reg[2 * S];
        sfpi::dst_reg[0] = (v0 * v0 + v1 * v1) + v2 * v2;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void ple_sq_sum2() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::dst_reg[0] = v0 * v0 + v1 * v1;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void ple_sq_sum1() {
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = v0 * v0;
        sfpi::dst_reg++;
    }
}

// dst[0] = dst[0] * dst[1]
template <int ITER>
inline void ple_mul2() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::dst_reg[0] = v0 * v1;
        sfpi::dst_reg++;
    }
}

// dst[0] += dst[1] * dst[2]
template <int ITER>
inline void ple_fma1() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::vFloat v2 = sfpi::dst_reg[2 * S];
        sfpi::dst_reg[0] = v0 + v1 * v2;
        sfpi::dst_reg++;
    }
}

// dst[0] = sign(g) * sqrt(clamp(|g|, 1e-6, FLT_MAX)), with +/-0.0 -> 0.0.
// Requires sqrt_tile_init() before calling.
template <int ITER>
inline void ple_signed_sqrt() {
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat g = sfpi::dst_reg[0];
        sfpi::vFloat ax = sfpi::setsgn(g, 0);
        sfpi::vFloat out = 0.0f;
        v_if(ax != 0.0f) {
            sfpi::vFloat clamped = ax;
            v_if(clamped < 1e-6f) { clamped = 1e-6f; }
            v_endif;
            sfpi::vFloat r = _calculate_sqrt_body_<false, false, false>(clamped);
            v_if(g < 0.0f) { r = sfpi::setsgn(r, 1); }
            v_endif;
            out = r;
        }
        v_endif;
        sfpi::dst_reg[0] = out;
        sfpi::dst_reg++;
    }
}

// dst[0] = round_bf16(sigmoid(dst[0])). Requires sigmoid_tile_init<false>() before calling.
template <int ITER>
inline void ple_sigmoid_bf16() {
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat r = _sfpu_sigmoid_<true>(v0);
        r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

// dst[0] = SiLU(dst[0]) kept in FP32. Requires silu_tile_init() before calling.
template <int ITER>
inline void ple_silu_fp32() {
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = x * _sfpu_sigmoid_<true>(x);
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void ple_round_bf16() {
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        v0 = sfpi::convert<sfpi::vFloat16b>(v0, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = v0;
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace ple {

ALWI void wait_sfpu() {
    MATH((TTI_STALLWAIT(ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_MATH, ckernel::p_stall::WAIT_SFPU)));
}

template <int ITER>
ALWI void sum4_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_sum4, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void sum3_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_sum3, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void sum2_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_sum2, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void sq_sum4_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_sq_sum4, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void sq_sum3_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_sq_sum3, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void sq_sum2_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_sq_sum2, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void sq_sum1_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_sq_sum1, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void mul2_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_mul2, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void fma1_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_fma1, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void rsqrt_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (false, ITER, DST_ACCUM_MODE, false), idst, VectorMode::R));
}

template <int ITER>
ALWI void signed_sqrt_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_signed_sqrt, (ITER), idst, VectorMode::R));
}

template <int ITER>
ALWI void sigmoid_bf16_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_sigmoid_bf16, (ITER), idst, VectorMode::R));
}

template <int ITER>
ALWI void silu_fp32_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_silu_fp32, (ITER), idst, VectorMode::R));
}

template <int ITER>
ALWI void round_bf16_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, ple_round_bf16, (ITER), idst, VectorMode::R));
}

}  // namespace ple
