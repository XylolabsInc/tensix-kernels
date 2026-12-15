// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// mhc_sfpu.h: SFPU helpers for the 4-stream manifold Hyper-Connections kernels (mhc_pre, mhc_inject_pre,
// mhc_down_mid, mhc_up_combine, mhc_down_up). Uses VectorMode::R with ITER=2 to cover all 32 columns of rows 0..3
// across faces 0 and 1.

#pragma once

#include "dense_ops.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#if defined(TRISC_MATH)
namespace ckernel::sfpu {

template <int ITER>
inline void mhc_sum4() {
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
inline void mhc_sum3() {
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
inline void mhc_sum2() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::dst_reg[0] = v0 + v1;
        sfpi::dst_reg++;
    }
}

// dst[0] = dst[0] * dst[2] + dst[1] * dst[3]
template <int ITER>
inline void mhc_dot2() {
    constexpr uint32_t S = 32;
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[S];
        sfpi::vFloat v2 = sfpi::dst_reg[2 * S];
        sfpi::vFloat v3 = sfpi::dst_reg[3 * S];
        sfpi::dst_reg[0] = v0 * v2 + v1 * v3;
        sfpi::dst_reg++;
    }
}

// dst[0] += dst[1] * dst[2]
template <int ITER>
inline void mhc_fma1() {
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

// dst[0] = round_bf16(SiLU(dst[0] * 0.25))
template <int ITER>
inline void mhc_quarter_silu() {
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat x = v0 * 0.25f;
        sfpi::vFloat r = x * _sfpu_sigmoid_<true>(x);
        r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

// dst[0] = round_bf16(2.0 * sigmoid(dst[0] * 0.25))
template <int ITER>
inline void mhc_quarter_sig2() {
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat x = v0 * 0.25f;
        sfpi::vFloat r = 2.0f * _sfpu_sigmoid_<true>(x);
        r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

// dst[0] = sigmoid(dst[0]) kept in FP32 (or rounded to BF16 when ROUND_BF16 is true)
template <bool ROUND_BF16, int ITER>
inline void mhc_sigmoid_fp32() {
#pragma GCC unroll 2
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat r = _sfpu_sigmoid_<true>(v0);
        if constexpr (ROUND_BF16) {
            r = sfpi::convert<sfpi::vFloat16b>(r, sfpi::RoundMode::Nearest);
        }
        sfpi::dst_reg[0] = r;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mhc_round_bf16() {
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

namespace mhc {

ALWI void wait_sfpu() {
#ifdef TRISC_MATH
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_MATH, ckernel::p_stall::WAIT_SFPU);
#endif
}

template <int ITER>
ALWI void sum4_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_sum4, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void sum3_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_sum3, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void sum2_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_sum2, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void dot2_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_dot2, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void fma1_rows() {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_fma1, (ITER), 0, VectorMode::R));
}

template <int ITER>
ALWI void quarter_silu_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_quarter_silu, (ITER), idst, VectorMode::R));
}

template <int ITER>
ALWI void quarter_sig2_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_quarter_sig2, (ITER), idst, VectorMode::R));
}

template <bool ROUND_BF16, int ITER>
ALWI void sigmoid_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_sigmoid_fp32, (ROUND_BF16, ITER), idst, VectorMode::R));
}

template <int ITER>
ALWI void round_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, mhc_round_bf16, (ITER), idst, VectorMode::R));
}

template <int ITER>
ALWI void rsqrt_rows(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_rsqrt, (APPROX, ITER, DST_ACCUM_MODE, false), idst, VectorMode::R));
}

}  // namespace mhc
