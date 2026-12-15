// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of mhc/mega.py: single-dispatch 4-stream manifold Hyper-Connections mega-kernel
// fusing [optional residual inject +] 4-stream RMSNorm * gamma, 2-subblock Split-K W_down,
// G-way reduction + SiLU, grouped W_up + sigmoid stream combine, optional fused MoE router
// Split-K matmul + G-way reduction, and deferred Core-1 inject_col 2*sigmoid reduction.

#pragma GCC optimize("O2")

#include <type_traits>
#include "dense_ops.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {

template <int ITER, bool ROUND_B = false>
inline void mmega_inject_sq1_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat inj = sfpi::dst_reg[0];
        sfpi::vFloat b0 = sfpi::dst_reg[4 * T];
        if constexpr (ROUND_B) {
            b0 = sfpi::convert<sfpi::vFloat16b>(b0, sfpi::RoundMode::Nearest);
        }
        sfpi::vFloat h0 = inj * b0 + sfpi::dst_reg[1 * T];
        sfpi::dst_reg[1 * T] = h0;
        sfpi::dst_reg[7 * T] = h0 * h0;
        sfpi::dst_reg++;
    }
}

template <int ITER, bool ROUND_B = false>
inline void mmega_inject_sq3_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat inj = sfpi::dst_reg[0];
        sfpi::vFloat b0 = sfpi::dst_reg[4 * T];
        sfpi::vFloat b1 = sfpi::dst_reg[5 * T];
        sfpi::vFloat b2 = sfpi::dst_reg[6 * T];
        if constexpr (ROUND_B) {
            b0 = sfpi::convert<sfpi::vFloat16b>(b0, sfpi::RoundMode::Nearest);
            b1 = sfpi::convert<sfpi::vFloat16b>(b1, sfpi::RoundMode::Nearest);
            b2 = sfpi::convert<sfpi::vFloat16b>(b2, sfpi::RoundMode::Nearest);
        }
        sfpi::vFloat h0 = inj * b0 + sfpi::dst_reg[1 * T];
        sfpi::dst_reg[1 * T] = h0;
        sfpi::vFloat sq = h0 * h0;
        sfpi::vFloat h1 = inj * b1 + sfpi::dst_reg[2 * T];
        sfpi::dst_reg[2 * T] = h1;
        sq = h1 * h1 + sq;
        sfpi::vFloat h2 = inj * b2 + sfpi::dst_reg[3 * T];
        sfpi::dst_reg[3 * T] = h2;
        sfpi::dst_reg[7 * T] = h2 * h2 + sq;
        sfpi::dst_reg++;
    }
}

template <int ITER, bool ROUND_B = false>
inline void mmega_inject_sq2_init_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat inj = sfpi::dst_reg[0];
        sfpi::vFloat b0 = sfpi::dst_reg[5 * T];
        sfpi::vFloat b1 = sfpi::dst_reg[6 * T];
        if constexpr (ROUND_B) {
            b0 = sfpi::convert<sfpi::vFloat16b>(b0, sfpi::RoundMode::Nearest);
            b1 = sfpi::convert<sfpi::vFloat16b>(b1, sfpi::RoundMode::Nearest);
        }
        sfpi::vFloat h0 = inj * b0 + sfpi::dst_reg[1 * T];
        sfpi::dst_reg[1 * T] = h0;
        sfpi::vFloat sq = h0 * h0;
        sfpi::vFloat h1 = inj * b1 + sfpi::dst_reg[2 * T];
        sfpi::dst_reg[2 * T] = h1;
        sfpi::dst_reg[7 * T] = h1 * h1 + sq;
        sfpi::dst_reg++;
    }
}

template <int ITER, bool ROUND_B = false>
inline void mmega_inject_sq2_acc_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat inj = sfpi::dst_reg[0];
        sfpi::vFloat b2 = sfpi::dst_reg[5 * T];
        sfpi::vFloat b3 = sfpi::dst_reg[6 * T];
        if constexpr (ROUND_B) {
            b2 = sfpi::convert<sfpi::vFloat16b>(b2, sfpi::RoundMode::Nearest);
            b3 = sfpi::convert<sfpi::vFloat16b>(b3, sfpi::RoundMode::Nearest);
        }
        sfpi::vFloat h2 = inj * b2 + sfpi::dst_reg[3 * T];
        sfpi::dst_reg[3 * T] = h2;
        sfpi::vFloat sq = h2 * h2 + sfpi::dst_reg[7 * T];
        sfpi::vFloat h3 = inj * b3 + sfpi::dst_reg[4 * T];
        sfpi::dst_reg[4 * T] = h3;
        sfpi::dst_reg[7 * T] = h3 * h3 + sq;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_sqsum1_to7_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::dst_reg[7 * T] = x0 * x0;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_sqsum2_to7_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat acc = x0 * x0;
        sfpi::vFloat x1 = sfpi::dst_reg[1 * T];
        sfpi::dst_reg[7 * T] = x1 * x1 + acc;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_sqsum3_to7_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat acc = x0 * x0;
        sfpi::vFloat x1 = sfpi::dst_reg[1 * T];
        acc = x1 * x1 + acc;
        sfpi::vFloat x2 = sfpi::dst_reg[2 * T];
        sfpi::dst_reg[7 * T] = x2 * x2 + acc;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_sqsum4_to7_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat acc = x0 * x0;
        sfpi::vFloat x1 = sfpi::dst_reg[1 * T];
        acc = x1 * x1 + acc;
        sfpi::vFloat x2 = sfpi::dst_reg[2 * T];
        acc = x2 * x2 + acc;
        sfpi::vFloat x3 = sfpi::dst_reg[3 * T];
        sfpi::dst_reg[7 * T] = x3 * x3 + acc;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul1_4_1_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[4 * T];
        sfpi::vFloat b0 = sfpi::dst_reg[1 * T];
        sfpi::dst_reg[4 * T] = a0 * b0;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul2_45_12_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[4 * T];
        sfpi::vFloat b0 = sfpi::dst_reg[1 * T];
        sfpi::dst_reg[4 * T] = a0 * b0;
        sfpi::vFloat a1 = sfpi::dst_reg[5 * T];
        sfpi::vFloat b1 = sfpi::dst_reg[2 * T];
        sfpi::dst_reg[5 * T] = a1 * b1;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul2_67_12_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[6 * T];
        sfpi::vFloat b0 = sfpi::dst_reg[1 * T];
        sfpi::dst_reg[6 * T] = a0 * b0;
        sfpi::vFloat a1 = sfpi::dst_reg[7 * T];
        sfpi::vFloat b1 = sfpi::dst_reg[2 * T];
        sfpi::dst_reg[7 * T] = a1 * b1;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul1_6_1_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[6 * T];
        sfpi::vFloat b0 = sfpi::dst_reg[1 * T];
        sfpi::dst_reg[6 * T] = a0 * b0;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul4_by0_47_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat inv = sfpi::dst_reg[0];
        sfpi::dst_reg[4 * T] = sfpi::dst_reg[4 * T] * inv;
        sfpi::dst_reg[5 * T] = sfpi::dst_reg[5 * T] * inv;
        sfpi::dst_reg[6 * T] = sfpi::dst_reg[6 * T] * inv;
        sfpi::dst_reg[7 * T] = sfpi::dst_reg[7 * T] * inv;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul3_123_456_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[1 * T];
        sfpi::vFloat b0 = sfpi::dst_reg[4 * T];
        sfpi::dst_reg[1 * T] = a0 * b0;
        sfpi::vFloat a1 = sfpi::dst_reg[2 * T];
        sfpi::vFloat b1 = sfpi::dst_reg[5 * T];
        sfpi::dst_reg[2 * T] = a1 * b1;
        sfpi::vFloat a2 = sfpi::dst_reg[3 * T];
        sfpi::vFloat b2 = sfpi::dst_reg[6 * T];
        sfpi::dst_reg[3 * T] = a2 * b2;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul1_4_6_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[4 * T];
        sfpi::vFloat b0 = sfpi::dst_reg[6 * T];
        sfpi::dst_reg[4 * T] = a0 * b0;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul2_45_67_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[4 * T];
        sfpi::vFloat b0 = sfpi::dst_reg[6 * T];
        sfpi::dst_reg[4 * T] = a0 * b0;
        sfpi::vFloat a1 = sfpi::dst_reg[5 * T];
        sfpi::vFloat b1 = sfpi::dst_reg[7 * T];
        sfpi::dst_reg[5 * T] = a1 * b1;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul1_6_7_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat a0 = sfpi::dst_reg[6 * T];
        sfpi::vFloat b0 = sfpi::dst_reg[7 * T];
        sfpi::dst_reg[6 * T] = a0 * b0;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_mul6_by0_16_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat inv = sfpi::dst_reg[0];
        sfpi::dst_reg[1 * T] = sfpi::dst_reg[1 * T] * inv;
        sfpi::dst_reg[2 * T] = sfpi::dst_reg[2 * T] * inv;
        sfpi::dst_reg[3 * T] = sfpi::dst_reg[3 * T] * inv;
        sfpi::dst_reg[4 * T] = sfpi::dst_reg[4 * T] * inv;
        sfpi::dst_reg[5 * T] = sfpi::dst_reg[5 * T] * inv;
        sfpi::dst_reg[6 * T] = sfpi::dst_reg[6 * T] * inv;
        sfpi::dst_reg++;
    }
}

template <int ITER, uint32_t K, bool QTR>
inline void mmega_sumk_face() {
    constexpr uint T = 32;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat v0 = sfpi::dst_reg[0];
        sfpi::vFloat v1 = sfpi::dst_reg[1 * T];
        sfpi::vFloat acc = v0 + v1;
        if constexpr (K >= 4u) {
            sfpi::vFloat v2 = sfpi::dst_reg[2 * T];
            sfpi::vFloat v3 = sfpi::dst_reg[3 * T];
            acc = acc + (v2 + v3);
        } else if constexpr (K == 3u) {
            sfpi::vFloat v2 = sfpi::dst_reg[2 * T];
            acc = acc + v2;
        }
        if constexpr (K == 8u) {
            sfpi::vFloat v4 = sfpi::dst_reg[4 * T];
            sfpi::vFloat v5 = sfpi::dst_reg[5 * T];
            sfpi::vFloat v6 = sfpi::dst_reg[6 * T];
            sfpi::vFloat v7 = sfpi::dst_reg[7 * T];
            sfpi::vFloat hi = (v4 + v5) + (v6 + v7);
            acc = acc + hi;
        } else if constexpr (K == 7u) {
            sfpi::vFloat v4 = sfpi::dst_reg[4 * T];
            sfpi::vFloat v5 = sfpi::dst_reg[5 * T];
            sfpi::vFloat v6 = sfpi::dst_reg[6 * T];
            acc = acc + ((v4 + v5) + v6);
        } else if constexpr (K == 6u) {
            sfpi::vFloat v4 = sfpi::dst_reg[4 * T];
            sfpi::vFloat v5 = sfpi::dst_reg[5 * T];
            acc = acc + (v4 + v5);
        } else if constexpr (K == 5u) {
            sfpi::vFloat v4 = sfpi::dst_reg[4 * T];
            acc = acc + v4;
        }
        if constexpr (QTR) {
            acc = acc * 0.25f;
        }
        sfpi::dst_reg[0] = acc;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_dot4_qtr_47_face() {
    constexpr uint T = 32;
    const sfpi::vFloat qtr = 0.25f;
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat s0 = sfpi::dst_reg[0];
        sfpi::vFloat n0 = sfpi::dst_reg[4 * T];
        sfpi::vFloat acc = s0 * n0;
        sfpi::vFloat s1 = sfpi::dst_reg[T];
        sfpi::vFloat n1 = sfpi::dst_reg[5 * T];
        acc = s1 * n1 + acc;
        sfpi::vFloat s2 = sfpi::dst_reg[2 * T];
        sfpi::vFloat n2 = sfpi::dst_reg[6 * T];
        acc = s2 * n2 + acc;
        sfpi::vFloat s3 = sfpi::dst_reg[3 * T];
        sfpi::vFloat n3 = sfpi::dst_reg[7 * T];
        sfpi::dst_reg[0] = (s3 * n3 + acc) * qtr;
        sfpi::dst_reg++;
    }
}

template <int ITER>
inline void mmega_sigmoid_fp32_face() {
#pragma GCC unroll 4
    for (int d = 0; d < ITER; ++d) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = _sfpu_sigmoid_<true>(x);
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif

namespace mmega {

template <uint32_t VM>
constexpr ckernel::VectorMode vmode() {
    return VM == 0 ? ckernel::VectorMode::None : VM == 1 ? ckernel::VectorMode::R : ckernel::VectorMode::RC;
}

#define MMEGA_UPARAMS(FN, IDST, VM, ...) _llk_math_eltwise_unary_sfpu_params_(FN, IDST, vmode<VM>(), ##__VA_ARGS__)

ALWI void wait_sfpu() {
#ifdef TRISC_MATH
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_MATH, ckernel::p_stall::WAIT_SFPU);
#endif
}

template <uint32_t R_FID>
ALWI void mm_block_short_fid(
    [[maybe_unused]] uint32_t in0,
    [[maybe_unused]] uint32_t in1,
    [[maybe_unused]] uint32_t ct,
    [[maybe_unused]] uint32_t rt,
    [[maybe_unused]] uint32_t kt,
    [[maybe_unused]] uint32_t tr = 0) {
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, tr, ct, rt, kt)));
    MATH((llk_math_matmul_init<static_cast<std::remove_cv_t<decltype(MATH_FIDELITY)>>(R_FID), MM_THROTTLE>(
        in0, in1, tr, ct, rt)));
}

template <uint32_t R_FID>
ALWI void mm_block_fid(
    [[maybe_unused]] uint32_t in0,
    [[maybe_unused]] uint32_t in1,
    [[maybe_unused]] uint32_t i0,
    [[maybe_unused]] uint32_t i1,
    [[maybe_unused]] uint32_t idst,
    [[maybe_unused]] uint32_t ct,
    [[maybe_unused]] uint32_t rt,
    [[maybe_unused]] uint32_t kt) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, rt, kt)));
    MATH((llk_math_matmul<static_cast<std::remove_cv_t<decltype(MATH_FIDELITY)>>(R_FID), MM_THROTTLE>(idst, ct, rt)));
}

template <uint32_t VM, int ITER = 2>
ALWI void add_s([[maybe_unused]] uint32_t d, [[maybe_unused]] uint32_t p) {
    [[maybe_unused]] constexpr auto vm = vmode<VM>();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, ADD_UNARY, ITER, DST_ACCUM_MODE),
        d,
        vm,
        p));
}

template <uint32_t VM, int ITER = 2>
ALWI void mul_s([[maybe_unused]] uint32_t d, [[maybe_unused]] uint32_t p) {
    [[maybe_unused]] constexpr auto vm = vmode<VM>();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, MUL_UNARY, ITER, DST_ACCUM_MODE),
        d,
        vm,
        p));
}

template <uint32_t VM, int ITER = 2>
ALWI void rsqrt_vm([[maybe_unused]] uint32_t d) {
    rsqrt_tile_init();
    [[maybe_unused]] constexpr auto vm = vmode<VM>();
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_rsqrt,
        (APPROX, ITER, DST_ACCUM_MODE, false),
        d,
        vm));
}

template <uint32_t VM, int ITER = 2>
ALWI void silu_vm([[maybe_unused]] uint32_t d) {
    silu_tile_init();
    MATH((MMEGA_UPARAMS((ckernel::sfpu::calculate_silu<DST_ACCUM_MODE, ITER>), d, VM)));
}

template <uint32_t VM, int ITER = 2>
ALWI void sigmoid_noinit([[maybe_unused]] uint32_t d) {
    MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_sigmoid_fp32_face<ITER>), d, VM)));
}

template <uint32_t VM, int ITER = 2>
ALWI void sigmoid_vm(uint32_t d) {
    silu_tile_init();
    sigmoid_noinit<VM, ITER>(d);
}

template <uint32_t VM, int ITER = 2, bool ROUND_B = false> ALWI void inject_sq1() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_inject_sq1_face<ITER, ROUND_B>), 0, VM))); }
template <uint32_t VM, int ITER = 2, bool ROUND_B = false> ALWI void inject_sq3() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_inject_sq3_face<ITER, ROUND_B>), 0, VM))); }
template <uint32_t VM, int ITER = 2, bool ROUND_B = false> ALWI void inject_sq2_init() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_inject_sq2_init_face<ITER, ROUND_B>), 0, VM))); }
template <uint32_t VM, int ITER = 2, bool ROUND_B = false> ALWI void inject_sq2_acc() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_inject_sq2_acc_face<ITER, ROUND_B>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void sqsum1_to7() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_sqsum1_to7_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void sqsum2_to7() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_sqsum2_to7_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void sqsum3_to7() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_sqsum3_to7_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void sqsum4_to7() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_sqsum4_to7_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul1_4_1() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul1_4_1_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul2_45_12() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul2_45_12_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul2_67_12() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul2_67_12_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul1_6_1() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul1_6_1_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul4_by0_47() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul4_by0_47_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul3_123_456() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul3_123_456_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul1_4_6() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul1_4_6_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul2_45_67() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul2_45_67_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul1_6_7() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul1_6_7_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void mul6_by0_16() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_mul6_by0_16_face<ITER>), 0, VM))); }
template <uint32_t VM, int ITER = 2> ALWI void dot4_qtr_dst_47() { MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_dot4_qtr_47_face<ITER>), 0, VM))); }

template <uint32_t VM, int ITER, uint32_t K, bool QTR>
ALWI void sumk_dst() {
    MATH((MMEGA_UPARAMS((ckernel::sfpu::mmega_sumk_face<ITER, K, QTR>), 0, VM)));
}

template <uint32_t G, uint32_t VM, int ITER, bool QTR>
ALWI void reduce_g_sumin(uint32_t cb) {
    static_assert(G >= 2u && G <= 32u, "mhc_mega: G must be in 2..32");
    constexpr uint32_t N0 = (G <= 8u) ? G : 8u;
    for (uint32_t i = 0; i < N0; ++i) {
        copy_tile(cb, i, i);
    }
    sumk_dst<VM, ITER, N0, (G <= 8u) && QTR>();
    if constexpr (G > 8u) {
        wait_sfpu();
        constexpr uint32_t R1 = G - 8u;
        constexpr uint32_t N1 = (R1 <= 7u) ? R1 : 7u;
        for (uint32_t i = 0; i < N1; ++i) {
            copy_tile(cb, 8u + i, 1u + i);
        }
        sumk_dst<VM, ITER, 1u + N1, (R1 <= 7u) && QTR>();
        if constexpr (R1 > 7u) {
            wait_sfpu();
            constexpr uint32_t R2 = R1 - 7u;
            constexpr uint32_t N2 = (R2 <= 7u) ? R2 : 7u;
            for (uint32_t i = 0; i < N2; ++i) {
                copy_tile(cb, 15u + i, 1u + i);
            }
            sumk_dst<VM, ITER, 1u + N2, (R2 <= 7u) && QTR>();
            if constexpr (R2 > 7u) {
                wait_sfpu();
                constexpr uint32_t R3 = R2 - 7u;
                constexpr uint32_t N3 = (R3 <= 7u) ? R3 : 7u;
                for (uint32_t i = 0; i < N3; ++i) {
                    copy_tile(cb, 22u + i, 1u + i);
                }
                sumk_dst<VM, ITER, 1u + N3, (R3 <= 7u) && QTR>();
                if constexpr (R3 > 7u) {
                    wait_sfpu();
                    constexpr uint32_t R4 = R3 - 7u;
                    for (uint32_t i = 0; i < R4; ++i) {
                        copy_tile(cb, 29u + i, 1u + i);
                    }
                    sumk_dst<VM, ITER, 1u + R4, QTR>();
                }
            }
        }
    }
}

}  // namespace mmega

void kernel_main() {
    constexpr uint32_t HAS_INJECT = get_compile_time_arg_val(0);
    constexpr uint32_t USE_COMBINE = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t SBW0 = get_compile_time_arg_val(3);
    constexpr uint32_t SBW1 = get_compile_time_arg_val(4);
    constexpr uint32_t DOWN_SLOT0 = get_compile_time_arg_val(5);
    constexpr uint32_t DOWN_SLOT1 = get_compile_time_arg_val(6);
    constexpr uint32_t LR_T = get_compile_time_arg_val(7);
    constexpr uint32_t G = get_compile_time_arg_val(8);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(9);
    constexpr uint32_t INV_HC_BITS = get_compile_time_arg_val(10);
    constexpr uint32_t TWO_BITS = get_compile_time_arg_val(11);
    constexpr uint32_t HAS_ROUTER = get_compile_time_arg_val(12);
    constexpr uint32_t R_NT = get_compile_time_arg_val(13);
    constexpr uint32_t R_SBW0 = get_compile_time_arg_val(14);
    constexpr uint32_t R_SBW1 = get_compile_time_arg_val(15);
    constexpr uint32_t R_SLOT0 = get_compile_time_arg_val(16);
    constexpr uint32_t R_SLOT1 = get_compile_time_arg_val(17);
    constexpr uint32_t UP_ASYM = get_compile_time_arg_val(18);
    constexpr uint32_t PACK128 = get_compile_time_arg_val(19);
    constexpr uint32_t R_FID = get_compile_time_arg_val(20);
    constexpr uint32_t NSQ = get_compile_time_arg_val(21);
    constexpr uint32_t BRANCH_RANKS = get_compile_time_arg_val(22);
    constexpr uint32_t B_MULT = (BRANCH_RANKS >= 2u) ? BRANCH_RANKS : 1u;
    constexpr bool ROUND_B = (BRANCH_RANKS >= 2u);
    constexpr uint32_t UP_JTILES = 4u * LR_T;
    static_assert(NT == LR_T + USE_COMBINE && SBW0 + SBW1 == NT && G >= LR_T && G <= 32u, "mhc_mega args");
    static_assert(NSQ == 1u || NSQ == 2u, "mhc_mega NSQ");
    static_assert(BRANCH_RANKS == 0u || BRANCH_RANKS == 1u || BRANCH_RANKS == 2u || BRANCH_RANKS == 4u, "mhc_mega branch_ranks");
    static_assert(!HAS_ROUTER || (R_SBW0 + R_SBW1 == R_NT && R_NT <= G), "mhc_mega router args");
    constexpr uint32_t RED_VM = PACK128 ? 2u : 1u;
    constexpr int RED_ITER = 2;

    constexpr uint32_t c_h = 0, c_b = 1, c_inj_in = 2, c_g = 3, c_const = 4;
    constexpr uint32_t c_hnew = 5, c_hdram = 6, c_sq = 7, c_part_rms = 8;
    constexpr uint32_t c_gt = 10, c_norm = 11, c_x = 12, c_dw0 = 13, c_dw1 = 14;
    constexpr uint32_t c_part_dn = 15, c_sumin = 16, c_act_out = 17, c_inj_out = 18;
    constexpr uint32_t c_act_all = 19, c_uw0 = 20, c_uw1 = 21, c_sumin_inj = 22, c_out = 23;
    constexpr uint32_t c_rx = 26, c_rw0 = 27, c_rw1 = 28, c_rpart = 29, c_rred = 30;

    const uint32_t idx = get_arg_val<uint32_t>(0);
    const uint32_t nj = get_arg_val<uint32_t>(1);
    const uint32_t n_r = get_arg_val<uint32_t>(2);
    const uint32_t nk = 4u * nj;

    compute_kernel_hw_startup(c_h, c_h, c_sq);

    // Phase 0a: [inject+] square-sum -> c_sq (NSQ=1 for max_nj<=4, NSQ=2 for max_nj in 5..6)
    if constexpr (HAS_INJECT) {
        cb_wait_front(c_h, nj);
        cb_wait_front(c_b, nj * B_MULT);
        cb_wait_front(c_inj_in, 1);
        cb_reserve_back(c_sq, NSQ);
        cb_reserve_back(c_hdram, nj);
        cb_reserve_back(c_hnew, nj);
        reconfig_data_format_srca(c_h);
        copy_init(c_h);
        auto load_b_batch = [&](uint32_t t0, uint32_t count, uint32_t dst0) {
            if constexpr (BRANCH_RANKS >= 2u) {
                add_init(c_b, c_b, false);
                for (uint32_t k = 0; k < count; ++k) {
                    add_tiles(c_b, c_b, t0 + k, nj + t0 + k, dst0 + k);
                }
                if constexpr (BRANCH_RANKS == 4u) {
                    add_init(c_b, c_b, true);
                    for (uint32_t k = 0; k < count; ++k) {
                        add_tiles(c_b, c_b, 2u * nj + t0 + k, 3u * nj + t0 + k, dst0 + k);
                    }
                }
            } else {
                for (uint32_t k = 0; k < count; ++k) {
                    copy_tile(c_b, t0 + k, dst0 + k);
                }
            }
        };
        if constexpr (NSQ == 1u) {
            tile_regs_acquire();
            copy_tile(c_inj_in, 0, 0);
            for (uint32_t k = 0; k < nj; ++k) {
                copy_tile(c_h, k, 1u + k);
            }
            if (nj == 1u) {
                load_b_batch(0u, 1u, 4u);
                mmega::inject_sq1<1, 2, ROUND_B>();
            } else if (nj == 2u) {
                load_b_batch(0u, 2u, 5u);
                mmega::inject_sq2_init<1, 2, ROUND_B>();
            } else if (nj == 3u) {
                load_b_batch(0u, 3u, 4u);
                mmega::inject_sq3<1, 2, ROUND_B>();
            } else {
                load_b_batch(0u, 2u, 5u);
                mmega::inject_sq2_init<1, 2, ROUND_B>();
                mmega::wait_sfpu();
                load_b_batch(2u, 2u, 5u);
                mmega::inject_sq2_acc<1, 2, ROUND_B>();
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(c_sq);
            pack_tile(7, c_sq);
            pack_reconfig_data_format(c_hdram);
            for (uint32_t k = 0; k < nj; ++k) {
                pack_tile(1 + k, c_hdram);
            }
            for (uint32_t k = 0; k < nj; ++k) {
                pack_tile(1 + k, c_hnew);
            }
            tile_regs_release();
        } else {
            tile_regs_acquire();
            copy_tile(c_inj_in, 0, 0);
            for (uint32_t k = 0; k < 3; ++k) {
                copy_tile(c_h, k, 1 + k);
            }
            load_b_batch(0u, 3u, 4u);
            mmega::inject_sq3<1, 2, ROUND_B>();
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(c_sq);
            pack_tile(7, c_sq);
            pack_reconfig_data_format(c_hdram);
            for (uint32_t k = 0; k < 3; ++k) {
                pack_tile(1 + k, c_hdram);
            }
            for (uint32_t k = 0; k < 3; ++k) {
                pack_tile(1 + k, c_hnew);
            }
            tile_regs_release();

            const uint32_t rem = nj - 3u;
            if constexpr (BRANCH_RANKS >= 2u) {
                copy_init(c_h);
            }
            tile_regs_acquire();
            copy_tile(c_inj_in, 0, 0);
            for (uint32_t k = 0; k < rem; ++k) {
                copy_tile(c_h, 3u + k, 1 + k);
            }
            if (rem == 3u) {
                load_b_batch(3u, 3u, 4u);
                mmega::inject_sq3<1, 2, ROUND_B>();
            } else if (rem == 2u) {
                load_b_batch(3u, 2u, 5u);
                mmega::inject_sq2_init<1, 2, ROUND_B>();
            } else {
                load_b_batch(3u, 1u, 4u);
                mmega::inject_sq1<1, 2, ROUND_B>();
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(c_sq);
            pack_tile(7, c_sq);
            pack_reconfig_data_format(c_hdram);
            for (uint32_t k = 0; k < rem; ++k) {
                pack_tile(1 + k, c_hdram);
            }
            for (uint32_t k = 0; k < rem; ++k) {
                pack_tile(1 + k, c_hnew);
            }
            tile_regs_release();
        }
        cb_push_back(c_sq, NSQ);
        cb_push_back(c_hdram, nj);
        cb_push_back(c_hnew, nj);
    } else {
        (void)c_b;
        (void)c_inj_in;
        (void)c_hnew;
        (void)c_hdram;
        cb_wait_front(c_h, nj);
        cb_reserve_back(c_sq, NSQ);
        reconfig_data_format_srca(c_h);
        copy_init(c_h);
        if constexpr (NSQ == 1u) {
            tile_regs_acquire();
            for (uint32_t t = 0; t < nj; ++t) {
                copy_tile(c_h, t, t);
            }
            if (nj == 4u) {
                mmega::sqsum4_to7<1, 2>();
            } else if (nj == 3u) {
                mmega::sqsum3_to7<1, 2>();
            } else if (nj == 2u) {
                mmega::sqsum2_to7<1, 2>();
            } else {
                mmega::sqsum1_to7<1, 2>();
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(c_sq);
            pack_tile(7, c_sq);
            tile_regs_release();
        } else {
            tile_regs_acquire();
            for (uint32_t t = 0; t < 3; ++t) {
                copy_tile(c_h, t, t);
            }
            mmega::sqsum3_to7<1, 2>();
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(c_sq);
            pack_tile(7, c_sq);
            tile_regs_release();

            const uint32_t rem = nj - 3u;
            tile_regs_acquire();
            for (uint32_t t = 0; t < rem; ++t) {
                copy_tile(c_h, 3u + t, t);
            }
            if (rem == 3u) {
                mmega::sqsum3_to7<1, 2>();
            } else if (rem == 2u) {
                mmega::sqsum2_to7<1, 2>();
            } else {
                mmega::sqsum1_to7<1, 2>();
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(7, c_sq);
            tile_regs_release();
        }
        cb_push_back(c_sq, NSQ);
    }

    // Phase 0b: Partial sum of squares -> c_part_rms
    cb_wait_front(c_sq, NSQ);
    cb_wait_front(c_const, 2);
    cb_reserve_back(c_part_rms, 1);
    pack_reconfig_data_format(c_part_rms);
    reconfig_data_format(c_const, c_sq);
    matmul_init(c_sq, c_const, 0);
    tile_regs_acquire();
    for (uint32_t q = 0; q < NSQ; ++q) {
        matmul_tiles(c_sq, c_const, q, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_part_rms);
    tile_regs_release();
    cb_push_back(c_part_rms, 1);

    // Phase 0c: Single DST_SYNC_FULL lock for x * gamma * rsqrt(mean_sq + eps)
    constexpr uint32_t c_xsrc = HAS_INJECT ? c_hnew : c_h;
    if constexpr (HAS_INJECT) {
        cb_wait_front(c_hnew, nj);
    }
    cb_wait_front(c_g, nj);
    cb_reserve_back(c_norm, nj);
    reconfig_data_format_srca(c_xsrc);
    copy_init(c_xsrc);
    tile_regs_acquire();
    if constexpr (NSQ == 1u) {
        copy_tile(c_xsrc, 0, 4);
        copy_tile(c_g, 0, 1);
        if (nj >= 2u) {
            copy_tile(c_xsrc, 1, 5);
            copy_tile(c_g, 1, 2);
            mmega::mul2_45_12<1, 2>();
        } else {
            mmega::mul1_4_1<1, 2>();
        }
        if (nj >= 3u) {
            mmega::wait_sfpu();
            copy_tile(c_xsrc, 2, 6);
            copy_tile(c_g, 2, 1);
            if (nj == 4u) {
                copy_tile(c_xsrc, 3, 7);
                copy_tile(c_g, 3, 2);
                mmega::mul2_67_12<1, 2>();
            } else {
                mmega::mul1_6_1<1, 2>();
            }
        }
        cb_wait_front(c_gt, 1);
        reconfig_data_format(c_const, c_gt);
        matmul_init(c_gt, c_const, 0);
        matmul_tiles(c_gt, c_const, 0, 1, 0);
        binop_with_scalar_tile_init();
        mmega::add_s<1, 2>(0, EPS_BITS);
        mmega::rsqrt_vm<1, 2>(0);
        mmega::mul4_by0_47<1, 2>();
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(c_norm);
        for (uint32_t t = 0; t < nj; ++t) {
            pack_tile(4 + t, c_norm);
        }
        tile_regs_release();
    } else {
        copy_tile(c_xsrc, 0, 1);
        copy_tile(c_xsrc, 1, 2);
        copy_tile(c_xsrc, 2, 3);
        copy_tile(c_g, 0, 4);
        copy_tile(c_g, 1, 5);
        copy_tile(c_g, 2, 6);
        mmega::mul3_123_456<1, 2>();
        mmega::wait_sfpu();
        copy_tile(c_xsrc, 3, 4);
        copy_tile(c_g, 3, 6);
        if (nj >= 5u) {
            copy_tile(c_xsrc, 4, 5);
            copy_tile(c_g, 4, 7);
            mmega::mul2_45_67<1, 2>();
        } else {
            mmega::mul1_4_6<1, 2>();
        }
        if (nj == 6u) {
            mmega::wait_sfpu();
            copy_tile(c_xsrc, 5, 6);
            copy_tile(c_g, 5, 7);
            mmega::mul1_6_7<1, 2>();
        }
        cb_wait_front(c_gt, 1);
        reconfig_data_format(c_const, c_gt);
        matmul_init(c_gt, c_const, 0);
        matmul_tiles(c_gt, c_const, 0, 1, 0);
        binop_with_scalar_tile_init();
        mmega::add_s<1, 2>(0, EPS_BITS);
        mmega::rsqrt_vm<1, 2>(0);
        mmega::mul6_by0_16<1, 2>();
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(c_norm);
        for (uint32_t t = 0; t < nj; ++t) {
            pack_tile(1 + t, c_norm);
        }
        tile_regs_release();
    }
    cb_push_back(c_norm, nj);

    // Phase 1a: 2-subblock W_down Split-K
    cb_wait_front(c_x, nk);
    pack_reconfig_data_format(c_part_dn);
    reconfig_data_format(c_dw0, c_x);
    matmul_block_init(c_x, c_dw0, 0, SBW0, 1, 1);
    cb_wait_front(c_dw0, DOWN_SLOT0);
    cb_reserve_back(c_part_dn, SBW0);
    tile_regs_acquire();
    for (uint32_t k = 0; k < nk; ++k) {
        matmul_block(c_x, c_dw0, k, k * SBW0, 0, 0, SBW0, 1, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < SBW0; ++j) {
        pack_tile(j, c_part_dn);
    }
    tile_regs_release();
    cb_push_back(c_part_dn, SBW0);

    matmul_block_init(c_x, c_dw1, 0, SBW1, 1, 1);
    cb_wait_front(c_dw1, DOWN_SLOT1);
    cb_reserve_back(c_part_dn, SBW1);
    tile_regs_acquire();
    for (uint32_t k = 0; k < nk; ++k) {
        matmul_block(c_x, c_dw1, k, k * SBW1, 0, 0, SBW1, 1, 1);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t j = 0; j < SBW1; ++j) {
        pack_tile(j, c_part_dn);
    }
    tile_regs_release();
    cb_push_back(c_part_dn, SBW1);

    // Phase 1b (idx < LR_T): G-way FP32 sum * 0.25 + SiLU -> c_act_out
    if (idx < LR_T) {
        cb_wait_front(c_sumin, G);
        cb_reserve_back(c_act_out, 1);
        reconfig_data_format_srca(c_sumin);
        pack_reconfig_data_format(c_act_out);
        copy_init(c_sumin);
        tile_regs_acquire();
        mmega::reduce_g_sumin<G, RED_VM, RED_ITER, true>(c_sumin);
        mmega::silu_vm<RED_VM, RED_ITER>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_act_out);
        tile_regs_release();
        cb_push_back(c_act_out, 1);
        if constexpr (HAS_ROUTER) {
            cb_pop_front(c_sumin, G);
        }
    }
    (void)INV_HC_BITS;

    // Phase 2: Fused grouped W_up + sigmoid + 0.25 * dot4(sigmoid(up), normed)
    cb_wait_front(c_act_all, LR_T);
    if constexpr (HAS_ROUTER) {
        cb_reserve_back(c_rx, nj);
    }
    pack_reconfig_data_format(c_out);
    reconfig_data_format(c_x, c_act_all);
    silu_tile_init();
    for (uint32_t t = 0; t < nj; ++t) {
        uint32_t cw, slot;
        if constexpr (UP_ASYM) {
            const bool is_r = (t < n_r);
            cw = is_r ? c_uw0 : c_uw1;
            slot = is_r ? t : (t - n_r);
        } else {
            cw = (t & 1u) ? c_uw1 : c_uw0;
            slot = t >> 1;
        }
        const uint32_t base = 4u * t;
        const uint32_t wbase = slot * UP_JTILES;
        cb_reserve_back(c_out, 1);
        if (t > 0) {
            reconfig_data_format_srca(c_x);
        }
        copy_init(c_x);
        tile_regs_acquire();
        copy_tile(c_x, base + 0, 4);
        copy_tile(c_x, base + 1, 5);
        copy_tile(c_x, base + 2, 6);
        copy_tile(c_x, base + 3, 7);
        cb_wait_front(cw, (slot + 1u) * UP_JTILES);
        reconfig_data_format_srca(cw);
        matmul_block_init(c_act_all, cw, 0, 4, 1, 1);
        for (uint32_t k = 0; k < LR_T; ++k) {
            matmul_block(c_act_all, cw, k, wbase + k * 4, 0, 0, 4, 1, 1);
        }
        for (uint32_t s = 0; s < 4; ++s) {
            mmega::sigmoid_noinit<1, 2>(s);
        }
        mmega::dot4_qtr_dst_47<1, 2>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, c_out);
        if constexpr (HAS_ROUTER) {
            pack_tile(0, c_rx);
        }
        tile_regs_release();
        cb_push_back(c_out, 1);
    }
    if constexpr (HAS_ROUTER) {
        cb_push_back(c_rx, nj);
    }

    // Phase 3 (optional HAS_ROUTER=1): HiFi4/HiFi2 W_router Split-K + G-way reduction
    if constexpr (HAS_ROUTER) {
        cb_wait_front(c_rx, nj);
        pack_reconfig_data_format(c_rpart);
        reconfig_data_format(c_rw0, c_rx);
        mmega::mm_block_short_fid<R_FID>(c_rx, c_rw0, R_SBW0, 1, 1);
        cb_wait_front(c_rw0, R_SLOT0);
        cb_reserve_back(c_rpart, R_SBW0);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nj; ++k) {
            mmega::mm_block_fid<R_FID>(c_rx, c_rw0, k, k * R_SBW0, 0, R_SBW0, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < R_SBW0; ++j) {
            pack_tile(j, c_rpart);
        }
        tile_regs_release();
        cb_push_back(c_rpart, R_SBW0);

        mmega::mm_block_short_fid<R_FID>(c_rx, c_rw1, R_SBW1, 1, 1);
        cb_wait_front(c_rw1, R_SLOT1);
        cb_reserve_back(c_rpart, R_SBW1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < nj; ++k) {
            mmega::mm_block_fid<R_FID>(c_rx, c_rw1, k, k * R_SBW1, 0, R_SBW1, 1, 1);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < R_SBW1; ++j) {
            pack_tile(j, c_rpart);
        }
        tile_regs_release();
        cb_push_back(c_rpart, R_SBW1);

        if (idx < R_NT) {
            cb_wait_front(c_sumin, G);
            cb_reserve_back(c_rred, 1);
            reconfig_data_format_srca(c_sumin);
            pack_reconfig_data_format(c_rred);
            copy_init(c_sumin);
            tile_regs_acquire();
            mmega::reduce_g_sumin<G, RED_VM, RED_ITER, false>(c_sumin);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, c_rred);
            tile_regs_release();
            cb_push_back(c_rred, 1);
        }
    }

    // Deferred Core-1 inject_col reduction (2 * sigmoid(sum / 4) -> c_inj_out)
    if constexpr (USE_COMBINE) {
        if (idx == 1u) {
            cb_wait_front(c_sumin_inj, G);
            cb_reserve_back(c_inj_out, 1);
            reconfig_data_format_srca(c_sumin_inj);
            pack_reconfig_data_format(c_inj_out);
            copy_init(c_sumin_inj);
            tile_regs_acquire();
            mmega::reduce_g_sumin<G, RED_VM, RED_ITER, true>(c_sumin_inj);
            mmega::sigmoid_vm<RED_VM, RED_ITER>(0);
            binop_with_scalar_tile_init();
            mmega::mul_s<RED_VM, RED_ITER>(0, TWO_BITS);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, c_inj_out);
            tile_regs_release();
            cb_push_back(c_inj_out, 1);
        }
    } else {
        (void)TWO_BITS;
        (void)c_inj_out;
        (void)c_sumin_inj;
    }

    // Deferred pops after all output pushes
    if constexpr (HAS_INJECT) {
        cb_pop_front(c_h, nj);
        cb_pop_front(c_b, nj * B_MULT);
        cb_pop_front(c_inj_in, 1);
        cb_pop_front(c_hnew, nj);
    } else {
        cb_pop_front(c_h, nj);
    }
    cb_pop_front(c_sq, NSQ);
    cb_pop_front(c_g, nj);
    cb_pop_front(c_gt, 1);
    cb_pop_front(c_const, 2);
    cb_pop_front(c_dw0, DOWN_SLOT0);
    cb_pop_front(c_dw1, DOWN_SLOT1);
    if constexpr (!HAS_ROUTER) {
        if (idx < LR_T) {
            cb_pop_front(c_sumin, G);
        }
    }
    if (n_r > 0u) {
        cb_pop_front(c_uw0, n_r * UP_JTILES);
    }
    if (nj > n_r) {
        cb_pop_front(c_uw1, (nj - n_r) * UP_JTILES);
    }
    cb_pop_front(c_act_all, LR_T);
    cb_pop_front(c_x, nk);
    if constexpr (HAS_ROUTER) {
        cb_pop_front(c_rw0, R_SLOT0);
        cb_pop_front(c_rw1, R_SLOT1);
        cb_pop_front(c_rx, nj);
        if (idx < R_NT) {
            cb_pop_front(c_sumin, G);
        }
    }
    if constexpr (USE_COMBINE) {
        if (idx == 1u) {
            cb_pop_front(c_sumin_inj, G);
        }
    }
}
