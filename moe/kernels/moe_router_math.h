// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Integer-only Q30 fixed-point routing math shared by moe_router_fused_writer.cpp (exact sign-magnitude FP32 order
// key, Q32.32 conversion, degree-9 Q30 exp, Newton reciprocal, Q30 sigmoid, 64-bit unsigned division, and RNE BF16
// conversion).

#pragma once

#include <cstdint>
#include "moe_sigmoid_q30.h"

namespace moe_rf {

// FP32 bit pattern -> unsigned monotonic order key (-0.0 normalized to +0.0 so -0 == +0 on ties).
inline uint32_t order_key(uint32_t b) {
    if ((b & 0x7FFFFFFFu) == 0u) {
        b = 0u;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// FP32 bits -> Q32.32 (|x| < 2^31; denormals and |x| < 2^-56 -> 0).
inline int64_t to_q32(uint32_t b) {
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xFFu);
    if (e == 0) {
        return 0;
    }
    const int64_t m = static_cast<int64_t>((b & 0x7FFFFFu) | 0x800000u);
    const int32_t sh = e - 118;
    int64_t v;
    if (sh >= 39) {
        v = INT64_MAX;
    } else if (sh >= 0) {
        v = m << sh;
    } else if (sh > -64) {
        v = m >> (-sh);
    } else {
        v = 0;
    }
    return (b & 0x80000000u) ? -v : v;
}

// exp(d) for d <= 0 in Q32.32, returned in Q2.30 (0 for d < -64).
inline uint64_t exp_q30(int64_t d) {
    if (d < -(static_cast<int64_t>(64) << 32)) {
        return 0;
    }
    const int32_t d24 = static_cast<int32_t>(d >> 8);
    constexpr int64_t LOG2E = 1549082005;  // log2(e) in Q2.30
    const int32_t t = static_cast<int32_t>((static_cast<int64_t>(d24) * LOG2E) >> 30);
    const int32_t n = t >> 24;
    const int64_t f = static_cast<int64_t>(t - (n << 24)) << 6;
    constexpr int64_t C[10] = {1073741824, 744261118, 257941248, 59597083, 10327387,
                               1431680,    165394,    16377,     1419,     109};
    int64_t p = C[9];
    for (int j = 8; j >= 0; --j) {
        p = C[j] + ((p * f) >> 30);
    }
    const int32_t sh = -n;
    return sh >= 32 ? 0 : static_cast<uint64_t>(p) >> sh;
}

// 64-bit unsigned division by shift-and-subtract (no libgcc dependency on RISC-V).
inline uint64_t udiv64(uint64_t n, uint64_t d) {
    uint64_t q = 0, r = 0;
    for (int b = 63; b >= 0; --b) {
        r = (r << 1) | ((n >> b) & 1u);
        if (r >= d) {
            r -= d;
            q |= static_cast<uint64_t>(1) << b;
        }
    }
    return q;
}

// 1 / y for y in [1, 2] in Q2.30 -> Q2.30 via 3 Newton iterations.
inline uint64_t recip_q30(uint64_t y) {
    constexpr int64_t A = 1515870810;  // 24/17 in Q2.30
    constexpr int64_t B = 505290270;   // 8/17 in Q2.30
    int64_t r = A - ((B * static_cast<int64_t>(y)) >> 30);
    for (int i = 0; i < 3; ++i) {
        const int64_t e = (static_cast<int64_t>(1) << 31) - ((static_cast<int64_t>(y) * r) >> 30);
        r = (r * e) >> 30;
    }
    return static_cast<uint64_t>(r);
}


// Signed 64-bit saturating add.
inline int64_t saturating_add(int64_t a, int64_t b) {
    if (b > 0 && a > INT64_MAX - b) {
        return INT64_MAX;
    }
    if (b < 0 && a < INT64_MIN - b) {
        return INT64_MIN;
    }
    return a + b;
}

// Tight linear-interpolation bounds of sigmoid(x), x in Q32.32: (lower, upper) in Q2.30.
inline void sigmoid_bounds(int64_t x, uint32_t& lo, uint32_t& hi) {
    const int64_t i = (x >> 28) + 256;
    if (i < 0) {
        lo = 0;
        hi = SIG_Q30[0] + 64u;
    } else if (i >= 512) {
        lo = SIG_Q30[512] > 64u ? SIG_Q30[512] - 64u : 0u;
        hi = (1u << 30) + 64u;
    } else {
        const uint32_t s0 = SIG_Q30[i];
        const uint32_t s1 = SIG_Q30[i + 1];
        const uint32_t frac = static_cast<uint32_t>((static_cast<uint64_t>(x) >> 16) & 0xFFFu);
        const uint32_t mid = s0 + static_cast<uint32_t>((static_cast<uint64_t>(s1 - s0) * frac) >> 12);
        constexpr uint32_t MARGIN = 56000u;
        lo = mid > MARGIN ? (mid - MARGIN) : 0u;
        hi = mid + MARGIN;
        if (lo < s0) lo = s0 > 64u ? s0 - 64u : 0u;
        if (hi > s1 + 64u) hi = s1 + 64u;
    }
}

// sigmoid(x) for x in Q32.32 -> Q2.30.
inline uint64_t sigmoid_q30(int64_t x) {
    const uint64_t u = exp_q30(x >= 0 ? -x : x);
    const uint64_t r = recip_q30((static_cast<uint64_t>(1) << 30) + u);
    return x >= 0 ? r : (u * r) >> 30;
}

// Q0.30 non-negative value -> BF16 bits, round to nearest even.
inline uint16_t q30_to_bf16(uint64_t w) {
    if (w == 0) {
        return 0;
    }
    int32_t p = 63;
    while (!((w >> p) & 1u)) {
        --p;
    }
    uint32_t ex = static_cast<uint32_t>(p + 97);
    uint32_t mant;
    if (p >= 7) {
        const int32_t s = p - 7;
        mant = static_cast<uint32_t>(w >> s) & 0x7Fu;
        const uint64_t rem = w & ((static_cast<uint64_t>(1) << s) - 1u);
        const uint64_t half = s > 0 ? static_cast<uint64_t>(1) << (s - 1) : 0;
        if (s > 0 && (rem > half || (rem == half && (mant & 1u)))) {
            if (++mant == 0x80u) {
                mant = 0;
                ++ex;
            }
        }
    } else {
        mant = static_cast<uint32_t>(w << (7 - p)) & 0x7Fu;
    }
    return static_cast<uint16_t>((ex << 7) | mant);
}

}  // namespace moe_rf
