// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Read ranks 0 and 1 (BF16 dense) and the FP32 residual (dense or sparse L1) on NoC 0.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace r4pf_r {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    uint32_t off = 0;
    while (off < bytes) {
        const uint32_t n = (bytes - off > MEM_ZEROS_SIZE) ? MEM_ZEROS_SIZE : (bytes - off);
        noc_async_read(z, dst + off, n);
        off += n;
    }
}

template <uint32_t KT, uint32_t NP>
inline void zero_tail_bf16(uint64_t z, uint32_t base_dst) {
    constexpr uint32_t rem = KT & 31u;
    if constexpr (rem == 0u) return;
    const uint32_t last = base_dst + (NP - 1u) * BF_TILE;
    if constexpr (rem <= 16u) {
        if constexpr (rem < 16u) {
            zero_bytes(z, last + rem * 32u, (16u - rem) * 32u);
            zero_bytes(z, last + 512u + rem * 32u, (16u - rem) * 32u);
        }
        zero_bytes(z, last + 1024u, 1024u);
    } else {
        constexpr uint32_t rem2 = rem - 16u;
        zero_bytes(z, last + 1024u + rem2 * 32u, (16u - rem2) * 32u);
        zero_bytes(z, last + 1536u + rem2 * 32u, (16u - rem2) * 32u);
    }
}

template <uint32_t KT, uint32_t NP>
inline void zero_tail_fp32(uint64_t z, uint32_t base_dst) {
    constexpr uint32_t rem = KT & 31u;
    if constexpr (rem == 0u) return;
    const uint32_t last = base_dst + (NP - 1u) * FP32_TILE;
    if constexpr (rem <= 16u) {
        if constexpr (rem < 16u) {
            zero_bytes(z, last + rem * 64u, (16u - rem) * 64u);
            zero_bytes(z, last + 1024u + rem * 64u, (16u - rem) * 64u);
        }
        zero_bytes(z, last + 2048u, 2048u);
    } else {
        constexpr uint32_t rem2 = rem - 16u;
        zero_bytes(z, last + 2048u + rem2 * 64u, (16u - rem2) * 64u);
        zero_bytes(z, last + 3072u + rem2 * 64u, (16u - rem2) * 64u);
    }
}

template <uint32_t KT, uint32_t NP, uint32_t TILE0>
inline void read_dense_bf16_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z, uint32_t p_start) {
    constexpr uint32_t rem = KT & 31u;
    for (uint32_t i = 0; i < NP; ++i) {
        const uint32_t p = (p_start + i < NP) ? (p_start + i) : (p_start + i - NP);
        const uint32_t g = TILE0 + p;
        const uint64_t a =
            get_noc_addr_from_bank_id<false>(g % NUM_L1_BANKS, base_addr + (g / NUM_L1_BANKS) * BF_TILE);
        const uint32_t dst = dst_base + p * BF_TILE;
        if constexpr (rem == 0u) {
            noc_async_read(a, dst, BF_TILE);
        } else if (p + 1u < NP) {
            noc_async_read(a, dst, BF_TILE);
        } else if constexpr (rem <= 16u) {
            noc_async_read(a, dst, rem * 32u);
            noc_async_read(a + 512u, dst + 512u, rem * 32u);
        } else {
            constexpr uint32_t rem2 = rem - 16u;
            noc_async_read(a, dst, 1024u);
            noc_async_read(a + 1024u, dst + 1024u, rem2 * 32u);
            noc_async_read(a + 1536u, dst + 1536u, rem2 * 32u);
        }
    }
    zero_tail_bf16<KT, NP>(z, dst_base);
}

template <uint32_t KT, uint32_t NP, uint32_t TILE0>
inline void read_dense_fp32_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z, uint32_t p_start) {
    constexpr uint32_t rem = KT & 31u;
    for (uint32_t i = 0; i < NP; ++i) {
        const uint32_t p = (p_start + i < NP) ? (p_start + i) : (p_start + i - NP);
        const uint32_t g = TILE0 + p;
        const uint64_t a =
            get_noc_addr_from_bank_id<false>(g % NUM_L1_BANKS, base_addr + (g / NUM_L1_BANKS) * FP32_TILE);
        const uint32_t dst = dst_base + p * FP32_TILE;
        if constexpr (rem == 0u) {
            noc_async_read(a, dst, FP32_TILE);
        } else if (p + 1u < NP) {
            noc_async_read(a, dst, FP32_TILE);
        } else if constexpr (rem <= 16u) {
            noc_async_read(a, dst, rem * 64u);
            noc_async_read(a + 1024u, dst + 1024u, rem * 64u);
        } else {
            constexpr uint32_t rem2 = rem - 16u;
            noc_async_read(a, dst, 2048u);
            noc_async_read(a + 2048u, dst + 2048u, rem2 * 64u);
            noc_async_read(a + 3072u, dst + 3072u, rem2 * 64u);
        }
    }
    zero_tail_fp32<KT, NP>(z, dst_base);
}

template <uint32_t KT, uint32_t NP>
inline void read_vec_fp32_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z, uint32_t t_start) {
    uint32_t t = t_start;
    uint32_t bank = t % NUM_L1_BANKS;
    uint32_t boff = (t / NUM_L1_BANKS) * FP32_TILE;
    for (uint32_t i = 0; i < KT; ++i) {
        const uint64_t a = get_noc_addr_from_bank_id<false>(bank, base_addr + boff);
        if (++bank == NUM_L1_BANKS) {
            bank = 0;
            boff += FP32_TILE;
        }
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * FP32_TILE + fl * 1024u + fr * 64u;
        const uint32_t off_r = pt * FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
        noc_async_read(a, dst_base + off_l, 64u);
        noc_async_read(a + 1024u, dst_base + off_r, 64u);
        if (++t == KT) {
            t = 0u;
            bank = 0u;
            boff = 0u;
        }
    }
    zero_tail_fp32<KT, NP>(z, dst_base);
}

}  // namespace r4pf_r

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool DENSE_RES_IN = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t cb_y0 = 0, cb_y1 = 1, cb_res = 2;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t r_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t p0 = (t0 >> 5) % NP;

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Push y0/y1 first so compute Steps 1-3 overlap with the FP32 residual read.
    cb_reserve_back(cb_y0, NP);
    cb_reserve_back(cb_y1, NP);
    r4pf_r::read_dense_bf16_direct<KT, NP, 0u>(y_addr, get_write_ptr(cb_y0), z, p0);
    r4pf_r::read_dense_bf16_direct<KT, NP, NP>(y_addr, get_write_ptr(cb_y1), z, p0);
    noc_async_read_barrier();
    cb_push_back(cb_y0, NP);
    cb_push_back(cb_y1, NP);

    cb_reserve_back(cb_res, NP);
    if constexpr (DENSE_RES_IN) {
        r4pf_r::read_dense_fp32_direct<KT, NP, 0u>(r_addr, get_write_ptr(cb_res), z, p0);
    } else {
        r4pf_r::read_vec_fp32_direct<KT, NP>(r_addr, get_write_ptr(cb_res), z, t0);
    }
    noc_async_read_barrier();
    cb_push_back(cb_res, NP);
}
