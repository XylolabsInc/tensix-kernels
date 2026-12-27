// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader (NOC0) of dense_reader/fast_rmsnorm.py::reduce4_add_rmsnorm.
// Streams rank-0 and rank-1 partials (y0, y1) and optional residual x from L1 interleaved
// BF16 TILE layout (either sparse [1, 1, 1, K] or dense-packed [1, 1, 32, NP*32]) into NP
// dense tiles with disjoint tail zeroing for non-multiple-of-32 KT.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace r4n_r {

constexpr uint32_t BF_TILE = 2048;

inline uint64_t next_l1_addr(uint32_t base_addr, uint32_t& bank, uint32_t& boff) {
    const uint64_t a = get_noc_addr_from_bank_id<false>(bank, base_addr + boff);
    if (++bank == NUM_L1_BANKS) {
        bank = 0;
        boff += BF_TILE;
    }
    return a;
}

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    uint32_t off = 0;
    while (off < bytes) {
        const uint32_t n = (bytes - off > MEM_ZEROS_SIZE) ? MEM_ZEROS_SIZE : (bytes - off);
        noc_async_read(z, dst + off, n);
        off += n;
    }
}

template <uint32_t KT, uint32_t NP>
inline void zero_tail(uint64_t z, uint32_t base_dst) {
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

template <uint32_t KT, uint32_t NP, uint32_t TILE0>
inline void read_vec_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z, uint32_t t_start) {
    constexpr uint32_t wrap_bank = TILE0 % NUM_L1_BANKS;
    constexpr uint32_t wrap_boff = (TILE0 / NUM_L1_BANKS) * BF_TILE;
    uint32_t t = t_start;
    const uint32_t g0 = TILE0 + t;
    uint32_t bank = g0 % NUM_L1_BANKS;
    uint32_t boff = (g0 / NUM_L1_BANKS) * BF_TILE;
    for (uint32_t i = 0; i < KT; ++i) {
        const uint64_t a = next_l1_addr(base_addr, bank, boff);
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        noc_async_read(a, dst_base + off_l, 32u);
        noc_async_read(a + 512u, dst_base + off_r, 32u);
        if (++t == KT) {
            t = 0u;
            bank = wrap_bank;
            boff = wrap_boff;
        }
    }
    zero_tail<KT, NP>(z, dst_base);
}

// Read NP dense-packed tiles starting at TILE0; for the final partial tile, read only valid
// rows so zero_tail writes strictly disjoint bytes under a single barrier.
template <uint32_t KT, uint32_t NP, uint32_t TILE0>
inline void read_dense_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z, uint32_t p_start) {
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
    zero_tail<KT, NP>(z, dst_base);
}

}  // namespace r4n_r

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool HAS_RES = get_compile_time_arg_val(2) != 0;
    constexpr bool DENSE_IN = get_compile_time_arg_val(3) != 0;
    constexpr bool DENSE_X_IN = get_compile_time_arg_val(4) != 0;

    constexpr uint32_t cb_y0 = 0;
    constexpr uint32_t cb_y1 = 1;
    constexpr uint32_t cb_x = 2;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t p0 = (t0 >> 5) % NP;

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_y0, NP);
    cb_reserve_back(cb_y1, NP);
    if constexpr (HAS_RES) {
        cb_reserve_back(cb_x, NP);
    }

    if constexpr (DENSE_IN) {
        r4n_r::read_dense_direct<KT, NP, 0u>(y_addr, get_write_ptr(cb_y0), z, p0);
        r4n_r::read_dense_direct<KT, NP, NP>(y_addr, get_write_ptr(cb_y1), z, p0);
    } else {
        r4n_r::read_vec_direct<KT, NP, 0u>(y_addr, get_write_ptr(cb_y0), z, t0);
        r4n_r::read_vec_direct<KT, NP, KT>(y_addr, get_write_ptr(cb_y1), z, t0);
    }
    if constexpr (HAS_RES) {
        if constexpr (DENSE_X_IN) {
            r4n_r::read_dense_direct<KT, NP, 0u>(x_addr, get_write_ptr(cb_x), z, p0);
        } else {
            r4n_r::read_vec_direct<KT, NP, 0u>(x_addr, get_write_ptr(cb_x), z, t0);
        }
    }

    noc_async_read_barrier();

    cb_push_back(cb_y0, NP);
    cb_push_back(cb_y1, NP);
    if constexpr (HAS_RES) {
        cb_push_back(cb_x, NP);
    }
}
