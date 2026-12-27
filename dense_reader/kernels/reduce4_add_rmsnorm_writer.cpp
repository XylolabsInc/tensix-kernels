// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer (NOC1) of dense_reader/fast_rmsnorm.py::reduce4_add_rmsnorm.
// Streams rank-2 and rank-3 partials (y2, y3) on NOC1, builds cb_one concurrently to unblock
// compute immediately, overlaps DRAM gamma reads and scratch zeroing with Steps 1-3, and
// pipelines writeback of x_new (dense or sparse) and h_norm (sparse L1 interleaved).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace r4n_w {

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

inline void unpack_write_l1(uint32_t rd, uint32_t lscr, uint32_t out_addr, uint32_t t0, uint32_t n_own) {
    const uint32_t r0 = t0 & 31u;
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = fl * 512u + fr * 32u;
        const uint32_t off_r = (fl + 1u) * 512u + fr * 32u;
        const uint32_t dst = lscr + i * BF_TILE;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + off_l);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + off_r);
        volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 512u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
    }
    if (n_own != 0) {
        tk::store_done(lscr + (n_own - 1u) * BF_TILE + 512u + 28u);
    }
    uint32_t bank = t0 % NUM_L1_BANKS;
    uint32_t boff = (t0 / NUM_L1_BANKS) * BF_TILE;
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint64_t oa = next_l1_addr(out_addr, bank, boff);
        noc_async_write(lscr + i * BF_TILE, oa, BF_TILE);
    }
}

}  // namespace r4n_w

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool DENSE_IN = get_compile_time_arg_val(2) != 0;
    constexpr bool DENSE_X_OUT = get_compile_time_arg_val(3) != 0;
    constexpr auto w_args = TensorAccessorArgs<4>();

    constexpr uint32_t cb_y2 = 3, cb_y3 = 4, cb_w = 5, cb_one = 6;
    constexpr uint32_t cb_out_x = 16, cb_out_h = 17, cb_wscr = 18;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t ox_addr = get_arg_val<uint32_t>(2);
    const uint32_t oh_addr = get_arg_val<uint32_t>(3);
    const uint32_t t0 = get_arg_val<uint32_t>(4);
    const uint32_t n_own = get_arg_val<uint32_t>(5);
    const uint32_t r0 = t0 & 31u;
    const uint32_t my_pt = t0 >> 5;
    const uint32_t p0 = my_pt % NP;

    const auto w_acc = TensorAccessor(w_args, w_addr, 64u);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    const uint32_t out_pages = DENSE_X_OUT ? n_own : (2u * n_own);
    const uint32_t w_pages = (n_own * 64u + r4n_w::BF_TILE - 1u) / r4n_w::BF_TILE;
    cb_reserve_back(cb_y2, NP);
    cb_reserve_back(cb_y3, NP);
    cb_reserve_back(cb_wscr, out_pages + w_pages);
    const uint32_t lscr_base = get_write_ptr(cb_wscr);
    const uint32_t lscr_x = lscr_base;
    const uint32_t lscr_h = DENSE_X_OUT ? lscr_base : (lscr_base + n_own * r4n_w::BF_TILE);
    const uint32_t lwscr = lscr_h + n_own * r4n_w::BF_TILE;

    // 1. Fetch rank-2 and rank-3 partials first and build cb_one concurrently so compute
    //    starts immediately without stalling on DRAM gamma reads.
    if constexpr (DENSE_IN) {
        r4n_w::read_dense_direct<KT, NP, 2u * NP>(y_addr, get_write_ptr(cb_y2), z, p0);
        r4n_w::read_dense_direct<KT, NP, 3u * NP>(y_addr, get_write_ptr(cb_y3), z, p0);
    } else {
        r4n_w::read_vec_direct<KT, NP, 2u * KT>(y_addr, get_write_ptr(cb_y2), z, t0);
        r4n_w::read_vec_direct<KT, NP, 3u * KT>(y_addr, get_write_ptr(cb_y3), z, t0);
    }

    cb_reserve_back(cb_one, 1);
    {
        tt_l1_ptr uint32_t* op = reinterpret_cast<tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t i = 0; i < 512; ++i) op[i] = 0x3F803F80u;
    }
    asm volatile("fence" ::: "memory");
    TK_CB_STORE_DONE(get_write_ptr(cb_one) + 2044u);
    cb_push_back(cb_one, 1);

    noc_async_read_barrier();
    cb_push_back(cb_y2, NP);
    cb_push_back(cb_y3, NP);

    // 2. Overlap gamma reads, cb_w zeroing, and output scratch zeroing with compute Steps 1-3.
    cb_reserve_back(cb_w, 1);
    const uint32_t lw = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < n_own; ++i) {
        noc_async_read(w_acc.get_noc_addr(t0 + i), lwscr + i * 64u, 64u);
    }
    r4n_w::zero_bytes(z, lw, r4n_w::BF_TILE);
    r4n_w::zero_bytes(z, lscr_base, out_pages * r4n_w::BF_TILE);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = fl * 512u + fr * 32u;
        const uint32_t off_r = (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u + 32u);
        tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lw + off_l);
        tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lw + off_r);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
    }
    asm volatile("fence" ::: "memory");
    if (n_own != 0u) {
        const uint32_t last = r0 + n_own - 1u;
        TK_CB_STORE_DONE(lw + ((last & 16u) ? 3u : 1u) * 512u
                         + ((last & 15u) + 1u) * 32u - 4u);
    }
    cb_push_back(cb_w, 1);

    // 3. Pipelined x_new writeback (ready after Step 1) and h_norm writeback (ready after Step 4).
    cb_wait_front(cb_out_x, 1);
    if constexpr (DENSE_X_OUT) {
        if (r0 == 0u) {
            const uint64_t oa = get_noc_addr_from_bank_id<false>(
                my_pt % NUM_L1_BANKS, ox_addr + (my_pt / NUM_L1_BANKS) * r4n_w::BF_TILE);
            noc_async_write(get_read_ptr(cb_out_x), oa, r4n_w::BF_TILE);
        }
    } else {
        invalidate_l1_cache();
        r4n_w::unpack_write_l1(get_read_ptr(cb_out_x), lscr_x, ox_addr, t0, n_own);
    }

    cb_wait_front(cb_out_h, 1);
    invalidate_l1_cache();
    r4n_w::unpack_write_l1(get_read_ptr(cb_out_h), lscr_h, oh_addr, t0, n_own);
    noc_async_write_barrier();
    cb_pop_front(cb_out_x, 1);
    cb_pop_front(cb_out_h, 1);
}
