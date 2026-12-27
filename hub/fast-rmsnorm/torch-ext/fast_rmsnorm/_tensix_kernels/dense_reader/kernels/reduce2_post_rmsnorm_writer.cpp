// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer (NOC1) of dense_reader/fast_rmsnorm.py::reduce2_rmsnorm.
// Streams rank-1 dense-packed y1 on NOC1 alongside owned gamma rows, builds cb_one,
// and writes owned BF16 or FP32 output tiles (L1 or DRAM interleaved).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace r2p_w {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;

template <uint32_t KT, uint32_t NP>
inline void zero_tail(uint64_t z, uint32_t base_dst) {
    constexpr uint32_t rem = KT & 31u;
    if constexpr (rem == 0u) return;
    const uint32_t last = base_dst + (NP - 1u) * BF_TILE;
    if constexpr (rem <= 16u) {
        if constexpr (rem < 16u) {
            noc_async_read(z, last + rem * 32u, (16u - rem) * 32u);
            noc_async_read(z, last + 512u + rem * 32u, (16u - rem) * 32u);
        }
        noc_async_read(z, last + 1024u, 1024u);
    } else {
        constexpr uint32_t rem2 = rem - 16u;
        noc_async_read(z, last + 1024u + rem2 * 32u, (16u - rem2) * 32u);
        noc_async_read(z, last + 1536u + rem2 * 32u, (16u - rem2) * 32u);
    }
}

template <uint32_t KT, uint32_t NP, uint32_t TILE0>
inline void read_dense_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z, uint32_t p_start) {
    constexpr uint32_t rem = KT & 31u;
    for (uint32_t i = 0; i < NP; ++i) {
        const uint32_t p = (p_start + i < NP) ? (p_start + i) : (p_start + i - NP);
        const uint32_t g = TILE0 + p;
        const uint64_t a = get_noc_addr_from_bank_id<false>(g % NUM_L1_BANKS, base_addr + (g / NUM_L1_BANKS) * BF_TILE);
        const uint32_t dst = dst_base + p * BF_TILE;
        if (rem == 0u || p + 1u < NP) {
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

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    uint32_t off = 0;
    while (off < bytes) {
        const uint32_t n = (bytes - off > MEM_ZEROS_SIZE) ? MEM_ZEROS_SIZE : (bytes - off);
        noc_async_read(z, dst + off, n);
        off += n;
    }
}

template <bool OUT_FP32, bool OUT_DRAM>
inline void unpack_write(uint32_t rd, uint32_t lscr, uint32_t out_addr, uint32_t t0, uint32_t n_own) {
    constexpr uint32_t ty = OUT_FP32 ? FP32_TILE : BF_TILE;
    constexpr uint32_t NB = OUT_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    const uint32_t r0 = t0 & 31u;
    uint32_t bank = t0 % NB;
    uint32_t boff = (t0 / NB) * ty;
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t dst = lscr + i * ty;
        if constexpr (OUT_FP32) {
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + fl * 1024u + fr * 64u);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + (fl + 1u) * 1024u + fr * 64u);
            volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 1024u);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 16; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        } else {
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + fl * 512u + fr * 32u);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + (fl + 1u) * 512u + fr * 32u);
            volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 512u);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 8; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        }
        tk::store_done(dst + (OUT_FP32 ? 1084u : 540u));
        const uint64_t oa = get_noc_addr_from_bank_id<OUT_DRAM>(bank, out_addr + boff);
        if (++bank == NB) {
            bank = 0;
            boff += ty;
        }
        noc_async_write(dst, oa, ty);
    }
}

}  // namespace r2p_w

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool OUT_FP32 = get_compile_time_arg_val(2) != 0;
    constexpr bool OUT_DRAM = get_compile_time_arg_val(3) != 0;
    constexpr bool TWO_RANKS = get_compile_time_arg_val(4) != 0;
    constexpr bool DENSE_OUT = get_compile_time_arg_val(5) != 0;
    constexpr auto w_args = TensorAccessorArgs<6>();

    constexpr uint32_t cb_y1 = 2, cb_w = 3, cb_one = 4, cb_out = 16, cb_wscr = 18;
    constexpr uint32_t ty = OUT_FP32 ? r2p_w::FP32_TILE : r2p_w::BF_TILE;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t o_addr = get_arg_val<uint32_t>(2);
    const uint32_t t0     = get_arg_val<uint32_t>(3);
    const uint32_t n_own  = get_arg_val<uint32_t>(4);
    const uint32_t r0     = t0 & 31u;
    const uint32_t p0     = (t0 >> 5) % NP;

    const auto w_acc = TensorAccessor(w_args, w_addr, 64u);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    const uint32_t o_pages = DENSE_OUT ? 0u : (OUT_FP32 ? (2u * n_own) : n_own);
    if constexpr (TWO_RANKS) {
        cb_reserve_back(cb_y1, NP);
    }
    cb_reserve_back(cb_wscr, o_pages + 1u);
    const uint32_t lscr_o = get_write_ptr(cb_wscr);
    const uint32_t lwscr  = DENSE_OUT ? lscr_o : (lscr_o + n_own * ty);

    if constexpr (TWO_RANKS) {
        r2p_w::read_dense_direct<KT, NP, NP>(y_addr, get_write_ptr(cb_y1), z, p0);
    }
    for (uint32_t i = 0; i < n_own; ++i) {
        noc_async_read(w_acc.get_noc_addr(t0 + i), lwscr + i * 64u, 64u);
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
    if constexpr (TWO_RANKS) {
        cb_push_back(cb_y1, NP);
    }

    cb_reserve_back(cb_w, 1);
    const uint32_t lw = get_write_ptr(cb_w);
    noc_async_read(z, lw, r2p_w::BF_TILE);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u + 32u);
        tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lw + fl * 512u + fr * 32u);
        tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lw + (fl + 1u) * 512u + fr * 32u);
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

    if constexpr (!DENSE_OUT) {
        r2p_w::zero_bytes(z, lscr_o, n_own * ty);
        noc_async_read_barrier();
    }

    cb_wait_front(cb_out, 1);
    if constexpr (DENSE_OUT) {
        const uint32_t rd = get_read_ptr(cb_out);
        const uint32_t my_pt = t0 >> 5;
        const uint64_t oa = get_noc_addr_from_bank_id<false>(
            my_pt % NUM_L1_BANKS, o_addr + (my_pt / NUM_L1_BANKS) * r2p_w::BF_TILE);
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint32_t r = r0 + i;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const uint32_t off_l = fl * 512u + fr * 32u;
            const uint32_t off_r = (fl + 1u) * 512u + fr * 32u;
            noc_async_write(rd + off_l, oa + off_l, 32u);
            noc_async_write(rd + off_r, oa + off_r, 32u);
        }
        noc_async_write_barrier();
    } else {
        invalidate_l1_cache();
        r2p_w::unpack_write<OUT_FP32, OUT_DRAM>(get_read_ptr(cb_out), lscr_o, o_addr, t0, n_own);
        noc_async_write_barrier();
    }
    cb_pop_front(cb_out, 1);
}
