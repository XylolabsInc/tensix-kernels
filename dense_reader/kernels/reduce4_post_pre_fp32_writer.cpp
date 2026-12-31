// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Read ranks 2 and 3 and both norm weights on NoC 1, then write the FP32 residual and BF16 next input.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace r4pf_w {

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

inline void pack_sticks_to_tile(uint32_t lwscr, uint32_t lw, uint32_t r0, uint32_t n_own) {
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u);
        const tt_l1_ptr uint32_t* sr =
            reinterpret_cast<const tt_l1_ptr uint32_t*>(lwscr + i * 64u + 32u);
        tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lw + fl * 512u + fr * 32u);
        tt_l1_ptr uint32_t* dr =
            reinterpret_cast<tt_l1_ptr uint32_t*>(lw + (fl + 1u) * 512u + fr * 32u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
    }
}

inline void unpack_write_bf16(uint32_t rd, uint32_t lscr, uint32_t out_addr, uint32_t t0, uint32_t n_own) {
    const uint32_t r0 = t0 & 31u;
    uint32_t bank = t0 % NUM_L1_BANKS;
    uint32_t boff = (t0 / NUM_L1_BANKS) * BF_TILE;
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t dst = lscr + i * BF_TILE;
        const tt_l1_ptr uint32_t* sl =
            reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + fl * 512u + fr * 32u);
        const tt_l1_ptr uint32_t* sr =
            reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + (fl + 1u) * 512u + fr * 32u);
        volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 512u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
        tk::store_done(dst + 540u);
        const uint64_t oa = get_noc_addr_from_bank_id<false>(bank, out_addr + boff);
        if (++bank == NUM_L1_BANKS) {
            bank = 0;
            boff += BF_TILE;
        }
        noc_async_write(dst, oa, BF_TILE);
    }
}

inline void unpack_write_fp32(uint32_t rd, uint32_t lscr, uint32_t out_addr, uint32_t t0, uint32_t n_own) {
    const uint32_t r0 = t0 & 31u;
    uint32_t bank = t0 % NUM_L1_BANKS;
    uint32_t boff = (t0 / NUM_L1_BANKS) * FP32_TILE;
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t r = r0 + i;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t dst = lscr + i * FP32_TILE;
        const tt_l1_ptr uint32_t* sl =
            reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + fl * 1024u + fr * 64u);
        const tt_l1_ptr uint32_t* sr =
            reinterpret_cast<const tt_l1_ptr uint32_t*>(rd + (fl + 1u) * 1024u + fr * 64u);
        volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
        volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 1024u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 16; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
        tk::store_done(dst + 1084u);
        const uint64_t oa = get_noc_addr_from_bank_id<false>(bank, out_addr + boff);
        if (++bank == NUM_L1_BANKS) {
            bank = 0;
            boff += FP32_TILE;
        }
        noc_async_write(dst, oa, FP32_TILE);
    }
}

}  // namespace r4pf_w

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool DENSE_OUT = get_compile_time_arg_val(2) != 0;
    constexpr auto wpost_args = TensorAccessorArgs<3>();
    constexpr auto wpre_args = TensorAccessorArgs<wpost_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_y2 = 3, cb_y3 = 4, cb_wpost = 5, cb_one = 6;
    constexpr uint32_t cb_wpre = 11, cb_out_x = 16, cb_out_h = 17, cb_wscr = 18;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t wpost_addr = get_arg_val<uint32_t>(1);
    const uint32_t ox_addr = get_arg_val<uint32_t>(2);
    const uint32_t oh_addr = get_arg_val<uint32_t>(3);
    const uint32_t wpre_addr = get_arg_val<uint32_t>(4);
    const uint32_t t0 = get_arg_val<uint32_t>(5);
    const uint32_t n_own = get_arg_val<uint32_t>(6);
    const uint32_t r0 = t0 & 31u;
    const uint32_t my_pt = t0 >> 5;
    const uint32_t p0 = my_pt % NP;

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    // Phase A: fetch y2, y3 and build cb_one concurrently so compute Steps 1-3 start immediately.
    cb_reserve_back(cb_y2, NP);
    cb_reserve_back(cb_y3, NP);
    r4pf_w::read_dense_direct<KT, NP, 2u * NP>(y_addr, get_write_ptr(cb_y2), z, p0);
    r4pf_w::read_dense_direct<KT, NP, 3u * NP>(y_addr, get_write_ptr(cb_y3), z, p0);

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

    const uint32_t w_pages = (n_own * 64u + r4pf_w::BF_TILE - 1u) / r4pf_w::BF_TILE;
    const uint32_t out_pages = DENSE_OUT ? n_own : (3u * n_own);

    // Phase B: fetch post_weight_dense + pre_weight sticks and zero staging concurrently with Steps 1-3.
    const auto wpost_acc = TensorAccessor(wpost_args, wpost_addr, r4pf_w::BF_TILE);
    const auto wpre_acc = TensorAccessor(wpre_args, wpre_addr, 64u);

    cb_reserve_back(cb_wpost, NP);
    cb_reserve_back(cb_wpre, 1);
    cb_reserve_back(cb_wscr, out_pages + w_pages);
    const uint32_t lscr_x = get_write_ptr(cb_wscr);
    const uint32_t lscr_h = DENSE_OUT ? lscr_x : (lscr_x + n_own * r4pf_w::FP32_TILE);
    const uint32_t lwscr = lscr_h + n_own * r4pf_w::BF_TILE;
    const uint32_t lwpost = get_write_ptr(cb_wpost);
    const uint32_t lwpre = get_write_ptr(cb_wpre);

    for (uint32_t i = 0; i < NP; ++i) {
        const uint32_t p = (p0 + i < NP) ? (p0 + i) : (p0 + i - NP);
        noc_async_read(wpost_acc.get_noc_addr(p), lwpost + p * r4pf_w::BF_TILE, r4pf_w::BF_TILE);
    }
    for (uint32_t i = 0; i < n_own; ++i) {
        noc_async_read(wpre_acc.get_noc_addr(t0 + i), lwscr + i * 64u, 64u);
    }
    r4pf_w::zero_bytes(z, lwpre, r4pf_w::BF_TILE);
    r4pf_w::zero_bytes(z, lscr_x, out_pages * r4pf_w::BF_TILE);
    noc_async_read_barrier();
    cb_push_back(cb_wpost, NP);

    invalidate_l1_cache();
    r4pf_w::pack_sticks_to_tile(lwscr, lwpre, r0, n_own);
    asm volatile("fence" ::: "memory");
    if (n_own != 0u) {
        const uint32_t last = r0 + n_own - 1u;
        TK_CB_STORE_DONE(lwpre + ((last & 16u) ? 3u : 1u) * 512u + ((last & 15u) + 1u) * 32u - 4u);
    }
    cb_push_back(cb_wpre, 1);

    // Pipelined FP32 x_new writeback (ready right after Step 4)
    cb_wait_front(cb_out_x, 1);
    if constexpr (DENSE_OUT) {
        if (r0 == 0u) {
            const uint64_t oa = get_noc_addr_from_bank_id<false>(
                my_pt % NUM_L1_BANKS, ox_addr + (my_pt / NUM_L1_BANKS) * r4pf_w::FP32_TILE);
            noc_async_write(get_read_ptr(cb_out_x), oa, r4pf_w::FP32_TILE);
        }
    } else {
        invalidate_l1_cache();
        r4pf_w::unpack_write_fp32(get_read_ptr(cb_out_x), lscr_x, ox_addr, t0, n_own);
    }

    // BF16 h_next writeback (ready after Step 7)
    cb_wait_front(cb_out_h, 1);
    invalidate_l1_cache();
    r4pf_w::unpack_write_bf16(get_read_ptr(cb_out_h), lscr_h, oh_addr, t0, n_own);
    noc_async_write_barrier();
    cb_pop_front(cb_out_x, 1);
    cb_pop_front(cb_out_h, 1);
}
