// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of dense_reader/fast_rmsnorm.py (gated_group_rmsnorm): reads gamma weight w on NOC1
// concurrently with BRISC (directly into cb_pw when w resides in L1), unpacks normalized output
// rows into full BF16 tiles with rows 1..31 zeroed, and writes them to out.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace fggn_w {

constexpr uint32_t BF_TILE = 2048;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

FORCE_INLINE void zero_tail_rows(uint64_t z, uint32_t base, uint32_t valid_rows, uint32_t n_tiles) {
    const uint32_t rem = valid_rows & 31u;
    if (rem == 0) {
        return;
    }
    const uint32_t tb = base + (n_tiles - 1u) * BF_TILE;
    if (rem < 16u) {
        const uint32_t top_bytes = (16u - rem) * 32u;
        zero_bytes(z, tb + rem * 32u, top_bytes);
        zero_bytes(z, tb + 512u + rem * 32u, top_bytes);
        zero_bytes(z, tb + 1024u, 1024u);
    } else {
        const uint32_t fr = rem - 16u;
        const uint32_t bot_bytes = (16u - fr) * 32u;
        zero_bytes(z, tb + 1024u + fr * 32u, bot_bytes);
        zero_bytes(z, tb + 1536u + fr * 32u, bot_bytes);
    }
}

template <bool IS_DRAM>
inline uint64_t next_addr(uint32_t base_addr, uint32_t& bank, uint32_t& boff) {
    const uint64_t a = get_noc_addr_from_bank_id<IS_DRAM>(bank, base_addr + boff);
    if constexpr (IS_DRAM) {
        if (++bank == NUM_DRAM_BANKS) {
            bank = 0;
            boff += BF_TILE;
        }
    } else {
        if (++bank == NUM_L1_BANKS) {
            bank = 0;
            boff += BF_TILE;
        }
    }
    return a;
}

}  // namespace fggn_w

void kernel_main() {
    constexpr uint32_t TG = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool W_DRAM = get_compile_time_arg_val(2) != 0;
    constexpr bool OUT_DRAM = get_compile_time_arg_val(3) != 0;
    constexpr bool ONE_READ = get_compile_time_arg_val(4) != 0;
    constexpr bool W_DIRECT = !W_DRAM;
    constexpr uint32_t STRIDE = ONE_READ ? 576u : 128u;
    constexpr uint32_t R_OFF = ONE_READ ? 512u : 64u;

    constexpr uint32_t cb_pw = 2, cb_out = 16, cb_wscr = 17;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t base_t = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);

    const uint64_t zero_noc = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_wscr, 1);
    const uint32_t lscr = get_write_ptr(cb_wscr);
    cb_reserve_back(cb_pw, NP);
    const uint32_t lpw = get_write_ptr(cb_pw);

    uint32_t w_bank = W_DRAM ? (base_t % NUM_DRAM_BANKS) : (base_t % NUM_L1_BANKS);
    uint32_t w_boff = (W_DRAM ? (base_t / NUM_DRAM_BANKS) : (base_t / NUM_L1_BANKS)) * fggn_w::BF_TILE;
    for (uint32_t t = 0; t < TG; ++t) {
        const uint64_t wa = fggn_w::next_addr<W_DRAM>(w_addr, w_bank, w_boff);
        if constexpr (W_DIRECT) {
            const uint32_t pt = t >> 5;
            const uint32_t r = t & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const uint32_t off_l = pt * fggn_w::BF_TILE + fl * 512u + fr * 32u;
            noc_async_read(wa, lpw + off_l, 32);
            noc_async_read(wa + 512u, lpw + off_l + 512u, 32);
        } else if constexpr (ONE_READ) {
            noc_async_read(wa, lscr + t * STRIDE, 544);
        } else {
            noc_async_read(wa, lscr + t * STRIDE, 32);
            noc_async_read(wa + 512u, lscr + t * STRIDE + 64u, 32);
        }
    }
    fggn_w::zero_tail_rows(zero_noc, lpw, TG, NP);
    if constexpr (W_DIRECT) {
        // Overlap output staging zeroing with gamma weight reads when scratch is unused!
        fggn_w::zero_bytes(zero_noc, lscr, TG * fggn_w::BF_TILE);
    }
    noc_async_read_barrier();

    if constexpr (!W_DIRECT) {
        invalidate_l1_cache();
        for (uint32_t t = 0; t < TG; ++t) {
            const uint32_t pt = t >> 5;
            const uint32_t r = t & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const uint32_t off_l = pt * fggn_w::BF_TILE + fl * 512u + fr * 32u;
            const uint32_t off_r = off_l + 512u;
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * STRIDE);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * STRIDE + R_OFF);
            tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lpw + off_l);
            tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lpw + off_r);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 8; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        }
        asm volatile("fence" ::: "memory");
        if constexpr (TG > 0u) {
            const uint32_t last = TG - 1u;
            TK_CB_STORE_DONE(lpw + (last >> 5) * 2048u + ((last & 16u) ? 3u : 1u) * 512u
                             + ((last & 15u) + 1u) * 32u - 4u);
        }
        cb_push_back(cb_pw, NP);
        fggn_w::zero_bytes(zero_noc, lscr, TG * fggn_w::BF_TILE);
        noc_async_read_barrier();
    } else {
        cb_push_back(cb_pw, NP);
    }

    cb_wait_front(cb_out, NP);
    invalidate_l1_cache();
    const uint32_t lp = get_read_ptr(cb_out);

    uint32_t o_bank = OUT_DRAM ? (base_t % NUM_DRAM_BANKS) : (base_t % NUM_L1_BANKS);
    uint32_t o_boff = (OUT_DRAM ? (base_t / NUM_DRAM_BANKS) : (base_t / NUM_L1_BANKS)) * fggn_w::BF_TILE;
    for (uint32_t t = 0; t < TG; ++t) {
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * fggn_w::BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = off_l + 512u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lp + off_l);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lp + off_r);
        const uint32_t dst_tile = lscr + t * fggn_w::BF_TILE;
        volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
        volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + 512u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
        tk::store_done(dst_tile + 512u + 28u);
        const uint64_t oa = fggn_w::next_addr<OUT_DRAM>(out_addr, o_bank, o_boff);
        noc_async_write(dst_tile, oa, fggn_w::BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, NP);
}
