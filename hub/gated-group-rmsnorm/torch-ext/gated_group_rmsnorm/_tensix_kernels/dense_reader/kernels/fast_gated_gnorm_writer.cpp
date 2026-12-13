// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Writer of dense_reader/fast_rmsnorm.py (gated_group_rmsnorm): reads gamma weight w on NOC1
// into c_2 concurrently with BRISC's y/z reads, then unpacks rows 0..TG-1 from NP packed BF16
// output tiles and writes pages base_t..base_t+TG-1 with zero-modulo bank stepping.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace fggn_w {

constexpr uint32_t BF_TILE = 2048;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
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
    constexpr uint32_t STRIDE = ONE_READ ? 576u : 128u;
    constexpr uint32_t R_OFF = ONE_READ ? 512u : 64u;

    constexpr uint32_t cb_pw = 2, cb_out = 16, cb_wscr = 17;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t base_t = get_arg_val<uint32_t>(1);
    const uint32_t w_addr = get_arg_val<uint32_t>(2);

    const uint64_t zero_noc = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_wscr, 1);
    const uint32_t lscr = get_write_ptr(cb_wscr);

    // 1. Read gamma weight w on NOC1 into lscr concurrently with BRISC reading y and z.
    uint32_t w_bank = W_DRAM ? (base_t % NUM_DRAM_BANKS) : (base_t % NUM_L1_BANKS);
    uint32_t w_boff = (W_DRAM ? (base_t / NUM_DRAM_BANKS) : (base_t / NUM_L1_BANKS)) * fggn_w::BF_TILE;
    for (uint32_t t = 0; t < TG; ++t) {
        const uint64_t wa = fggn_w::next_addr<W_DRAM>(w_addr, w_bank, w_boff);
        if constexpr (ONE_READ) {
            noc_async_read(wa, lscr + t * STRIDE, 544);
        } else {
            noc_async_read(wa, lscr + t * STRIDE, 32);
            noc_async_read(wa + 512u, lscr + t * STRIDE + 64u, 32);
        }
    }
    cb_reserve_back(cb_pw, NP);
    const uint32_t lpw = get_write_ptr(cb_pw);
    fggn_w::zero_bytes(zero_noc, lpw, NP * fggn_w::BF_TILE);
    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t t = 0; t < TG; ++t) {
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * fggn_w::BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * fggn_w::BF_TILE + (fl + 1u) * 512u + fr * 32u;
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
    cb_push_back(cb_pw, NP);

    // 2. Zero output staging tiles while compute runs Steps 1-5.
    fggn_w::zero_bytes(zero_noc, lscr, TG * fggn_w::BF_TILE);
    noc_async_read_barrier();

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
        const uint32_t off_r = pt * fggn_w::BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lp + off_l);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lp + off_r);
        const uint32_t dst_tile = lscr + t * fggn_w::BF_TILE;
        tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(dst_tile);
        tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(dst_tile + 512u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
        asm volatile("fence" ::: "memory");
        const uint64_t oa = fggn_w::next_addr<OUT_DRAM>(out_addr, o_bank, o_boff);
        noc_async_write(dst_tile, oa, fggn_w::BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, NP);
}
