// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Reader of dense_reader/fast_rmsnorm.py (gated_group_rmsnorm): single-row decode gated group
// RMSNorm over [1, 1, 1, K] BF16 TILE inputs y and z split across G independent cores (BRISC
// reads y and z on NOC0 while NCRISC reads gamma w on NOC1 with zero-modulo bank stepping).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace fggn {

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

template <uint32_t STRIDE, uint32_t R_OFF>
inline void scatter_rows(uint32_t lscr, uint32_t lp, uint32_t tg) {
    for (uint32_t t = 0; t < tg; ++t) {
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * STRIDE);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * STRIDE + R_OFF);
        tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_l);
        tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_r);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
    }
}

}  // namespace fggn

void kernel_main() {
    constexpr uint32_t TG = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool Y_DRAM = get_compile_time_arg_val(2) != 0;
    constexpr bool Z_DRAM = get_compile_time_arg_val(3) != 0;
    constexpr bool ONE_READ = get_compile_time_arg_val(4) != 0;
    constexpr uint32_t STRIDE = ONE_READ ? 576u : 128u;
    constexpr uint32_t R_OFF = ONE_READ ? 512u : 64u;

    constexpr uint32_t cb_py = 0, cb_pz = 1, cb_scr = 3, cb_one = 4;

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t z_addr = get_arg_val<uint32_t>(a++);
    const uint32_t base_t = get_arg_val<uint32_t>(a++);

    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr_y = get_write_ptr(cb_scr);
    const uint32_t lscr_z = lscr_y + TG * STRIDE;

    uint32_t y_bank = Y_DRAM ? (base_t % NUM_DRAM_BANKS) : (base_t % NUM_L1_BANKS);
    uint32_t y_boff = (Y_DRAM ? (base_t / NUM_DRAM_BANKS) : (base_t / NUM_L1_BANKS)) * fggn::BF_TILE;
    uint32_t z_bank = Z_DRAM ? (base_t % NUM_DRAM_BANKS) : (base_t % NUM_L1_BANKS);
    uint32_t z_boff = (Z_DRAM ? (base_t / NUM_DRAM_BANKS) : (base_t / NUM_L1_BANKS)) * fggn::BF_TILE;
    for (uint32_t t = 0; t < TG; ++t) {
        const uint64_t ya = fggn::next_addr<Y_DRAM>(y_addr, y_bank, y_boff);
        const uint64_t za = fggn::next_addr<Z_DRAM>(z_addr, z_bank, z_boff);
        if constexpr (ONE_READ) {
            noc_async_read(ya, lscr_y + t * STRIDE, 544);
            noc_async_read(za, lscr_z + t * STRIDE, 544);
        } else {
            noc_async_read(ya, lscr_y + t * STRIDE, 32);
            noc_async_read(ya + 512u, lscr_y + t * STRIDE + 64u, 32);
            noc_async_read(za, lscr_z + t * STRIDE, 32);
            noc_async_read(za + 512u, lscr_z + t * STRIDE + 64u, 32);
        }
    }

    // Fill ones tile and zero packed CBs while NOC reads are in flight.
    cb_reserve_back(cb_one, 1);
    tt_l1_ptr uint32_t* op = reinterpret_cast<tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) {
        op[i] = 0x3F803F80u;
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(cb_one, 1);

    const uint64_t zero_noc = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_py, NP);
    cb_reserve_back(cb_pz, NP);
    const uint32_t lpy = get_write_ptr(cb_py);
    const uint32_t lpz = get_write_ptr(cb_pz);
    fggn::zero_bytes(zero_noc, lpy, NP * fggn::BF_TILE);
    fggn::zero_bytes(zero_noc, lpz, NP * fggn::BF_TILE);

    noc_async_read_barrier();
    invalidate_l1_cache();

    fggn::scatter_rows<STRIDE, R_OFF>(lscr_y, lpy, TG);
    fggn::scatter_rows<STRIDE, R_OFF>(lscr_z, lpz, TG);
    asm volatile("fence" ::: "memory");
    cb_push_back(cb_py, NP);
    cb_push_back(cb_pz, NP);
}
