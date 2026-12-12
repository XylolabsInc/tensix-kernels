// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Reader of dense_reader/fast_rmsnorm.py (gated_group_rmsnorm): single-row decode gated group
// RMSNorm over [1, 1, 1, K] BF16 TILE inputs y, z, and gamma weight w, split across G independent
// cores (one group of TG tiles per core, zero inter-core communication).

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

inline void scatter_rows(uint32_t lscr, uint32_t lp, uint32_t tg) {
    for (uint32_t t = 0; t < tg; ++t) {
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
        volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lscr + t * 128u);
        volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lscr + t * 128u + 64u);
        volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + off_l);
        volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + off_r);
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
    constexpr auto y_args = TensorAccessorArgs<2>();
    constexpr auto z_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<z_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_py = 0, cb_pz = 1, cb_pw = 2, cb_scr = 3, cb_one = 4;

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t z_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t base_t = get_arg_val<uint32_t>(a++);

    cb_reserve_back(cb_one, 1);
    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) {
        op[i] = 0x3F803F80u;
    }
    cb_push_back(cb_one, 1);

    const uint64_t zero_noc = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_py, NP);
    cb_reserve_back(cb_pz, NP);
    cb_reserve_back(cb_pw, NP);
    const uint32_t lpy = get_write_ptr(cb_py);
    const uint32_t lpz = get_write_ptr(cb_pz);
    const uint32_t lpw = get_write_ptr(cb_pw);
    fggn::zero_bytes(zero_noc, lpy, NP * fggn::BF_TILE);
    fggn::zero_bytes(zero_noc, lpz, NP * fggn::BF_TILE);
    fggn::zero_bytes(zero_noc, lpw, NP * fggn::BF_TILE);

    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr_y = get_write_ptr(cb_scr);
    const uint32_t lscr_z = lscr_y + TG * 128u;
    const uint32_t lscr_w = lscr_z + TG * 128u;

    const auto y_acc = TensorAccessor(y_args, y_addr, fggn::BF_TILE);
    const auto z_acc = TensorAccessor(z_args, z_addr, fggn::BF_TILE);
    const auto w_acc = TensorAccessor(w_args, w_addr, fggn::BF_TILE);
    for (uint32_t t = 0; t < TG; ++t) {
        const uint32_t idx = base_t + t;
        const uint64_t ya = y_acc.get_noc_addr(idx);
        noc_async_read(ya, lscr_y + t * 128u, 32);
        noc_async_read(ya + 512u, lscr_y + t * 128u + 64u, 32);
        const uint64_t za = z_acc.get_noc_addr(idx);
        noc_async_read(za, lscr_z + t * 128u, 32);
        noc_async_read(za + 512u, lscr_z + t * 128u + 64u, 32);
        const uint64_t wa = w_acc.get_noc_addr(idx);
        noc_async_read(wa, lscr_w + t * 128u, 32);
        noc_async_read(wa + 512u, lscr_w + t * 128u + 64u, 32);
    }
    noc_async_read_barrier();

    fggn::scatter_rows(lscr_y, lpy, TG);
    fggn::scatter_rows(lscr_z, lpz, TG);
    fggn::scatter_rows(lscr_w, lpw, TG);
    cb_push_back(cb_py, NP);
    cb_push_back(cb_pz, NP);
    cb_push_back(cb_pw, NP);
}
