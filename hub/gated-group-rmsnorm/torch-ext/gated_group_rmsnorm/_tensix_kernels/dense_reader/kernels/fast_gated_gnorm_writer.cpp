// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Writer of dense_reader/fast_rmsnorm.py (gated_group_rmsnorm): unpacks rows 0..TG-1 from NP
// packed BF16 tiles into row 0 of TG output tiles (rows 1..31 zeroed) and writes pages base_t..base_t+TG-1.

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

}  // namespace fggn_w

void kernel_main() {
    constexpr uint32_t TG = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr auto out_args = TensorAccessorArgs<2>();

    constexpr uint32_t cb_out = 16, cb_wscr = 17;

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t base_t = get_arg_val<uint32_t>(1);

    cb_reserve_back(cb_wscr, 1);
    const uint32_t lscr = get_write_ptr(cb_wscr);
    const uint64_t zero_noc = get_noc_addr(MEM_ZEROS_BASE);
    fggn_w::zero_bytes(zero_noc, lscr, TG * fggn_w::BF_TILE);
    noc_async_read_barrier();

    cb_wait_front(cb_out, NP);
    const uint32_t lp = get_read_ptr(cb_out);
    const auto out_acc = TensorAccessor(out_args, out_addr, fggn_w::BF_TILE);

    for (uint32_t t = 0; t < TG; ++t) {
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t off_l = pt * fggn_w::BF_TILE + fl * 512u + fr * 32u;
        const uint32_t off_r = pt * fggn_w::BF_TILE + (fl + 1u) * 512u + fr * 32u;
        volatile tt_l1_ptr uint32_t* sl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + off_l);
        volatile tt_l1_ptr uint32_t* sr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lp + off_r);
        const uint32_t dst_tile = lscr + t * fggn_w::BF_TILE;
        volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
        volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile + 512u);
#pragma GCC unroll 8
        for (uint32_t q = 0; q < 8; ++q) {
            dl[q] = sl[q];
            dr[q] = sr[q];
        }
        noc_async_write_page(base_t + t, out_acc, dst_tile);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, NP);
}
