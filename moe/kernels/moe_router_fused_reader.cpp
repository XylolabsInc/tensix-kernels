// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader for moe_router_fused (router_fused.py): loads this core's nk tiles of x [1, 1, 1, H] (DRAM or L1 via
// TensorAccessor) into cb_x and streams even subblocks (sb % 2 == 0) of the Split-K DRAM-sharded router weight
// into cb_w0 on NOC 1.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_x = 0, cb_w0 = 1;
constexpr uint32_t TB = 2048;  // BF16 tile bytes

void kernel_main() {
    constexpr uint32_t NS = get_compile_time_arg_val(0);
    constexpr uint32_t SBW = get_compile_time_arg_val(1);
    constexpr uint32_t DEPTH0 = get_compile_time_arg_val(2);  // even-subblock buffer depth (>= 1)
    constexpr auto x_args = TensorAccessorArgs<3>();

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t k0 = get_arg_val<uint32_t>(a++);
    const uint32_t nk = get_arg_val<uint32_t>(a++);
    const uint32_t w_tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    if (nk == 0) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, x_addr, TB);
    const uint32_t sb_tiles = nk * SBW;
    const uint32_t sb_bytes = sb_tiles * TB;
    const uint32_t n_even = (NS + 1) / 2;
    const uint32_t init_even = n_even < DEPTH0 ? n_even : DEPTH0;

    // Burst-issue x and the initial batch of even weight subblocks at t = 0.
    cb_reserve_back(cb_x, nk);
    const uint32_t lx = get_write_ptr(cb_x);
    for (uint32_t k = 0; k < nk; ++k) {
        noc_async_read_page(k0 + k, x_acc, lx + k * TB);
    }

    if (init_even > 0) {
        cb_reserve_back(cb_w0, init_even * sb_tiles);
        const uint32_t wbase = get_write_ptr(cb_w0);
        for (uint32_t e = 0; e < init_even; ++e) {
            const uint32_t sb = 2 * e;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, w_addr + (w_tile0 + sb * sb_tiles) * TB),
                wbase + e * sb_bytes,
                sb_bytes,
                noc_index,
                vc);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, nk);
    if (init_even > 0) {
        cb_push_back(cb_w0, init_even * sb_tiles);
    }

    // Stream remaining even subblocks (if NS > 2 * DEPTH0).
    for (uint32_t e = init_even; e < n_even; ++e) {
        const uint32_t sb = 2 * e;
        cb_reserve_back(cb_w0, sb_tiles);
        const uint32_t dst = get_write_ptr(cb_w0);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(bank, w_addr + (w_tile0 + sb * sb_tiles) * TB),
            dst,
            sb_bytes,
            noc_index,
            vc);
        noc_async_read_barrier();
        cb_push_back(cb_w0, sb_tiles);
    }
}
