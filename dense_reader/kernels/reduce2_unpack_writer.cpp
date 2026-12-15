// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer (NOC1) of dense_reader/fast_rmsnorm.py::reduce2_unpack.
// Reads rank-1 dense-packed y1 rows directly into cb_y1 on NOC1, then writes
// computed output tiles directly from cb_out into L1 interleaved [1, 1, 1, K].

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);
    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t cb_y1 = 1, cb_out = 16;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0     = get_arg_val<uint32_t>(2);
    const uint32_t n_own  = get_arg_val<uint32_t>(3);

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_y1, n_own);
    const uint32_t base = get_write_ptr(cb_y1);

    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t dst = base + i * BF_TILE;
        noc_async_read(z, dst + 32u, 480u);
        noc_async_read(z, dst + 544u, 480u);
        noc_async_read(z, dst + 1024u, 1024u);

        const uint32_t t = t0 + i;
        const uint32_t pt = NP + (t >> 5);
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint64_t a = get_noc_addr_from_bank_id<false>(
            pt % NUM_L1_BANKS, y_addr + (pt / NUM_L1_BANKS) * BF_TILE);
        noc_async_read(a + fl * 512u + fr * 32u, dst, 32u);
        noc_async_read(a + (fl + 1u) * 512u + fr * 32u, dst + 512u, 32u);
    }

    noc_async_read_barrier();
    cb_push_back(cb_y1, n_own);

    cb_wait_front(cb_out, n_own);
    const uint32_t rd = get_read_ptr(cb_out);
    uint32_t bank = t0 % NUM_L1_BANKS;
    uint32_t boff = (t0 / NUM_L1_BANKS) * BF_TILE;
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint64_t oa = get_noc_addr_from_bank_id<false>(bank, o_addr + boff);
        if (++bank == NUM_L1_BANKS) {
            bank = 0;
            boff += BF_TILE;
        }
        noc_async_write(rd + i * BF_TILE, oa, BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, n_own);
}
