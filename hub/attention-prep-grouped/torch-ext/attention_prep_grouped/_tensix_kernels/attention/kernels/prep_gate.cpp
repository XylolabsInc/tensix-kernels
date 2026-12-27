// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// The gate copy of attention_prep (prep.py), data movement only: output tiles c0 .. c1 - 1 of gate [1, 1, T, H D]. Tile
// c is part j = c % NT of head h = c / NT, whose source tile is column base + h * stride + j of the projection rows;
// its rows 0 .. T - 1 (the tokens) are copied into a zeroed tile, which is written whole.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_x = 0, cb_scr = 8;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    const uint32_t s_addr = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t stride = get_arg_val<uint32_t>(2);
    const uint32_t NT = get_arg_val<uint32_t>(3);
    const uint32_t T = get_arg_val<uint32_t>(4);
    const uint32_t c0 = get_arg_val<uint32_t>(5);
    const uint32_t c1 = get_arg_val<uint32_t>(6);
    const uint32_t g_addr = get_arg_val<uint32_t>(7);
    const auto s_acc = TensorAccessor(s_args, s_addr, TB);
    const auto g_acc = TensorAccessor(g_args, g_addr, TB);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t out = get_write_ptr(cb_x);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    const uint32_t total = (c1 > c0) ? (c1 - c0) : 0u;
    const uint32_t batch_cap = (total < NT) ? total : NT;
    for (uint32_t off = 0; off < batch_cap * TB; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, out + off, MEM_ZEROS_SIZE);
    }
    for (uint32_t c = c0; c < c1; c += NT) {
        const uint32_t n = (c1 - c < NT) ? (c1 - c) : NT;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t ci = c + i;
            const uint32_t h = ci / NT, j = ci % NT;
            noc_async_read(s_acc.get_noc_addr(base + h * stride + j, 0), scr + i * TB, 640u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (c > c0) {
            noc_async_writes_flushed();
        }
        // rows 0 .. T - 1 (T <= 4): the first T face rows of faces 0 and 1, 8 words a face row
        for (uint32_t i = 0; i < n; i++) {
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + i * TB);
            volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out + i * TB);
            for (uint32_t k = 0; k < 8 * T; k++) {
                d[k] = s[k];
                d[128 + k] = s[128 + k];
            }
        }
        if (T != 0) {
            tk::store_done(out + (n - 1u) * TB + 512u + (8u * T - 1u) * 4u);
        }
        for (uint32_t i = 0; i < n; i++) {
            noc_async_write_page(c + i, g_acc, out + i * TB);
        }
    }
    noc_async_write_barrier();
}
