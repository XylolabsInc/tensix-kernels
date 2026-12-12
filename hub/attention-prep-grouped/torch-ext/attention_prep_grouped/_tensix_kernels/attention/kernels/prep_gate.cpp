// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// The gate copy of attention_prep (prep.py), data movement only: output tiles c0 .. c1 - 1 of gate [1, 1, T, H D]. Tile
// c is part j = c % NT of head h = c / NT, whose source tile is column base + h * stride + j of the projection rows;
// its rows 0 .. T - 1 (the tokens) are copied into a zeroed tile, which is written whole.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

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
    for (uint32_t c = c0; c < c1; c++) {
        const uint32_t h = c / NT, j = c % NT;
        noc_async_read_page(base + h * stride + j, s_acc, scr);
        for (uint32_t off = 0; off < TB; off += MEM_ZEROS_SIZE) {
            noc_async_read(z, out + off, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        // rows 0 .. T - 1 (T <= 4): the first T face rows of faces 0 and 1, 8 words a face row
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out);
        for (uint32_t k = 0; k < 8 * T; k++) {
            d[k] = s[k];
            d[128 + k] = s[128 + k];
        }
        asm volatile("fence" ::: "memory");
        noc_async_write_page(c, g_acc, out);
        noc_async_write_barrier();
    }
}
