// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of gated_join (prep.py): output tiles c0 .. c1 - 1 of y [1, 1, T, H D]. Tile c covers columns 32 c .. 32 c + 31,
// part j = c % NT of head h = c / NT; its row t is row h % 32 of tile j in batch slot t of o [1, T, H, D] (slot t, tile
// row h / 32). Per tile, into cb_o: the T rows moved into a zeroed tile (rows T .. 31 stay zero); then into cb_g, by
// MODE: 1 (vector) the gate's tile off + c, its rows 0 .. T - 1 in a zeroed tile; 2 (scalar) head h's value (column
// 32 off + h of row t) across all 32 columns of row t; 0 no gate.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_o = 0, cb_g = 1, cb_scr = 8;
constexpr uint32_t TB = 2048;

inline uint32_t row_word(uint32_t r) { return ((r >> 4) << 8) | ((r & 15) << 3); }

FORCE_INLINE void move_row(uint32_t from, uint32_t r, uint32_t to, uint32_t q) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from) + row_word(r);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to) + row_word(q);
    uint32_t v[16];
#pragma GCC unroll 8
    for (uint32_t k = 0; k < 8; k++) {
        v[k] = s[k];
        v[8 + k] = s[128 + k];
    }
#pragma GCC unroll 8
    for (uint32_t k = 0; k < 8; k++) {
        d[k] = v[k];
        d[128 + k] = v[8 + k];
    }
}

void zero_tile(uint32_t addr) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < TB; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

void kernel_main() {
    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr auto g_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t c0 = get_arg_val<uint32_t>(2);
    const uint32_t c1 = get_arg_val<uint32_t>(3);
    const uint32_t NT = get_arg_val<uint32_t>(4);
    const uint32_t T = get_arg_val<uint32_t>(5);
    const uint32_t HR = get_arg_val<uint32_t>(6);  // tile rows of heads a slot
    const uint32_t mode = get_arg_val<uint32_t>(7);
    const uint32_t off = get_arg_val<uint32_t>(8);
    const auto o_acc = TensorAccessor(o_args, o_addr, TB);
    const auto g_acc = TensorAccessor(g_args, g_addr, TB);
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t g_span = (T <= 4) ? 640u : TB;
    for (uint32_t c = c0; c < c1; c++) {
        const uint32_t h = c / NT, j = c % NT;
        cb_reserve_back(cb_o, 1);
        const uint32_t ot = get_write_ptr(cb_o);
        zero_tile(ot);
        for (uint32_t t = 0; t < T; t++) {
            noc_async_read_page((t * HR + h / 32) * NT + j, o_acc, scr + t * TB);
        }
        const bool overlap_g = (mode != 0 && T <= 3);
        uint32_t gt = 0;
        const uint32_t g_scr = overlap_g ? (scr + 3 * TB) : scr;
        if (overlap_g) {
            cb_reserve_back(cb_g, 1);
            gt = get_write_ptr(cb_g);
            zero_tile(gt);
            noc_async_read(g_acc.get_noc_addr(mode == 1 ? off + c : off + h / 32, 0), g_scr, g_span);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t t = 0; t < T; t++) {
            move_row(scr + t * TB, h % 32, ot, t);
        }
        asm volatile("fence" ::: "memory");
        if (T != 0u) {
            TK_CB_STORE_DONE(ot + row_word(T - 1u) * 4u + 540u);
        }
        cb_push_back(cb_o, 1);
        if (mode == 0) {
            continue;
        }
        if (!overlap_g) {
            cb_reserve_back(cb_g, 1);
            gt = get_write_ptr(cb_g);
            zero_tile(gt);
            noc_async_read(g_acc.get_noc_addr(mode == 1 ? off + c : off + h / 32, 0), g_scr, g_span);
            noc_async_read_barrier();
            invalidate_l1_cache();
        }
        volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g_scr);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gt);
        if (mode == 1) {
            for (uint32_t k = 0; k < 8 * T; k++) {  // rows 0 .. T - 1 of faces 0 and 1
                d[k] = s[k];
                d[128 + k] = s[128 + k];
            }
        } else {
            const uint32_t col = h % 32;
            volatile tt_l1_ptr uint16_t* s16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(g_scr);
            for (uint32_t t = 0; t < T; t++) {
                const uint32_t v = s16[2 * row_word(t) + (col >= 16 ? 256 : 0) + (col & 15)];
                const uint32_t w = v | (v << 16);
                for (uint32_t k = 0; k < 8; k++) {
                    d[row_word(t) + k] = w;
                    d[row_word(t) + 128 + k] = w;
                }
            }
        }
        asm volatile("fence" ::: "memory");
        if (T != 0u) {
            TK_CB_STORE_DONE(gt + (mode == 1u ? 512u + (8u * T - 1u) * 4u : row_word(T - 1u) * 4u + 540u));
        }
        cb_push_back(cb_g, 1);
    }
}
