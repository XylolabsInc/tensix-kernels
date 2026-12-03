// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Writer of attention_prep (prep.py), one head group of one token: each own tile (cb_out from the compute, or cb_x
// itself for a pure copy) to its page of the output, page0 + its tile column, rows r0 .. r1 - 1 (the whole page when
// they are all 32 rows, else the rows' face pieces: other groups own the other rows). With CACHE (k or v of a one-token
// call), the rows go into a bf16 KV cache instead: the position p is read from the int32 tensor `pos` on the device (a
// negative p writes nothing; RING n: p mod n), the head's cache tile at p (unpaged [1, G, S, D]; paged [blocks, G, BS,
// D] through the page table) is read whole, its row p % 32 replaced by the head's row and written back.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_x = 0, cb_wscr = 9, cb_out = 16;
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

// Rows q0 .. q1 - 1 of the bf16 tile at l1 into the same rows of page `page`: per face row band, its left and right
// face pieces (32 bytes a row).
template <typename Acc>
FORCE_INLINE void write_rows(const Acc& acc, uint32_t page, uint32_t l1, uint32_t q0, uint32_t q1) {
    for (uint32_t a = q0; a < q1;) {
        const uint32_t b = (a < 16 && q1 > 16) ? 16 : q1;  // a band inside one pair of faces
        const uint32_t off = 4 * row_word(a);
        const uint32_t len = (b - a) * 32;
        noc_async_write(l1 + off, acc.get_noc_addr(page, off), len);
        noc_async_write(l1 + off + 512, acc.get_noc_addr(page, off + 512), len);
        a = b;
    }
}

// One 4-byte element of page `page` read into L1 near `l1` (at the source's offset modulo 64, so the NoC moves it as
// it is); returns its value.
template <typename Acc>
FORCE_INLINE uint32_t read_word(const Acc& acc, uint32_t page, uint32_t offset, uint32_t l1, uint32_t bytes) {
    const uint64_t src = acc.get_noc_addr(page, 0);
    const uint32_t at = l1 + ((static_cast<uint32_t>(src) - l1) & 63);
    noc_async_read(src, at, bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(at + offset)[0];
}

void kernel_main() {
    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    uint32_t a = 0;
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
    const uint32_t page0 = get_arg_val<uint32_t>(a++);  // the output page of tile column 0 of this group's tile row
    const uint32_t r0 = get_arg_val<uint32_t>(a++);
    const uint32_t r1 = get_arg_val<uint32_t>(a++);
    const uint32_t NT = get_arg_val<uint32_t>(a++);
    const uint32_t RT = get_arg_val<uint32_t>(a++);
    const uint32_t pa = get_arg_val<uint32_t>(a++);
    const uint32_t pb = get_arg_val<uint32_t>(a++);
    const uint32_t sa = get_arg_val<uint32_t>(a++);
    const uint32_t sb = get_arg_val<uint32_t>(a++);
    const uint32_t copy = get_arg_val<uint32_t>(a++);  // a pure copy: the staging set (cb_x) is the output
    const uint32_t cache = get_arg_val<uint32_t>(a++);
    const uint32_t k_addr = get_arg_val<uint32_t>(a++);
    const uint32_t p_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t_addr = get_arg_val<uint32_t>(a++);
    const uint32_t paged = get_arg_val<uint32_t>(a++);
    const uint32_t G = get_arg_val<uint32_t>(a++);      // the cache's heads
    const uint32_t BR = get_arg_val<uint32_t>(a++);     // the cache's tile rows a head (S / 32, or BS / 32 paged)
    const uint32_t ring = get_arg_val<uint32_t>(a++);   // 0: none
    const uint32_t h0 = get_arg_val<uint32_t>(a++);     // the group's first head (row r0)
    const uint32_t nh = get_arg_val<uint32_t>(a++);     // its heads
    const uint32_t t_bytes = get_arg_val<uint32_t>(a++);  // the page table's page
    const uint32_t t_n = get_arg_val<uint32_t>(a++);      // its entries

    const uint32_t np = pb - pa;
    const uint32_t m = 2 * np + (sb - sa);
    auto tile_of = [&](uint32_t i) -> uint32_t {
        return i < np ? pa + i : (i < 2 * np ? pa + RT / 2 + (i - np) : sa + (i - 2 * np));
    };
    const uint32_t cb = copy ? cb_x : cb_out;
    const uint32_t n = copy ? NT : m;
    cb_wait_front(cb, n);
    const uint32_t rd = get_read_ptr(cb);
    auto l1_of = [&](uint32_t i) -> uint32_t { return rd + (copy ? tile_of(i) : i) * TB; };

    if (!cache) {
        const auto o_acc = TensorAccessor(o_args, o_addr, TB);
        for (uint32_t i = 0; i < m; i++) {
            if (r0 == 0 && r1 == 32) {
                noc_async_write_page(page0 + tile_of(i), o_acc, l1_of(i));
            } else {
                write_rows(o_acc, page0 + tile_of(i), l1_of(i), r0, r1);
            }
        }
        noc_async_write_barrier();
    } else {
        const uint32_t scr = get_write_ptr(cb_wscr);  // a cache tile, then the position and the page table
        const uint32_t sw = scr + TB;
        const auto p_acc = TensorAccessor(p_args, p_addr, 4);
        const int32_t pos = static_cast<int32_t>(read_word(p_acc, 0, 0, sw, 4));
        if (pos >= 0) {
            const uint32_t p = ring ? static_cast<uint32_t>(pos) % ring : static_cast<uint32_t>(pos);
            uint32_t blk = 0, prow = p;  // the block and the row in it
            bool ok = true;
            if (paged) {
                const uint32_t bs = 32 * BR;
                const uint32_t e = p / bs;
                if (e < t_n) {
                    const auto t_acc = TensorAccessor(t_args, t_addr, t_bytes);
                    blk = read_word(t_acc, 0, 4 * e, sw + 128, t_bytes);
                    prow = p % bs;
                } else {
                    ok = false;
                }
            } else if (p >= 32 * BR) {
                ok = false;  // past the cache: nothing written
            }
            const auto k_acc = TensorAccessor(k_args, k_addr, TB);
            for (uint32_t j = 0; ok && j < nh; j++) {
                const uint32_t head = h0 + j;
                for (uint32_t i = 0; i < m; i++) {
                    const uint32_t page = ((blk * G + head) * BR + prow / 32) * NT + tile_of(i);
                    noc_async_read_page(page, k_acc, scr);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    move_row(l1_of(i), r0 + j, scr, prow % 32);
                    asm volatile("fence" ::: "memory");
                    noc_async_write_page(page, k_acc, scr);
                    noc_async_write_barrier();
                }
            }
        }
    }
    cb_pop_front(cb, n);
}
