// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of attention_prep (prep.py), one head group of one token on this core: heads h0 .. h1 - 1 of one role (q, k or
// v), each a D-vector at source tile column base + h * stride (D / 32 tiles). The source row of token `tok` is row tok
// of those tiles. Per core:
// - cb_one (NORM): a tile of bf16 ones, the row sums' right operand;
// - cb_x: the staging set, NT tiles: head h's row in row h % 32 of tile c (c = 0 .. NT - 1), every other row zero.
//   Each source tile is read whole into L1 (cb_scr) and the row is moved by the RISC-V (a byte copy);
// - cb_w (NORM): per own tile, the weight row (or ones without a weight) in the group's rows, the other rows zero;
// - cb_cos, cb_sin (rotary tiles among the own tiles): the token's table row in the group's rows, the other rows zero.
// The own tiles (the column split's share) are the rotary pairs pa .. pb - 1 with their partners (u + RT / 2), then the
// single tiles sa .. sb - 1, in that order (prep_compute.cpp and prep_writer.cpp use the same order).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_cos = 2, cb_sin = 3, cb_one = 4, cb_scr = 8;
constexpr uint32_t TB = 2048;            // bytes of a bf16 tile
constexpr uint32_t ONES = 0x3f803f80u;   // two bf16 ones

// The first word of row r's left half in a bf16 tile (faces of 16 x 16; a face row is 8 words); the right half is
// 128 words further (the next face).
inline uint32_t row_word(uint32_t r) { return ((r >> 4) << 8) | ((r & 15) << 3); }

// Row r of the bf16 tile at `from` into row q of the bf16 tile at `to`.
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

// Row r of the tile at `from` into rows q0 .. q1 - 1 of the tile at `to`.
FORCE_INLINE void spread_row(uint32_t from, uint32_t r, uint32_t to, uint32_t q0, uint32_t q1) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from) + row_word(r);
    uint32_t v[16];
    for (uint32_t k = 0; k < 8; k++) {
        v[k] = s[k];
        v[8 + k] = s[128 + k];
    }
    for (uint32_t q = q0; q < q1; q++) {
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to) + row_word(q);
        for (uint32_t k = 0; k < 8; k++) {
            d[k] = v[k];
            d[128 + k] = v[8 + k];
        }
    }
}

// n bf16 tiles at addr zeroed by NoC reads of the core's zeros region (the caller waits on the read barrier).
void zero_tiles(uint32_t addr, uint32_t n) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < n * TB; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

void kernel_main() {
    constexpr auto s_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto n_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    uint32_t a = 0;
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t base = get_arg_val<uint32_t>(a++);    // source tile column of head 0's first tile
    const uint32_t stride = get_arg_val<uint32_t>(a++);  // tiles from one head to the next
    const uint32_t tok = get_arg_val<uint32_t>(a++);     // the token's row in the source tiles
    const uint32_t h0 = get_arg_val<uint32_t>(a++);
    const uint32_t h1 = get_arg_val<uint32_t>(a++);
    const uint32_t NT = get_arg_val<uint32_t>(a++);      // tiles a head (D / 32)
    const uint32_t RT = get_arg_val<uint32_t>(a++);      // rotary tiles (R / 32); 0: no rotation
    const uint32_t pa = get_arg_val<uint32_t>(a++);
    const uint32_t pb = get_arg_val<uint32_t>(a++);
    const uint32_t sa = get_arg_val<uint32_t>(a++);
    const uint32_t sb = get_arg_val<uint32_t>(a++);
    const uint32_t norm = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);  // 0: no weight (ones)
    const uint32_t c_addr = get_arg_val<uint32_t>(a++);
    const uint32_t n_addr = get_arg_val<uint32_t>(a++);

    const auto s_acc = TensorAccessor(s_args, s_addr, TB);
    const uint32_t np = pb - pa;
    const uint32_t m = 2 * np + (sb - sa);
    auto tile_of = [&](uint32_t i) -> uint32_t {
        return i < np ? pa + i : (i < 2 * np ? pa + RT / 2 + (i - np) : sa + (i - 2 * np));
    };
    const uint32_t r0 = h0 % 32, r1 = r0 + (h1 - h0);  // the group's rows
    const uint32_t scr = get_write_ptr(cb_scr);
    // Rows 0..3 of a bf16 tile lie in bytes [0, 640) (face 0 rows 0..3 and face 1 rows 0..3; 64 B aligned).
    const uint32_t tok_span = (tok < 4) ? 640u : TB;

    // the staging set: every head's row of every tile
    cb_reserve_back(cb_x, NT);
    const uint32_t x = get_write_ptr(cb_x);
    zero_tiles(x, NT);
    bool one_done = false;
    for (uint32_t h = h0; h < h1; h++) {
        for (uint32_t c = 0; c < NT; c++) {
            noc_async_read(s_acc.get_noc_addr(base + h * stride + c, 0), scr + c * TB, tok_span);
        }
        if (norm && !one_done) {
            cb_reserve_back(cb_one, 1);
            volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
            for (uint32_t k = 0; k < TB / 4; k++) {
                o[k] = ONES;
            }
            asm volatile("fence" ::: "memory");
            TK_CB_STORE_DONE(o + TB / 4u - 1u);
            cb_push_back(cb_one, 1);
            one_done = true;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t c = 0; c < NT; c++) {
            move_row(scr + c * TB, tok, x + c * TB, h % 32);
        }
    }
    if (norm && !one_done) {
        cb_reserve_back(cb_one, 1);
        volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
        for (uint32_t k = 0; k < TB / 4; k++) {
            o[k] = ONES;
        }
        asm volatile("fence" ::: "memory");
        TK_CB_STORE_DONE(o + TB / 4u - 1u);
        cb_push_back(cb_one, 1);
    }
    noc_async_read_barrier();  // the zeros, when the group is empty of reads
    asm volatile("fence" ::: "memory");
    if (h0 < h1 && NT != 0u) {
        TK_CB_STORE_DONE(x + (NT - 1u) * TB + row_word((h1 - 1u) % 32u) * 4u + 540u);
    }
    cb_push_back(cb_x, NT);

    if (norm) {
        // the weight's row 0 (or ones) in the group's rows of each own tile
        cb_reserve_back(cb_w, m);
        const uint32_t w = get_write_ptr(cb_w);
        zero_tiles(w, m);
        if (w_addr) {
            const auto w_acc = TensorAccessor(w_args, w_addr, TB);
            for (uint32_t i = 0; i < m; i++) {
                noc_async_read(w_acc.get_noc_addr(tile_of(i), 0), scr + i * TB, 576u);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < m; i++) {
            if (w_addr) {
                spread_row(scr + i * TB, 0, w + i * TB, r0, r1);
            } else {
                for (uint32_t q = r0; q < r1; q++) {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w + i * TB) + row_word(q);
                    for (uint32_t k = 0; k < 8; k++) {
                        d[k] = ONES;
                        d[128 + k] = ONES;
                    }
                }
            }
        }
        asm volatile("fence" ::: "memory");
        if (m != 0u && r0 < r1) {
            TK_CB_STORE_DONE(w + (m - 1u) * TB + row_word(r1 - 1u) * 4u + 540u);
        }
        cb_push_back(cb_w, m);
    }

    if (RT && np) {
        // the token's cos and sin rows in the group's rows of each own rotary tile
        const auto c_acc = TensorAccessor(c_args, c_addr, TB);
        const auto n_acc = TensorAccessor(n_args, n_addr, TB);
        for (uint32_t k = 0; k < 2; k++) {
            const uint32_t cb = k ? cb_sin : cb_cos;
            cb_reserve_back(cb, 2 * np);
            const uint32_t t = get_write_ptr(cb);
            zero_tiles(t, 2 * np);
            for (uint32_t i = 0; i < 2 * np; i++) {
                if (k) {
                    noc_async_read(n_acc.get_noc_addr(tile_of(i), 0), scr + i * TB, tok_span);
                } else {
                    noc_async_read(c_acc.get_noc_addr(tile_of(i), 0), scr + i * TB, tok_span);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t i = 0; i < 2 * np; i++) {
                spread_row(scr + i * TB, tok, t + i * TB, r0, r1);
            }
            asm volatile("fence" ::: "memory");
            if (r0 < r1) {
                TK_CB_STORE_DONE(t + (2u * np - 1u) * TB + row_word(r1 - 1u) * 4u + 540u);
            }
            cb_push_back(cb, 2 * np);
        }
    }
}
