// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// The plan of moe_grouped.plan (moe_grouped.py) on one core, integer arithmetic only: the S x KS (row, slot) pairs of
// ids [1, 1, S, KS] (uint16 TILE) and w (bf16 TILE) grouped by expert in increasing expert id and, within an expert,
// in increasing row order (each row's slots in order). Expert e with n_e pairs takes MB x ceil(ceil(n_e / 32) / MB)
// row tiles of 32 gathered rows from a running tile offset, cut into units of MB tiles. Written whole:
// - units [1, UMAX + 1] uint32: word 0 the unit count U, word 1 + u: e x 65536 + t0 (expert, first row tile), 0 past U;
// - gidx [1, NMAX] uint32: the source row of each gathered row, 0 for padding;
// - coef [1, NMAX] bf16: w's raw bits for each gathered row, 0 for padding;
// - inv [1, NMAX] uint32: r x 256 + s for each gathered row, 0xFFFFFFFF for padding;
// - dst [1, 1, S, KS] uint16 TILE: the gathered row of each pair (0 for an id at or past E, and past KS).
// An id at or past E is left out of the plan. Scratch (cb 0): the ids, w and dst tiles, gidx, coef, inv, the units
// and two words an expert (pair count, next free row).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"
#include "moe8_rows.h"

constexpr uint32_t cb_scr = 0;

void kernel_main() {
    constexpr uint32_t S = get_compile_time_arg_val(0);
    constexpr uint32_t KS = get_compile_time_arg_val(1);
    constexpr uint32_t E = get_compile_time_arg_val(2);
    constexpr uint32_t MB = get_compile_time_arg_val(3);
    constexpr uint32_t UMAX = get_compile_time_arg_val(4);
    constexpr uint32_t NMAX = get_compile_time_arg_val(5);
    constexpr auto i_args = TensorAccessorArgs<6>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto u_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    static_assert(S % 32 == 0 && KS >= 1 && KS <= 32 && NMAX <= 65536, "moe_grouped plan: sizes");
    constexpr uint32_t ST = S / 32;
    constexpr uint32_t UBYTES = (UMAX + 1) * 4;
    // scratch offsets (16-byte aligned)
    constexpr uint32_t OFF_W = ST * 2048, OFF_D = 2 * ST * 2048, OFF_G = 3 * ST * 2048;
    constexpr uint32_t OFF_C = OFF_G + NMAX * 4;
    constexpr uint32_t OFF_V = OFF_C + (NMAX * 2 + 15) / 16 * 16;
    constexpr uint32_t OFF_U = OFF_V + NMAX * 4;
    constexpr uint32_t OFF_N = OFF_U + (UBYTES + 15) / 16 * 16;

    const uint32_t i_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t u_addr = get_arg_val<uint32_t>(2);
    const uint32_t g_addr = get_arg_val<uint32_t>(3);
    const uint32_t c_addr = get_arg_val<uint32_t>(4);
    const uint32_t v_addr = get_arg_val<uint32_t>(5);
    const uint32_t d_addr = get_arg_val<uint32_t>(6);
    const auto i_acc = TensorAccessor(i_args, i_addr, 2048);
    const auto w_acc = TensorAccessor(w_args, w_addr, 2048);
    const auto u_acc = TensorAccessor(u_args, u_addr, UBYTES);
    const auto g_acc = TensorAccessor(g_args, g_addr, NMAX * 4);
    const auto c_acc = TensorAccessor(c_args, c_addr, NMAX * 2);
    const auto v_acc = TensorAccessor(v_args, v_addr, NMAX * 4);
    const auto d_acc = TensorAccessor(d_args, d_addr, 2048);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    for (uint32_t t = 0; t < ST; ++t) {
        noc_async_read_page(t, i_acc, scr + t * 2048);
        noc_async_read_page(t, w_acc, scr + OFF_W + t * 2048);
    }
    volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_D);
    volatile tt_l1_ptr uint32_t* gidx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_G);
    volatile tt_l1_ptr uint16_t* coef = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_C);
    volatile tt_l1_ptr uint32_t* inv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_V);
    volatile tt_l1_ptr uint32_t* units = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_U);
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_N);
    volatile tt_l1_ptr uint32_t* next = cnt + E;
    for (uint32_t q = 0; q < ST * 1024; ++q) {
        dst[q] = 0;
    }
    for (uint32_t p = 0; p < NMAX; ++p) {
        gidx[p] = 0;
        coef[p] = 0;
        inv[p] = 0xFFFFFFFFu;
    }
    for (uint32_t q = 0; q <= UMAX; ++q) {
        units[q] = 0;
    }
    for (uint32_t e = 0; e < E; ++e) {
        cnt[e] = 0;
    }
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr);
    volatile tt_l1_ptr uint16_t* wts = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_W);

    // pairs per expert
    for (uint32_t r = 0; r < S; ++r) {
        const uint32_t base = (r >> 5) * 1024;
        for (uint32_t s = 0; s < KS; ++s) {
            const uint32_t e = ids[base + moe8r::tile_at(r & 31, s)];
            if (e < E) {
                cnt[e] = cnt[e] + 1;
            }
        }
    }
    // each expert's first gathered row and its units
    uint32_t tiles = 0, u = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const uint32_t te = ((cnt[e] + 31) / 32 + MB - 1) / MB * MB;
        next[e] = tiles * 32;
        for (uint32_t t0 = tiles; t0 < tiles + te; t0 += MB) {
            units[1 + u] = (e << 16) | t0;
            ++u;
        }
        tiles += te;
    }
    units[0] = u;
    uint32_t last_word = scr + OFF_U;
    // rows in order, then slots: each pair at its expert's next free gathered row
    for (uint32_t r = 0; r < S; ++r) {
        const uint32_t base = (r >> 5) * 1024;
        for (uint32_t s = 0; s < KS; ++s) {
            const uint32_t at = base + moe8r::tile_at(r & 31, s);
            const uint32_t e = ids[at];
            if (e >= E) {
                continue;
            }
            const uint32_t p = next[e];
            next[e] = p + 1;
            gidx[p] = r;
            coef[p] = wts[at];
            inv[p] = (r << 8) | s;
            dst[at] = static_cast<uint16_t>(p);
            last_word = scr + OFF_D + (at & ~1u) * 2u;
        }
    }
    tk::store_done(last_word);
    noc_async_write(scr + OFF_U, u_acc.get_noc_addr(0), UBYTES);
    noc_async_write(scr + OFF_G, g_acc.get_noc_addr(0), NMAX * 4);
    noc_async_write(scr + OFF_C, c_acc.get_noc_addr(0), NMAX * 2);
    noc_async_write(scr + OFF_V, v_acc.get_noc_addr(0), NMAX * 4);
    for (uint32_t t = 0; t < ST; ++t) {
        noc_async_write_page(t, d_acc, scr + OFF_D + t * 2048);
    }
    noc_async_write_barrier();
}
