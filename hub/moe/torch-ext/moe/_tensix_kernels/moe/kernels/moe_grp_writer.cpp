// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of moe_grouped.experts (moe_grp_compute.cpp; moe_grouped.py): the scatter. Per sub-unit of this core (as
// moe_grp_reader.cpp takes them) the unit's MB x 32 entries of inv; per down block (moe_grp.h's walk: a slice's
// columns c .. c + w - 1, H column tiles col .. col + w - 1) the MB x w float32 tiles of c_16; for each gathered row
// with inv = r x 256 + s (not 0xFFFFFFFF, padding), its 32 values of each tile go to row r of yt [1, 1, S, Q x H]
// (Q = KS x NH), partial q = s x NH + j, column tile q x HT + col + t: two 64-byte face-row pieces a tile.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "moe_grp.h"

constexpr uint32_t cb_out = 16, cb_scr = 10;

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr uint32_t Q = get_compile_time_arg_val(1);  // partials a row: KS x NH
    constexpr uint32_t BANKS = get_compile_time_arg_val(2);
    constexpr uint32_t CPB = get_compile_time_arg_val(3);
    constexpr uint32_t MB = get_compile_time_arg_val(4);
    constexpr uint32_t SBD = get_compile_time_arg_val(5);
    constexpr uint32_t NH = get_compile_time_arg_val(6);
    constexpr bool ROT = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t C = get_compile_time_arg_val(8);
    constexpr uint32_t UMAX = get_compile_time_arg_val(9);
    constexpr uint32_t NMAX = get_compile_time_arg_val(10);
    constexpr auto u_args = TensorAccessorArgs<11>();
    constexpr auto v_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr uint32_t UBYTES = (UMAX + 1) * 4;
    constexpr uint32_t OFF_V = (UBYTES + 63) / 64 * 64;

    uint32_t i = 0;
    const uint32_t u_addr = get_arg_val<uint32_t>(i++);
    const uint32_t v_addr = get_arg_val<uint32_t>(i++);
    const uint32_t y_addr = get_arg_val<uint32_t>(i++);
    const uint32_t core = get_arg_val<uint32_t>(i++);
    const uint32_t sl = i;  // the down slices, as the reader's

    const auto u_acc = TensorAccessor(u_args, u_addr, UBYTES);
    const auto v_acc = TensorAccessor(v_args, v_addr, NMAX * 4);
    const auto y_acc = TensorAccessor(y_args, y_addr, 4096);
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read(u_acc.get_noc_addr(0), scr, UBYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* units = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    volatile tt_l1_ptr uint32_t* inv = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_V);
    const uint32_t nsub = units[0] * NH;

    for (uint32_t v = core; v < nsub; v += C) {
        const uint32_t u = v / NH, j = v % NH;
        const uint32_t t0 = units[1 + u] & 0xFFFF;
        const uint32_t sb = grp::start_bank<BANKS, ROT>(v);
        noc_async_read(v_acc.get_noc_addr(0, t0 * 128), scr + OFF_V, MB * 128);
        noc_async_read_barrier();
        for (uint32_t si = 0; si < BANKS * CPB; ++si) {
            const uint32_t s = (sb * CPB + si) % (BANKS * CPB);
            const uint32_t col = get_arg_val<uint32_t>(sl + 3 * s);
            const uint32_t jc = get_arg_val<uint32_t>(sl + 3 * s + 1);
            for (uint32_t c = 0; c < jc; c += SBD) {
                const uint32_t w = grp::min_u(SBD, jc - c);
                cb_wait_front(cb_out, MB * SBD);
                const uint32_t rd = get_read_ptr(cb_out);
                for (uint32_t m = 0; m < MB; ++m) {
                    for (uint32_t q = 0; q < 32; ++q) {
                        const uint32_t iv = inv[m * 32 + q];
                        if (iv == 0xFFFFFFFFu) {
                            continue;
                        }
                        const uint32_t r = iv >> 8, slot = iv & 0xFF;
                        const uint32_t part = slot * NH + j;
                        const uint32_t rr = r & 31;
                        const uint32_t so = (((q >> 4) << 9) + ((q & 15) << 4)) * 4;  // (q, 0) in bytes
                        const uint32_t dof = (((rr >> 4) << 9) + ((rr & 15) << 4)) * 4;
                        const uint32_t page0 = (r >> 5) * Q * HT + part * HT + col + c;
                        for (uint32_t t = 0; t < w; ++t) {
                            const uint32_t src = rd + (m * w + t) * 4096 + so;
                            const uint64_t dst = y_acc.get_noc_addr(page0 + t, dof);
                            noc_async_write(src, dst, 64);
                            noc_async_write(src + 1024, dst + 1024, 64);
                        }
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, MB * SBD);
            }
        }
    }
}
