// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of moe_grouped.experts (moe_grp_compute.cpp; moe_grouped.py). Sub-unit v = u x NH + j (unit u of the plan,
// part j of the I split, moe_grp.h) runs on core v mod C; this core reads the unit count U from `units` and takes
// v = core, core + C, ... below U x NH. Per sub-unit, in the order the compute takes them:
// - c_3: [e, j, v] (the compute's walk) after the core's sub-unit count (first page);
// - c_0: the unit's MB row tiles of xg (all of H), tile (t0 + m) x KT + k;
// - c_2: MB coefficient tiles, row q of tile m holding coef[(t0 + m) x 32 + q] in all 32 columns (bf16 bits);
// - gate/up: per block of moe_grp.h's walk (bank b, its tiles c0 .. c0 + w - 1), with BIAS first the block's bias
//   tiles (c_5, the bias in every row), then chunks of KW K rows x w tiles from the expert's block in bank b (the
//   pack's layout: KT x cnt tiles row after row, or its column groups of GW tiles);
// - down: per block (a down slice of bank b, its columns c .. c + w - 1), chunks of up to KWD of part j's I rows x w
//   tiles from the expert's down block in bank b.
// Weight chunks go through a ring of NSLOT slots of SLOT tiles each in c_1: DEPTH chunks in flight at once, chunk n
// under transaction id n mod DEPTH + 1, pushed in order once read. With NOCS 2 a chunk's requests alternate between
// the two NoCs (the program runs this kernel in the dynamic NoC mode). The ring is drained before any other wait.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"
#include "moe_grp.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_c = 2, cb_meta = 3, cb_b = 5, cb_scr = 9;

template <uint32_t NOCS>
struct Ring {
    uint32_t base, slot_bytes, nslot, slot_pages, depth;
    uint32_t issued = 0, done = 0, req = 0;
    void barrier_one(uint32_t n) {
        const uint32_t trid = n % depth + 1;
        noc_async_read_barrier_with_trid(trid, noc_index);
        if constexpr (NOCS == 2) {
            noc_async_read_barrier_with_trid(trid, 1 - noc_index);
        }
        cb_push_back(cb_w, slot_pages);
    }
    // the slot of the next chunk, after waiting for room (and for the oldest chunk when DEPTH are in flight)
    uint32_t begin() {
        if (issued - done == depth) {
            barrier_one(done++);
        }
        cb_reserve_back(cb_w, (issued - done + 1) * slot_pages);
        const uint32_t trid = issued % depth + 1;
        noc_async_read_set_trid(trid, noc_index);
        if constexpr (NOCS == 2) {
            noc_async_read_set_trid(trid, 1 - noc_index);
        }
        req = 0;
        return base + (issued % nslot) * slot_bytes;
    }
    void read(uint64_t src, uint32_t dst, uint32_t bytes) {
        if constexpr (NOCS == 2) {
            const uint8_t noc = (req & 1) ? 1 - noc_index : noc_index;
            noc_async_read(src, dst, bytes, noc);
        } else {
            noc_async_read(src, dst, bytes);
        }
        ++req;
    }
    void end() {
        ++issued;
        noc_async_read_set_trid(0, noc_index);
        if constexpr (NOCS == 2) {
            noc_async_read_set_trid(0, 1 - noc_index);
        }
    }
    void drain() {
        while (done < issued) {
            barrier_one(done++);
        }
    }
};

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);  // H / 32
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(2);  // I / 32
    constexpr uint32_t BANKS = get_compile_time_arg_val(3);
    constexpr uint32_t CPB = get_compile_time_arg_val(4);  // down slices a bank
    constexpr uint32_t MB = get_compile_time_arg_val(5);
    constexpr uint32_t SB = get_compile_time_arg_val(6);
    constexpr uint32_t SBD = get_compile_time_arg_val(7);
    constexpr uint32_t KWD = get_compile_time_arg_val(8);
    constexpr uint32_t NH = get_compile_time_arg_val(9);
    constexpr uint32_t G = get_compile_time_arg_val(10);  // the pack's gate/up column groups (moe8.gu_groups)
    constexpr uint32_t GW = get_compile_time_arg_val(11);
    constexpr bool BIAS = get_compile_time_arg_val(12) != 0;
    constexpr uint32_t DEPTH = get_compile_time_arg_val(13);
    constexpr uint32_t NOCS = get_compile_time_arg_val(14);
    constexpr bool ROT = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t C = get_compile_time_arg_val(16);
    constexpr uint32_t UMAX = get_compile_time_arg_val(17);
    constexpr uint32_t SLOT = get_compile_time_arg_val(18);  // tiles a ring slot
    constexpr uint32_t NSLOT = get_compile_time_arg_val(19);
    constexpr uint32_t DNW = get_compile_time_arg_val(20);  // the pack's down columns a bank (dn_width)
    constexpr uint32_t NMAX = get_compile_time_arg_val(21);  // gathered rows (coef's one page: NMAX bf16)
    constexpr uint32_t TB = get_compile_time_arg_val(22);
    constexpr bool NONGATED = get_compile_time_arg_val(23) != 0;
    constexpr auto u_args = TensorAccessorArgs<24>();
    constexpr auto x_args = TensorAccessorArgs<u_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    static_assert(KT % KW == 0 && SB % 2 == 0 && MB * SB <= 8 && MB * SBD <= 8, "moe_grouped experts: blocks");
    static_assert(DEPTH >= 1 && DEPTH < NSLOT && DEPTH <= 15 && (NOCS == 1 || NOCS == 2), "moe_grouped: ring");
    constexpr uint32_t UBYTES = (UMAX + 1) * 4;
    // scratch: the units, the expert's table row, the coefficients, the bias staging (64 bytes a tile)
    constexpr uint32_t OFF_T = (UBYTES + 63) / 64 * 64, OFF_C = OFF_T + 64, OFF_B = OFF_C + MB * 64;
    using Part = grp::Part<PAIRS, BANKS, NH>;

    uint32_t i = 0;
    const uint32_t u_addr = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t c_addr = get_arg_val<uint32_t>(i++);
    const uint32_t t_addr = get_arg_val<uint32_t>(i++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dn_addr = get_arg_val<uint32_t>(i++);
    const uint32_t core = get_arg_val<uint32_t>(i++);
    const uint32_t sl = i;  // the down slices: BANKS x CPB of (first column of H, columns, first column in the bank)

    const auto u_acc = TensorAccessor(u_args, u_addr, UBYTES);
    const auto x_acc = TensorAccessor(x_args, x_addr, 2048);
    const auto t_acc = TensorAccessor(t_args, t_addr, 64);
    const auto c_acc = TensorAccessor(c_args, c_addr, NMAX * 2);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read(u_acc.get_noc_addr(0), scr, UBYTES);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* units = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    volatile tt_l1_ptr uint32_t* table = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_T);
    volatile tt_l1_ptr uint16_t* cst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_C);
    const uint32_t nsub = units[0] * NH;
    const uint32_t mine = nsub > core ? (nsub - core + C - 1) / C : 0;

    cb_reserve_back(cb_meta, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = mine;
    TK_CB_STORE_DONE(get_write_ptr(cb_meta));
    cb_push_back(cb_meta, 1);

    Ring<NOCS> ring;
    ring.base = get_write_ptr(cb_w);
    ring.slot_bytes = SLOT * TB;
    ring.nslot = NSLOT;
    ring.slot_pages = SLOT;
    ring.depth = DEPTH;

    for (uint32_t v = core; v < nsub; v += C) {
        const uint32_t u = v / NH, j = v % NH;
        const uint32_t word = units[1 + u];
        const uint32_t e = word >> 16, t0 = word & 0xFFFF;
        const Part part(j);
        const uint32_t sb = grp::start_bank<BANKS, ROT>(v);
        ring.drain();

        cb_reserve_back(cb_meta, 1);
        {
            volatile tt_l1_ptr uint32_t* m = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
            m[0] = e;
            m[1] = j;
            m[2] = v;
        }
        TK_CB_STORE_DONE(get_write_ptr(cb_meta) + 8u);
        cb_push_back(cb_meta, 1);

        // x: the unit's MB row tiles, all of H; the coefficients and the expert's table row
        cb_reserve_back(cb_x, MB * KT);
        const uint32_t lx = get_write_ptr(cb_x);
        for (uint32_t m = 0; m < MB; ++m) {
            for (uint32_t k = 0; k < KT; ++k) {
                noc_async_read_page((t0 + m) * KT + k, x_acc, lx + (m * KT + k) * 2048);
            }
        }
        noc_async_read(c_acc.get_noc_addr(0, t0 * 64), scr + OFF_C, MB * 64);
        noc_async_read_page(e, t_acc, scr + OFF_T);
        cb_reserve_back(cb_c, MB);
        const uint32_t lc = get_write_ptr(cb_c);
        noc_async_read_barrier();
        for (uint32_t m = 0; m < MB; ++m) {
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lc + m * 2048);
            for (uint32_t r = 0; r < 32; ++r) {
                const uint32_t c = cst[m * 32 + r];
                const uint32_t cc = c | (c << 16);
                const uint32_t b = ((r >> 4) << 8) + ((r & 15) << 3);  // (r, 0) in words: faces 0/2, row r % 16
                for (uint32_t w = 0; w < 8; ++w) {
                    t[b + w] = cc;
                    t[b + 128 + w] = cc;
                }
            }
        }
        cb_push_back(cb_x, MB * KT);
        if constexpr (MB > 0u) {
            TK_CB_STORE_DONE(lc + MB * 2048u - 4u);
        }
        cb_push_back(cb_c, MB);

        // gate/up
        for (uint32_t bi = 0; bi < BANKS; ++bi) {
            const uint32_t b = (sb + bi) % BANKS;
            const uint32_t rank = grp::rank_of<BANKS>(b, e);
            if (rank < part.r0 || rank >= part.r1) {
                continue;
            }
            const uint32_t cnt = NONGATED ? grp::pair_count<PAIRS, BANKS>(rank) : 2 * grp::pair_count<PAIRS, BANKS>(rank);
            const uint32_t off = table[b];
            for (uint32_t c0 = 0; c0 < cnt; c0 += SB) {
                const uint32_t w = grp::min_u(SB, cnt - c0);
                const uint32_t gi = G > 1 ? c0 / GW : 0;
                const uint32_t gcnt = G > 1 ? grp::min_u(GW, cnt - gi * GW) : cnt;
                const uint32_t goff = off + gi * KT * GW * TB;
                const uint32_t gc = c0 - gi * GW;
                if constexpr (BIAS) {
                    // the block's bias: 64 bytes a tile after the expert's tiles here, staged, into row 0 of each
                    // tile (faces 0 and 1), then doubled down to every row and copied to faces 2 and 3
                    ring.drain();
                    cb_reserve_back(cb_b, SB);
                    const uint32_t bt = get_write_ptr(cb_b);
                    const uint32_t stg = scr + OFF_B;
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(b, gu_addr + off + KT * cnt * TB + c0 * 64), stg, w * 64);
                    noc_async_read_barrier();
                    for (uint32_t t = 0; t < w; ++t) {
                        noc_async_read(get_noc_addr(stg + t * 64), bt + t * 2048, 32);
                        noc_async_read(get_noc_addr(stg + t * 64 + 32), bt + t * 2048 + 512, 32);
                    }
                    noc_async_read_barrier();
                    for (uint32_t d = 32; d < 512; d *= 2) {
                        for (uint32_t t = 0; t < w; ++t) {
                            noc_async_read(get_noc_addr(bt + t * 2048), bt + t * 2048 + d, d);
                            noc_async_read(get_noc_addr(bt + t * 2048 + 512), bt + t * 2048 + 512 + d, d);
                        }
                        noc_async_read_barrier();
                    }
                    for (uint32_t t = 0; t < w; ++t) {
                        noc_async_read(get_noc_addr(bt + t * 2048), bt + t * 2048 + 1024, 1024);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_b, SB);
                }
                for (uint32_t kc = 0; kc < KT; kc += KW) {
                    const uint32_t dst = ring.begin();
                    for (uint32_t k = 0; k < KW; ++k) {
                        ring.read(
                            get_noc_addr_from_bank_id<true>(b, gu_addr + goff + ((kc + k) * gcnt + gc) * TB),
                            dst + k * w * TB,
                            w * TB);
                    }
                    ring.end();
                }
            }
        }

        // down: part j's I rows of each slice's columns
        const uint32_t ebase = dn_addr + e * PAIRS * DNW * TB;
        for (uint32_t si = 0; si < BANKS * CPB; ++si) {
            const uint32_t s = (sb * CPB + si) % (BANKS * CPB);
            const uint32_t b = s / CPB;
            const uint32_t jc = get_arg_val<uint32_t>(sl + 3 * s + 1);
            const uint32_t j0 = get_arg_val<uint32_t>(sl + 3 * s + 2);
            const uint32_t sbase = ebase + PAIRS * j0 * TB;
            for (uint32_t c = 0; c < jc; c += SBD) {
                const uint32_t w = grp::min_u(SBD, jc - c);
                for (uint32_t kk = 0; kk < part.np; kk += KWD) {
                    const uint32_t n = grp::min_u(KWD, part.np - kk);
                    const uint32_t dst = ring.begin();
                    for (uint32_t t = 0; t < n; ++t) {
                        const uint32_t row = part.p0 + kk + t;
                        ring.read(
                            get_noc_addr_from_bank_id<true>(b, sbase + (row * jc + c) * TB), dst + t * w * TB, w * TB);
                    }
                    ring.end();
                }
            }
        }
    }
    ring.drain();
}
