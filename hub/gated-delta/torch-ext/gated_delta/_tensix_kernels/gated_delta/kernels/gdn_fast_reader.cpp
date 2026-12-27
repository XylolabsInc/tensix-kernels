// SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader of the verify step's fast data-movement path (gdn_verify.py, fast=): 1 to 4 rows and one group of items a
// core (heads_on_core * R <= 32). It feeds the unchanged verify compute kernel (gdn_verify_compute.cpp) the same bytes
// through the same circular buffers as the verify reader, with fewer and better-ordered reads:
// - every input tile is fetched once, by one read of its first 320 elements (face 0 whole and rows 0..3 of face 1:
//   rows 0..3 of the tile in their places) into a scratch slot (a "span");
// - batch 1: the spans of a and b holding the core's items (the compute's first wait), packed into row 0 of the gate
//   pages (only row 0 is zeroed: the compute reads nothing else of them), with dt_bias and a_neg (RAW);
// - batch 2: x's spans (each key head's q and k tiles once, each value head's v tiles) or, with the conv folded in
//   (FOLD), each channel tile's span of the fused projection and the packed taps; then (FOLD) the window packed into
//   cb_qg from the conv state's spans the writer read (semaphore 0) and x's spans;
// - batch 3: the output gate's spans, the norm weight's spans and the ones tile, then all constant tiles pushed
//   together; semaphore 1 then tells the writer that this kernel's reads are done (it starts the state reads);
// - rows are moved inside L1 by local NoC reads of face rows (16 elements), several in flight.
// The gathered sets (cb_qg, cb_kg, cb_gg) take item j = head i, row r (j = i R + r) in row j, as the verify reader's
// do; rows past the items are not written. The item slots (cb_q, cb_k, cb_v) get row 0 per item; the writer zeroed
// their other rows before semaphore 0.
// POISON (diagnostic, gdn_verify.FAST_POISON): 1 fills the regions this path leaves unzeroed with NaN (gate page rows
// 1..31, the gathered sets' rows past the items, the window's and the taps' unused tiles); the outputs must not change.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"
#include "api/debug/assert.h"

constexpr uint32_t cb_qg = 0, cb_kg = 1, cb_v = 2, cb_gab = 3, cb_gg = 5, cb_ones = 7, cb_q = 8, cb_k = 9;
constexpr uint32_t cb_gd = 24, cb_gn = 25, cb_rbuf = 26, cb_qn = 27, cb_co = 28, cb_kn = 30;
constexpr uint32_t SPAN = 320;  // elements read of a tile: rows 0..3 in their places
constexpr uint32_t ONE_F32 = 0x3f800000u;
constexpr uint32_t MAXH = 32;  // heads a core at most (one group)

// The element index of (r, c) in a tile of four 16 x 16 faces stored face by face, each row-major.
inline uint32_t at(uint32_t r, uint32_t c) { return (r & 16) * 32 + (c & 16) * 16 + (r & 15) * 16 + (c & 15); }

// Row rs of the tile at src into row rd of the tile at dst (e bytes an element): its two face rows, read on the NoC
// from this core's own L1 (the caller waits on the read barrier).
FORCE_INLINE void move_row(uint32_t src, uint32_t rs, uint32_t dst, uint32_t rd, uint32_t e) {
    noc_async_read(get_noc_addr(src + at(rs, 0) * e), dst + at(rd, 0) * e, 16 * e);
    noc_async_read(get_noc_addr(src + at(rs, 16) * e), dst + at(rd, 16) * e, 16 * e);
}

void zero(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

// NaN over `bytes` at addr (elements of e bytes), the POISON diagnostic.
void poison(uint32_t addr, uint32_t bytes, uint32_t e) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    const uint32_t nan = (e == 2) ? 0x7fc07fc0u : 0x7fc00000u;
    for (uint32_t w = 0; w < bytes / 4; w++) {
        p[w] = nan;
    }
}

// NaN in rows r0 .. 31 of n tiles at addr (elements of e bytes).
void poison_rows(uint32_t addr, uint32_t n, uint32_t r0, uint32_t e) {
    const uint32_t nan = (e == 2) ? 0x7fc0u : 0x7fc00000u;
    for (uint32_t t = 0; t < n; t++) {
        for (uint32_t r = r0; r < 32; r++) {
            for (uint32_t c = 0; c < 32; c++) {
                if (e == 2) {
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr + t * 1024 * e)[at(r, c)] = nan;
                } else {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + t * 1024 * e)[at(r, c)] = nan;
                }
            }
        }
    }
}

// Element (r, c) of the span at s (e bytes an element) as fp32 bits.
FORCE_INLINE uint32_t bits(uint32_t s, uint32_t r, uint32_t c, uint32_t e) {
    return e == 2 ? static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s)[at(r, c)]) << 16
                  : reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s)[at(r, c)];
}

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Vt = get_compile_time_arg_val(1);
    constexpr uint32_t R = get_compile_time_arg_val(2);
    constexpr uint32_t POISON = get_compile_time_arg_val(3);
    constexpr uint32_t EX = get_compile_time_arg_val(4);  // bytes of an element: x, a, b, the gate, the weight
    constexpr uint32_t EA = get_compile_time_arg_val(5);
    constexpr uint32_t EB = get_compile_time_arg_val(6);
    constexpr uint32_t EG = get_compile_time_arg_val(7);
    constexpr uint32_t EW = get_compile_time_arg_val(8);
    constexpr auto x_args = TensorAccessorArgs<9>();
    constexpr auto a_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
#ifdef GDN_FOLD
    constexpr auto p_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();  // the packed taps
#endif
#ifdef GDN_GATE_TENSOR
#ifdef GDN_FOLD
    constexpr auto gp_a = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
#else
    constexpr auto gp_a = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
#endif
#endif
    static_assert(R >= 1 && R <= 4, "the fast path: 1 to 4 rows (rows 0..3 of a span)");

    uint32_t i = 0;
    const uint32_t h0 = get_arg_val<uint32_t>(i++);
    const uint32_t nh = get_arg_val<uint32_t>(i++);
    const uint32_t H = get_arg_val<uint32_t>(i++);
    const uint32_t HV = get_arg_val<uint32_t>(i++);
    const uint32_t x_pitch = get_arg_val<uint32_t>(i++);
    const uint32_t q_col = get_arg_val<uint32_t>(i++);
    const uint32_t k_col = get_arg_val<uint32_t>(i++);
    const uint32_t v_col = get_arg_val<uint32_t>(i++);
    const uint32_t a_pitch = get_arg_val<uint32_t>(i++);
    const uint32_t a_col = get_arg_val<uint32_t>(i++);
    const uint32_t b_pitch = get_arg_val<uint32_t>(i++);
    const uint32_t b_col = get_arg_val<uint32_t>(i++);
    const uint32_t gnorm = get_arg_val<uint32_t>(i++);
    const uint32_t g_pitch = get_arg_val<uint32_t>(i++);
    const uint32_t g_col = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t a_addr = get_arg_val<uint32_t>(i++);
    const uint32_t b_addr = get_arg_val<uint32_t>(i++);
    const uint32_t g_addr = get_arg_val<uint32_t>(i++);
    const uint32_t c_addr = get_arg_val<uint32_t>(i++);
    const uint32_t w_addr = get_arg_val<uint32_t>(i++);
    const uint32_t raw = get_arg_val<uint32_t>(i++);
    const uint32_t align = get_arg_val<uint32_t>(i++);  // the device's DRAM read alignment (a power of two)
    const uint32_t o_a = get_arg_val<uint32_t>(i++);   // byte offsets from cb_rbuf's aligned base: a's spans
    const uint32_t o_b = get_arg_val<uint32_t>(i++);   // b's spans
    const uint32_t o_x = get_arg_val<uint32_t>(i++);   // x's spans
    const uint32_t o_g = get_arg_val<uint32_t>(i++);   // the gate's spans
    const uint32_t o_w = get_arg_val<uint32_t>(i++);   // the weight's spans
    const uint32_t o_vg = get_arg_val<uint32_t>(i++);  // the group's v rows (Vt whole tiles)
#ifdef GDN_FOLD
    const uint32_t f_ct = get_arg_val<uint32_t>(i++);  // the conv's channel tiles (C / 32)
    const uint32_t p_addr = get_arg_val<uint32_t>(i++);
    const uint32_t p_page = get_arg_val<uint32_t>(i++);  // this core's first packed-taps page
    const uint32_t o_cs = get_arg_val<uint32_t>(i++);    // the conv state's spans (read by the writer)
    (void)f_ct;
#endif
#ifdef GDN_GATE_TENSOR
    const uint32_t gp_addr = get_arg_val<uint32_t>(i++);
    const uint32_t o_gp = get_arg_val<uint32_t>(i++);
#endif
    [[maybe_unused]] const uint32_t rt_heads = i;  // then per head: dt_bias, a_neg (RAW; fp32 bits)

    const uint32_t G = HV / H;
    const uint32_t items = nh * R;
    ASSERT(nh <= MAXH && items <= 32);
    const uint32_t tx = get_tile_size(cb_qg), tg = get_tile_size(cb_gab), tgt = get_tile_size(cb_gg);
    const uint32_t tf = get_tile_size(cb_ones), tq = get_tile_size(cb_q);
    const uint32_t sx = SPAN * EX, sa = SPAN * EA, sb = SPAN * EB, sg = SPAN * EG, sw = SPAN * EW;
    const uint32_t rb = (get_write_ptr(cb_rbuf) + align - 1) & ~(align - 1);  // every span slot a multiple of align
    const auto x_acc = TensorAccessor(x_args, x_addr, tx);
    const auto a_acc = TensorAccessor(a_args, a_addr, 1024 * EA);
    const auto b_acc = TensorAccessor(b_args, b_addr, 1024 * EB);
    const auto g_acc = TensorAccessor(g_args, g_addr, tgt);
    const auto c_acc = TensorAccessor(c_args, c_addr, tf);
    const auto w_acc = TensorAccessor(w_args, w_addr, 1024 * EW);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

    // ---- batch 1: the gate values -------------------------------------------------------------------------------
    uint32_t slot_a[MAXH], slot_b[MAXH];
    {
        uint32_t last_a = ~0u, last_b = ~0u, na = 0, nb = 0;
        for (uint32_t hl = 0; hl < nh; hl++) {
            const uint32_t bh = h0 + hl, b = bh / HV, hv = bh % HV;
            const uint32_t pa = b * a_pitch + (a_col + hv) / 32, pb = b * b_pitch + (b_col + hv) / 32;
            if (pa != last_a) {
                noc_async_read(a_acc.get_noc_addr(pa), rb + o_a + na * sa, sa);
                last_a = pa;
                na++;
            }
            if (pb != last_b) {
                noc_async_read(b_acc.get_noc_addr(pb), rb + o_b + nb * sb, sb);
                last_b = pb;
                nb++;
            }
            slot_a[hl] = na - 1;
            slot_b[hl] = nb - 1;
        }
    }
    cb_reserve_back(cb_gab, 2);
    const uint32_t wa = get_write_ptr(cb_gab), wb = wa + tg;
    uint32_t wd = 0, wn = 0;
    if (raw) {
        cb_reserve_back(cb_gd, 1);
        cb_reserve_back(cb_gn, 1);
        wd = get_write_ptr(cb_gd);
        wn = get_write_ptr(cb_gn);
    }
#ifdef GDN_GATE_TENSOR
    const auto gp_acc = TensorAccessor(gp_a, gp_addr, GDN_GP_BYTES);
    noc_async_read_page(0, gp_acc, rb + o_gp);
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    {
        // row 0 of each gate page zeroed (faces 0 and 1, 16 words each), then item j's values in column j
        const uint32_t pages[4] = {wa, wb, wd, wn};
        for (uint32_t p = 0; p < (raw ? 4u : 2u); p++) {
            volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pages[p]);
            if constexpr (POISON != 0) {
                poison_rows(pages[p], 1, 1, 4);
            }
            for (uint32_t c = 0; c < 32; c++) {
                g[at(0, c)] = 0;
            }
        }
        volatile tt_l1_ptr uint32_t* a32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wa);
        volatile tt_l1_ptr uint32_t* b32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wb);
        for (uint32_t j = 0; j < items; j++) {
            const uint32_t hl = j / R, r = j % R, hv = (h0 + hl) % HV;
            a32[at(0, j)] = bits(rb + o_a + slot_a[hl] * sa, r, (a_col + hv) % 32, EA);
            b32[at(0, j)] = bits(rb + o_b + slot_b[hl] * sb, r, (b_col + hv) % 32, EB);
            if (raw) {
#ifdef GDN_GATE_TENSOR
                volatile tt_l1_ptr uint32_t* gp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb + o_gp);
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wd)[at(0, j)] = gp[hv];
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wn)[at(0, j)] = gp[GDN_GP_STRIDE + hv];
#else
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wd)[at(0, j)] = get_arg_val<uint32_t>(rt_heads + 2 * hl);
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wn)[at(0, j)] =
                    get_arg_val<uint32_t>(rt_heads + 2 * hl + 1);
#endif
            }
        }
        TK_CB_STORE_DONE((raw ? wn : wb) + at(0, items != 0u ? items - 1u : 31u) * 4u);
        asm volatile("fence" ::: "memory");
    }
    cb_push_back(cb_gab, 2);
    if (raw) {
        cb_push_back(cb_gd, 1);
        cb_push_back(cb_gn, 1);
    }

    // ---- batch 2: x's spans (FOLD: the fused projection's channel tiles and the packed taps) ------------------------
#ifdef GDN_FOLD
    const uint32_t f_nk = (nh >= G) ? (nh / G) : 1;  // key heads on this core (1 when split to one value head a core)
    const uint32_t f_nc = f_nk * 2 * Kt + nh * Vt;  // channel tiles: per key head q's Kt then k's Kt; then v's
    auto chan = [&](uint32_t c, uint32_t& b, uint32_t& col) {
        if (c < f_nk * 2 * Kt) {
            const uint32_t bh = h0 + (c / (2 * Kt)) * G, t = c % (2 * Kt), hk = (bh % HV) / G;
            b = bh / HV;
            col = (t < Kt) ? (q_col + hk * Kt + t) : (k_col + hk * Kt + t - Kt);
        } else {
            const uint32_t e = c - f_nk * 2 * Kt, bh = h0 + e / Vt;
            b = bh / HV;
            col = v_col + (bh % HV) * Vt + e % Vt;
        }
    };
    constexpr uint32_t WP = GDN_FOLD_WP, WT = GDN_FOLD_WT;
    cb_reserve_back(cb_kg, WT);
    cb_reserve_back(cb_qg, WP);
    {
        const auto p_acc = TensorAccessor(p_args, p_addr, tx);
        const uint32_t wt = get_write_ptr(cb_kg);
        for (uint32_t k = 0; k < 5; k++) {
            noc_async_read_page(p_page + k, p_acc, wt + k * tx);
        }
        for (uint32_t c = 0; c < f_nc; c++) {
            uint32_t b, col;
            chan(c, b, col);
            noc_async_read(x_acc.get_noc_addr(b * x_pitch + col), rb + o_x + c * sx, sx);
        }
    }
    {
        // the window: tile w, row c = channel tile c's window row w (rows 0..2 the conv state, then x's R rows)
        const uint32_t wi = get_write_ptr(cb_qg);
        noc_semaphore_wait(sem0, 1);  // the writer's conv-state spans have landed
        noc_semaphore_set(sem0, 0);   // (for the next launch)
        noc_async_read_barrier();     // and x's
        if constexpr (POISON != 0) {
            poison(wi, WP * tx, 2);
            poison(get_write_ptr(cb_kg) + 5 * tx, (WT - 5) * tx, 2);
        }
        for (uint32_t c = 0; c < f_nc; c++) {
            for (uint32_t w = 0; w < 3; w++) {
                move_row(rb + o_cs + c * sx, w, wi + w * tx, c, 2);
            }
            for (uint32_t t = 0; t < R; t++) {
                move_row(rb + o_x + c * sx, t, wi + (3 + t) * tx, c, 2);
            }
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb_qg, WP);
    cb_push_back(cb_kg, WT);
#else
    // per key head of the core (consecutive value heads share it): q's Kt and k's Kt spans; then each head's v
    uint32_t slot_k[MAXH];
    uint32_t nk = 0;
    {
        uint32_t last = ~0u;
        for (uint32_t hl = 0; hl < nh; hl++) {
            const uint32_t bh = h0 + hl, b = bh / HV, hk = (bh % HV) / G, key = b * H + hk;
            if (key != last) {
                for (uint32_t t = 0; t < Kt; t++) {
                    noc_async_read(x_acc.get_noc_addr(b * x_pitch + q_col + hk * Kt + t), rb + o_x + (nk * 2 * Kt + t) * sx, sx);
                    noc_async_read(x_acc.get_noc_addr(b * x_pitch + k_col + hk * Kt + t),
                                   rb + o_x + (nk * 2 * Kt + Kt + t) * sx, sx);
                }
                last = key;
                nk++;
            }
            slot_k[hl] = nk - 1;
        }
    }
    const uint32_t o_v = o_x + nk * 2 * Kt * sx;
    for (uint32_t hl = 0; hl < nh; hl++) {
        const uint32_t bh = h0 + hl, b = bh / HV, hv = bh % HV;
        for (uint32_t t = 0; t < Vt; t++) {
            noc_async_read(x_acc.get_noc_addr(b * x_pitch + v_col + hv * Vt + t), rb + o_v + (hl * Vt + t) * sx, sx);
        }
    }
#endif

    // ---- batch 3: the gate's and the weight's spans, the ones tile; the constants --------------------------------
    for (uint32_t hl = 0; gnorm && hl < nh; hl++) {
        const uint32_t bh = h0 + hl, b = bh / HV, hv = bh % HV;
        for (uint32_t t = 0; t < Vt; t++) {
            noc_async_read(g_acc.get_noc_addr(b * g_pitch + g_col + hv * Vt + t), rb + o_g + (hl * Vt + t) * sg, sg);
        }
    }
    const uint32_t nconst = 2 + (gnorm ? Vt : 0);
    cb_reserve_back(cb_ones, nconst);
    const uint32_t cst = get_write_ptr(cb_ones);
    noc_async_read_page(0, c_acc, cst);  // the ones tile, whole
    zero(cst + tf, (nconst - 1) * tf);    // L and the weight tiles: zero but for their ones and row 0
    for (uint32_t t = 0; gnorm && t < Vt; t++) {
        noc_async_read(w_acc.get_noc_addr(t), rb + o_w + t * sw, sw);
    }
#ifndef GDN_FOLD
    noc_semaphore_wait(sem0, 1);  // the writer has zeroed the item slots
    noc_semaphore_set(sem0, 0);
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    noc_semaphore_set(sem1, 1);  // this kernel's DRAM reads are done: the writer starts the state reads
    {
        volatile tt_l1_ptr uint32_t* l = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cst + tf);
        for (uint32_t c = 0; c + 1 < 32; c++) {
            l[at(c + 1, c)] = ONE_F32;  // L: E @ L moves column c + 1 to c
        }
        for (uint32_t t = 0; gnorm && t < Vt; t++) {
            volatile tt_l1_ptr uint32_t* w32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cst + (2 + t) * tf);
            for (uint32_t c = 0; c < 32; c++) {
                w32[at(0, c)] = bits(rb + o_w + t * sw, 0, c, EW);  // the weight's row 0, widened to fp32
            }
        }
        asm volatile("fence" ::: "memory");
    }
    TK_CB_STORE_DONE(gnorm && Vt != 0u ? cst + (1u + Vt) * tf + at(0, 31u) * 4u : cst + tf + at(31u, 30u) * 4u);
    cb_push_back(cb_ones, nconst);

    // ---- the gather: item j's q, k (and gate) rows into row j of the group's sets, its v row into the v set --------
    cb_reserve_back(cb_qg, Kt);
    cb_reserve_back(cb_kg, Kt);
    if (gnorm) {
        cb_reserve_back(cb_gg, Vt);
    }
    const uint32_t wqg = get_write_ptr(cb_qg), wkg = get_write_ptr(cb_kg), wgg = gnorm ? get_write_ptr(cb_gg) : 0;
    const uint32_t vg = rb + o_vg;
    if constexpr (POISON != 0) {
        poison_rows(wqg, Kt, items, EX);
        poison_rows(wkg, Kt, items, EX);
        if (gnorm) {
            poison_rows(wgg, Vt, items, EG);
        }
    }
#ifdef GDN_FOLD
    cb_wait_front(cb_co, R);  // the conv's output: channel tile c of token r in row c of tile r
    const uint32_t co = get_read_ptr(cb_co);
#endif
    for (uint32_t hl = 0; hl < nh; hl++) {
        for (uint32_t r = 0; r < R; r++) {
            const uint32_t j = hl * R + r;
#ifdef GDN_FOLD
            const uint32_t ck = (hl / G) * 2 * Kt, cv = f_nk * 2 * Kt + hl * Vt;
            for (uint32_t t = 0; t < Kt; t++) {
                move_row(co + r * tx, ck + t, wqg + t * tx, j, 2);
                move_row(co + r * tx, ck + Kt + t, wkg + t * tx, j, 2);
            }
            for (uint32_t t = 0; t < Vt; t++) {
                move_row(co + r * tx, cv + t, vg + t * tx, j, 2);
            }
#else
            const uint32_t ks = o_x + slot_k[hl] * 2 * Kt * sx;
            for (uint32_t t = 0; t < Kt; t++) {
                move_row(rb + ks + t * sx, r, wqg + t * tx, j, EX);
                move_row(rb + ks + (Kt + t) * sx, r, wkg + t * tx, j, EX);
            }
            for (uint32_t t = 0; t < Vt; t++) {
                move_row(rb + o_v + (hl * Vt + t) * sx, r, vg + t * tx, j, EX);
            }
#endif
            for (uint32_t t = 0; gnorm && t < Vt; t++) {
                move_row(rb + o_g + (hl * Vt + t) * sg, r, wgg + t * tgt, j, EG);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_qg, Kt);
    cb_push_back(cb_kg, Kt);
    if (gnorm) {
        cb_push_back(cb_gg, Vt);
    }

    // ---- per item: row j of the normalized q and k (from the compute) and of the v set into row 0 of the slots ------
    cb_wait_front(cb_qn, Kt);
    cb_wait_front(cb_kn, Kt);
    const uint32_t rq = get_read_ptr(cb_qn), rk = get_read_ptr(cb_kn);
    const uint32_t eq = tq / 1024;
    for (uint32_t j = 0; j < items; j++) {
        cb_reserve_back(cb_q, Kt);
        cb_reserve_back(cb_k, Kt);
        cb_reserve_back(cb_v, Vt);
        const uint32_t wq = get_write_ptr(cb_q), wk = get_write_ptr(cb_k), wv = get_write_ptr(cb_v);
        for (uint32_t t = 0; t < Kt; t++) {
            move_row(rq + t * tq, j, wq + t * tq, 0, eq);
            move_row(rk + t * tq, j, wk + t * tq, 0, eq);
        }
        for (uint32_t t = 0; t < Vt; t++) {
            move_row(vg + t * tx, j, wv + t * tx, 0, EX);
        }
        noc_async_read_barrier();
        cb_push_back(cb_q, Kt);
        cb_push_back(cb_k, Kt);
        cb_push_back(cb_v, Vt);
    }
    cb_pop_front(cb_qn, Kt);
    cb_pop_front(cb_kn, Kt);
#ifdef GDN_FOLD
    cb_pop_front(cb_co, R);
#endif
}
