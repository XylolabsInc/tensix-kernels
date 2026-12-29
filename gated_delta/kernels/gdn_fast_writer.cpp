// SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer of the verify step's fast data-movement path (gdn_verify.py, fast=; the reader is gdn_fast_reader.cpp). One
// group of items a core; it feeds and drains the unchanged verify compute kernel:
// 1. at its start it zeroes the item slots (cb_q, cb_k, cb_v: the outer product reads their rows 1..31) and the output
//    staging, and (FOLD) reads the conv state's spans (rows 0..2 live); semaphore 0 tells the reader;
// 2. once the reader's own reads are done (semaphore 1) it reads the heads' states into the state ring (cb_S0, RING
//    heads), each head pushed to the compute as soon as it lands, a later head read once the compute has released an
//    earlier one, never blocking while the compute waits on this kernel; (FOLD) it writes the verify's window pages
//    and, of each conv-state page, only the new rows 0..2 (three face rows at face 0's base, three at face 1's);
// 3. per item it writes the state after the row (to its slot, or the head's last row back into the state) and moves
//    the item's o row into the head's output tiles (written once its R rows are in) or, with the gated norm (GNORM),
//    into row j of the group's set cb_oasm, which goes to the compute before the last state writes finish.
// POISON (diagnostic, gdn_verify.FAST_POISON): 1 fills cb_oasm's rows past the items with NaN; 2 also the item slots'
// rows 1..31, which the outer product reads (the control: the outputs must change).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_v = 2, cb_oasm = 4, cb_S0 = 6, cb_q = 8, cb_k = 9, cb_Sout = 15, cb_out = 16, cb_rbuf = 26;
constexpr uint32_t cb_orow = 31;
constexpr uint32_t SPAN = 320;

inline uint32_t at(uint32_t r, uint32_t c) { return (r & 16) * 32 + (c & 16) * 16 + (r & 15) * 16 + (c & 15); }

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

void poison_rows(uint32_t addr, uint32_t n, uint32_t r0, uint32_t e) {
    for (uint32_t t = 0; t < n; t++) {
        for (uint32_t r = r0; r < 32; r++) {
            for (uint32_t c = 0; c < 32; c++) {
                if (e == 2) {
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr + t * 1024 * e)[at(r, c)] = 0x7fc0u;
                } else {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + t * 1024 * e)[at(r, c)] = 0x7fc00000u;
                }
            }
        }
    }
    asm volatile("fence" ::: "memory");
}

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Vt = get_compile_time_arg_val(1);
    constexpr uint32_t R = get_compile_time_arg_val(2);
    constexpr uint32_t POISON = get_compile_time_arg_val(3);
    constexpr uint32_t EX = get_compile_time_arg_val(4);  // bytes of an element of x (the v slot) and of o
    constexpr uint32_t EO = get_compile_time_arg_val(5);
    constexpr uint32_t RING = get_compile_time_arg_val(6);  // heads the state ring holds
    constexpr auto o_args = TensorAccessorArgs<7>();
    constexpr auto s_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();  // the state and the slots
#ifdef GDN_FOLD
    constexpr auto cs_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();  // the conv state
#if GDN_FOLD_WINDOW
    constexpr auto wb_args = TensorAccessorArgs<cs_args.next_compile_time_args_offset()>();  // the window
#endif
#endif

    uint32_t i = 0;
    const uint32_t h0 = get_arg_val<uint32_t>(i++);
    const uint32_t nh = get_arg_val<uint32_t>(i++);
    const uint32_t HV = get_arg_val<uint32_t>(i++);
    const uint32_t o_addr = get_arg_val<uint32_t>(i++);
    const uint32_t s_addr = get_arg_val<uint32_t>(i++);
    const uint32_t gnorm = get_arg_val<uint32_t>(i++);
    const uint32_t align = get_arg_val<uint32_t>(i++);
    const uint32_t o_stage = get_arg_val<uint32_t>(i++);  // the output staging (Vt tiles), from cb_rbuf's aligned base
#ifdef GDN_FOLD
    const uint32_t H = get_arg_val<uint32_t>(i++);
    const uint32_t q_col = get_arg_val<uint32_t>(i++);
    const uint32_t k_col = get_arg_val<uint32_t>(i++);
    const uint32_t v_col = get_arg_val<uint32_t>(i++);
    const uint32_t f_x0 = get_arg_val<uint32_t>(i++);  // x's tile column of the conv's channel 0
    const uint32_t f_ct = get_arg_val<uint32_t>(i++);  // the conv's channel tiles
    const uint32_t cs_addr = get_arg_val<uint32_t>(i++);
    const uint32_t wb_addr = get_arg_val<uint32_t>(i++);
    const uint32_t o_cs = get_arg_val<uint32_t>(i++);   // the conv state's spans
    const uint32_t o_x = get_arg_val<uint32_t>(i++);    // the reader's x spans
    const uint32_t o_win = get_arg_val<uint32_t>(i++);  // the window's staging (one bf16 tile a channel tile)
#endif
    const uint32_t slot0 = i;  // R - 1 slot addresses (0: that row's state is not written)

    constexpr uint32_t kv = Kt * Vt;
    const uint32_t ts = get_tile_size(cb_S0), to = get_tile_size(cb_out), tf = get_tile_size(cb_orow);
    const uint32_t tq = get_tile_size(cb_q), tx = get_tile_size(cb_v);
    const uint32_t rb = (get_write_ptr(cb_rbuf) + align - 1) & ~(align - 1);
    const uint32_t stage = rb + o_stage;
    const auto o_acc = TensorAccessor(o_args, o_addr, to);
    const auto s_acc = TensorAccessor(s_args, s_addr, ts);
    volatile tt_l1_ptr uint32_t* sem0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));
    volatile tt_l1_ptr uint32_t* sem1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));

    // ---- 1. the item slots and the output staging zeroed; (FOLD) the conv state's spans --------------------------
    zero(get_write_ptr(cb_q), Kt * tq);
    zero(get_write_ptr(cb_k), Kt * tq);
    zero(get_write_ptr(cb_v), Vt * tx);
    zero(stage, Vt * to);
#ifdef GDN_FOLD
    const uint32_t G = HV / H, f_nk = (nh >= G) ? (nh / G) : 1, f_nc = f_nk * 2 * Kt + nh * Vt;
    const bool write_qk = (nh >= G) || (((h0 % HV) % G) == 0);
    constexpr uint32_t sx = SPAN * 2;  // the conv's tensors are bf16
    auto page_of = [&](uint32_t c) -> uint32_t {
        uint32_t b, col;
        if (c < f_nk * 2 * Kt) {
            const uint32_t bh = h0 + (c / (2 * Kt)) * G, t = c % (2 * Kt), hk = (bh % HV) / G;
            b = bh / HV;
            col = (t < Kt) ? (q_col + hk * Kt + t) : (k_col + hk * Kt + t - Kt);
        } else {
            const uint32_t e = c - f_nk * 2 * Kt, bh = h0 + e / Vt;
            b = bh / HV;
            col = v_col + (bh % HV) * Vt + e % Vt;
        }
        return b * f_ct + col - f_x0;
    };
    const auto cs_acc = TensorAccessor(cs_args, cs_addr, 2048);
    for (uint32_t c = 0; c < f_nc; c++) {
        noc_async_read(cs_acc.get_noc_addr(page_of(c)), rb + o_cs + c * sx, sx);
    }
#endif
    noc_async_read_barrier();
    if constexpr (POISON == 2) {
        poison_rows(get_write_ptr(cb_q), Kt, 1, tq / 1024);
        poison_rows(get_write_ptr(cb_k), Kt, 1, tq / 1024);
        poison_rows(get_write_ptr(cb_v), Vt, 1, tx / 1024);
    }
    noc_semaphore_set(sem0, 1);

    // Overlap state DRAM reads into cb_S0 (independent of cb_rbuf) while reader fetches inputs on NOC_0.
    uint32_t next = 0;  // the next head whose state goes into the ring
    auto read_head = [&]() {
        cb_reserve_back(cb_S0, kv);
        const uint32_t w = get_write_ptr(cb_S0);
        for (uint32_t t = 0; t < kv; t++) {
            noc_async_read_page((h0 + next) * kv + t, s_acc, w + t * ts);
        }
        noc_async_read_barrier();
        cb_push_back(cb_S0, kv);
        next++;
    };
    auto top_up = [&](uint32_t cur) {  // read ahead while the ring has room, without blocking
        while (next < nh && next < cur + RING && cb_pages_reservable_at_back(cb_S0, kv)) {
            read_head();
        }
    };
    top_up(0);

    // ---- 2. after the reader's reads: (FOLD) the window and the conv state's new rows; the state ring -------------
    noc_semaphore_wait(sem1, 1);
    noc_semaphore_set(sem1, 0);
    invalidate_l1_cache();
#ifdef GDN_FOLD
#if GDN_FOLD_WINDOW
    {
        const auto wb_acc = TensorAccessor(wb_args, wb_addr, 2048);
        zero(rb + o_win, f_nc * 2048);
        noc_async_read_barrier();
        for (uint32_t c = 0; c < f_nc; c++) {  // [s0, s1, s2, x0 .. x(R-1)], rows past 3 + R zero
            const uint32_t w = rb + o_win + c * 2048;
            for (uint32_t r = 0; r < 3; r++) {
                move_row(rb + o_cs + c * sx, r, w, r, 2);
            }
            for (uint32_t t = 0; t < R; t++) {
                move_row(rb + o_x + c * sx, t, w, 3 + t, 2);
            }
        }
        noc_async_read_barrier();
        for (uint32_t c = 0; c < f_nc; c++) {
            if (!write_qk && c < f_nk * 2 * Kt) {
                continue;
            }
            noc_async_write_page(page_of(c), wb_acc, rb + o_win + c * 2048);
        }
    }
#endif
    for (uint32_t c = 0; c < f_nc; c++) {
        if (!write_qk && c < f_nk * 2 * Kt) {
            continue;
        }
        // rows 0..2 <- window rows R .. R + 2 (the conv state's rows R.., then x's rows), in increasing order, in place
        uint32_t* s = reinterpret_cast<uint32_t*>(rb + o_cs + c * sx);
        const uint32_t* x = reinterpret_cast<const uint32_t*>(rb + o_x + c * sx);
        volatile uint32_t* d = s;
        for (uint32_t r = 0; r < 3; r++) {
            const uint32_t w = R + r;
            const uint32_t* from = (w < 3) ? s : x;
            const uint32_t fr = (w < 3) ? w : w - 3;
            for (uint32_t k = 0; k < 8; k++) {
                d[at(r, 0) / 2 + k] = from[at(fr, 0) / 2 + k];
                d[at(r, 16) / 2 + k] = from[at(fr, 16) / 2 + k];
            }
        }
        tk::store_done(d + at(2, 16) / 2 + 7u);
        const uint32_t page = page_of(c);
        noc_async_write(rb + o_cs + c * sx, cs_acc.get_noc_addr(page, 0), 3 * 32);
        noc_async_write(rb + o_cs + c * sx + 512, cs_acc.get_noc_addr(page, 512), 3 * 32);
    }
#endif


    // ---- 3. per item: its state out, its o row in ---------------------------------------------------------------
    uint32_t wa = 0;
    if (gnorm) {
        cb_reserve_back(cb_oasm, Vt);
        wa = get_write_ptr(cb_oasm);
        if constexpr (POISON != 0) {
            poison_rows(wa, Vt, nh * R, 4);
        }
    }
    for (uint32_t j = 0; j < nh * R; j++) {
        const uint32_t hl = j / R, r = j % R, bh = h0 + hl;
        if (r == 0) {
            while (next <= hl) {
                read_head();  // its ring place is free: every earlier head's items are done
            }
        }
        top_up(hl);
        const uint32_t dst = (r + 1 < R) ? get_arg_val<uint32_t>(slot0 + r) : s_addr;
        cb_wait_front(cb_Sout, kv);
        if (dst != 0) {
            const auto d_acc = TensorAccessor(s_args, dst, ts);
            const uint32_t rd = get_read_ptr(cb_Sout);
            for (uint32_t t = 0; t < kv; t++) {
                noc_async_write_page(bh * kv + t, d_acc, rd + t * ts);
            }
        }
        if (gnorm) {
            cb_wait_front(cb_orow, Vt);
            const uint32_t ro = get_read_ptr(cb_orow);
            for (uint32_t t = 0; t < Vt; t++) {
                move_row(ro + t * tf, 0, wa + t * tf, j, 4);
            }
            noc_async_read_barrier();
            cb_pop_front(cb_orow, Vt);
        } else {
            cb_wait_front(cb_out, Vt);
            const uint32_t ro = get_read_ptr(cb_out);
            for (uint32_t t = 0; t < Vt; t++) {
                move_row(ro + t * to, 0, stage + t * to, r, EO);
            }
            noc_async_read_barrier();
            cb_pop_front(cb_out, Vt);
            if (r + 1 == R) {
                const uint32_t b = bh / HV, hv = bh % HV;
                for (uint32_t t = 0; t < Vt; t++) {
                    noc_async_write_page(b * HV * Vt + hv * Vt + t, o_acc, stage + t * to);
                }
            }
        }
        noc_async_writes_flushed();  // the state's and the staging's bytes have left L1
        cb_pop_front(cb_Sout, kv);
    }
    if (gnorm) {
        cb_push_back(cb_oasm, Vt);  // the group to the gated norm
        cb_wait_front(cb_out, Vt);
        const uint32_t ro = get_read_ptr(cb_out);
        for (uint32_t hl = 0; hl < nh; hl++) {
            const uint32_t bh = h0 + hl, b = bh / HV, hv = bh % HV;
            for (uint32_t r = 0; r < R; r++) {
                for (uint32_t t = 0; t < Vt; t++) {
                    move_row(ro + t * to, hl * R + r, stage + t * to, r, EO);
                }
            }
            noc_async_read_barrier();
            for (uint32_t t = 0; t < Vt; t++) {
                noc_async_write_page(b * HV * Vt + hv * Vt + t, o_acc, stage + t * to);
            }
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_out, Vt);
    }
    noc_async_write_barrier();
}
