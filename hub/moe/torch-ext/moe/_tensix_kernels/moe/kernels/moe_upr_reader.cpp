// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of moe/moe_relu2.py's up_relu2_rows kernel (R <= 32 rows): builds the union of active
// experts across all R rows, prepares per-row routing weight tiles in cb_ws, and streams each
// union expert's banked BFP4_b up_proj tiles in G column groups of at most NC <= 4 tiles.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "moe8_rows.h"
#include "split.h"
#include "store_done.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_ws = 2, cb_meta = 3, cb_scr = 9;

inline void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t CPB = get_compile_time_arg_val(4);
    constexpr uint32_t BANKS = get_compile_time_arg_val(5);
    constexpr uint32_t IT = get_compile_time_arg_val(6);
    constexpr bool IDS32 = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t ROWS = get_compile_time_arg_val(8);
    constexpr uint32_t E = get_compile_time_arg_val(9);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(10);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t G = get_compile_time_arg_val(11);
    constexpr uint32_t TB = get_compile_time_arg_val(12);
    constexpr auto x_args = TensorAccessorArgs<13>();
    constexpr auto i_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    static_assert(KT % KW == 0 && K <= 16 && ROWS >= 1 && ROWS <= 32 && E <= 1024 && NC <= 4 && G >= 1, "moe_upr");
    constexpr uint32_t OFF_W = 4096, OFF_T = 6144, OFF_BITS = 6208, OFF_LIST = OFF_BITS + 128;
    constexpr uint32_t OFF_POS = OFF_LIST + 2 * E;
    constexpr uint32_t OFF_C = (OFF_POS + 2 * E + 15) / 16 * 16;

    uint32_t i = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t up_addr = get_arg_val<uint32_t>(i++);
    const uint32_t t_addr = get_arg_val<uint32_t>(i++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(i++);
    const uint32_t w_addr = get_arg_val<uint32_t>(i++);
    const uint32_t bank = get_arg_val<uint32_t>(i++);
    const uint32_t j = get_arg_val<uint32_t>(i++);
    const uint32_t vc = get_arg_val<uint32_t>(i++);

    const auto x_acc = TensorAccessor(x_args, x_addr, 2048);
    const auto i_acc = TensorAccessor(i_args, ids_addr, IDS32 ? 4096 : 2048);
    const auto w_acc = TensorAccessor(w_args, w_addr, 2048);
    const auto t_acc = TensorAccessor(t_args, t_addr, 64);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read(i_acc.get_noc_addr(0), scr, IDS32 ? 4096 : 2048);
    noc_async_read(w_acc.get_noc_addr(0), scr + OFF_W, 2048);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* bits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_BITS);
    volatile tt_l1_ptr uint16_t* list = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_LIST);
    volatile tt_l1_ptr uint16_t* pos = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_POS);
    volatile tt_l1_ptr uint32_t* cw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_C);
    volatile tt_l1_ptr uint16_t* ch = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_C);
    volatile tt_l1_ptr uint16_t* wts = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_W);
    const uint32_t u = moe8r::build_union<IDS32, K, E>(scr, ROWS, bits, list);
    const uint32_t units = moe8r::units_of(u, j, CPB) * G;

    cb_reserve_back(cb_meta, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = units;
    TK_CB_STORE_DONE(get_write_ptr(cb_meta));
    cb_push_back(cb_meta, 1);

    cb_reserve_back(cb_x, KT);
    const uint32_t lx = get_write_ptr(cb_x);
    for (uint32_t k = 0; k < KT; ++k) {
        noc_async_read_page(k, x_acc, lx + k * 2048);
    }
    for (uint32_t q = 0; q < u; ++q) {
        pos[list[q]] = static_cast<uint16_t>(q);
    }
    for (uint32_t q = 0; q < u * 16; ++q) {
        cw[q] = 0;
    }
    for (uint32_t r = 0; r < ROWS; ++r) {
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = moe8r::id_at<IDS32>(scr, r, s);
            if (e < E) {
                ch[pos[e] * 32 + r] = wts[moe8r::tile_at(r, s)];
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, KT);

    [[maybe_unused]] uint32_t g = 0;
    for (uint32_t q = j; q < u; q += CPB) {
        const uint32_t e = list[q];
        noc_async_read_page(e, t_acc, scr + OFF_T);
        noc_async_read_barrier();
        const uint32_t off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_T)[bank];
        const uint32_t rank = (bank + BANKS - (e % BANKS)) % BANKS;
        const uint32_t cnt = IT / BANKS + (rank < IT % BANKS ? 1 : 0);
        uint32_t made = 0;
        for (uint32_t gi = 0; gi < G; ++gi) {
            const uint32_t gcnt = cnt > gi * NC ? (cnt - gi * NC < NC ? cnt - gi * NC : NC) : 0;
            const uint32_t goff = off + gi * KT * NC * TB;
            cb_reserve_back(cb_ws, 1);
            const uint32_t t = get_write_ptr(cb_ws);
            if (gi == 0) {
                volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(t);
                const volatile tt_l1_ptr uint16_t* cr = ch + q * 32;
                for (uint32_t r = 0; r < 32; ++r) {
                    const uint16_t v = cr[r];
                    const uint32_t fbase = (r >= 16 ? 512 : 0) + (r & 15) * 16;
                    for (uint32_t c = 0; c < 16; ++c) {
                        dst[fbase + c] = v;
                        dst[fbase + 256 + c] = v;
                    }
                }
                made = t;
                if constexpr (G > 1u) {
                    tk::store_done(t + 2044u);
                } else {
                    TK_CB_STORE_DONE(t + 2044u);
                }
            } else {
                noc_async_read(get_noc_addr(made), t, 2048);
                noc_async_read_barrier();
            }
            cb_push_back(cb_ws, 1);

            for (uint32_t c = 0; c < KT / KW; ++c, ++g) {
                if (SPLIT && tk::split_writer<SPLIT_ARG>(g)) {
                    continue;
                }
                cb_reserve_back(cb_w, KW * NC);
                const uint32_t dst = get_write_ptr(cb_w);
                const uint32_t src = up_addr + goff + c * KW * gcnt * TB;
                for (uint32_t k = 0; k < KW; ++k) {
                    if (gcnt > 0) {
                        noc_async_read(
                            get_noc_addr_from_bank_id<true>(bank, src + k * gcnt * TB),
                            dst + k * NC * TB,
                            gcnt * TB,
                            noc_index,
                            vc);
                    }
                    if (gcnt < NC) {
                        zero(dst + (k * NC + gcnt) * TB, (NC - gcnt) * TB);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_w, KW * NC);
            }
        }
    }
}
