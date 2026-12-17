// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Two-loader writer of moe/moe_relu2.py's up_relu2_rows kernel (R <= 32 rows): overlaps
// loading unit n's writer chunks into cb_w2 with writing unit n - 1's NC output tiles to h.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "moe8_rows.h"
#include "split.h"

constexpr uint32_t cb_w2 = 4, cb_scr = 10, cb_out = 16;

inline void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t CPB = get_compile_time_arg_val(2);
    constexpr uint32_t BANKS = get_compile_time_arg_val(3);
    constexpr uint32_t IT = get_compile_time_arg_val(4);
    constexpr bool IDS32 = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t ROWS = get_compile_time_arg_val(6);
    constexpr uint32_t E = get_compile_time_arg_val(7);
    constexpr uint32_t G = get_compile_time_arg_val(8);
    constexpr uint32_t KT = get_compile_time_arg_val(9);
    constexpr uint32_t KW = get_compile_time_arg_val(10);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(11);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t TB = get_compile_time_arg_val(12);
    constexpr auto h_args = TensorAccessorArgs<13>();
    constexpr auto i_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    static_assert(KT % KW == 0 && K <= 16 && ROWS >= 1 && ROWS <= 32 && E <= 1024 && NC <= 4 && G >= 1, "moe_upr2");
    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t Q = IT / BANKS, R = IT % BANKS;
    constexpr uint32_t OFF_BITS = 4096, OFF_LIST = OFF_BITS + 128;
    constexpr uint32_t OFF_T = (OFF_LIST + 2 * E + 63) / 64 * 64;

    uint32_t i = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(i++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(i++);
    const uint32_t bank = get_arg_val<uint32_t>(i++);
    const uint32_t j = get_arg_val<uint32_t>(i++);
    const uint32_t up_addr = get_arg_val<uint32_t>(i++);
    const uint32_t t_addr = get_arg_val<uint32_t>(i++);
    const uint32_t vc = get_arg_val<uint32_t>(i++);

    const uint32_t ty = get_tile_size(cb_out);
    const auto h_acc = TensorAccessor(h_args, h_addr, ty);
    const auto i_acc = TensorAccessor(i_args, ids_addr, IDS32 ? 4096 : 2048);
    const auto t_acc = TensorAccessor(t_args, t_addr, 64);
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read(i_acc.get_noc_addr(0), scr, IDS32 ? 4096 : 2048);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* bits = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_BITS);
    volatile tt_l1_ptr uint16_t* list = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + OFF_LIST);
    const uint32_t u = moe8r::build_union<IDS32, K, E>(scr, ROWS, bits, list);
    const uint32_t units = moe8r::units_of(u, j, CPB) * G;

    uint32_t off = 0;
    for (uint32_t n = 0; n <= units; ++n) {
        if constexpr (SPLIT) {
            if (n < units) {
                const uint32_t q = j + (n / G) * CPB, gi = n % G;
                const uint32_t e = list[q];
                if (gi == 0) {
                    noc_async_read_page(e, t_acc, scr + OFF_T);
                    noc_async_read_barrier();
                    off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + OFF_T)[bank];
                }
                const uint32_t rank = (bank + BANKS - (e % BANKS)) % BANKS;
                const uint32_t cnt = Q + (rank < R ? 1 : 0);
                const uint32_t gcnt = cnt > gi * NC ? (cnt - gi * NC < NC ? cnt - gi * NC : NC) : 0;
                const uint32_t goff = off + gi * KT * NC * TB;
                for (uint32_t c = 0; c < CHUNKS; ++c) {
                    if (!tk::split_writer<SPLIT_ARG>(n * CHUNKS + c)) {
                        continue;
                    }
                    cb_reserve_back(cb_w2, KW * NC);
                    const uint32_t dst = get_write_ptr(cb_w2);
                    for (uint32_t k = 0; k < KW; ++k) {
                        if (gcnt > 0) {
                            noc_async_read(
                                get_noc_addr_from_bank_id<true>(bank, up_addr + goff + (c * KW + k) * gcnt * TB),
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
                    cb_push_back(cb_w2, KW * NC);
                }
            }
        }
        if (n > 0) {
            const uint32_t prev = n - 1;
            const uint32_t q = j + (prev / G) * CPB, gi = prev % G;
            const uint32_t e = list[q];
            const uint32_t rank = (bank + BANKS - (e % BANKS)) % BANKS;
            const uint32_t cnt = Q + (rank < R ? 1 : 0);
            const uint32_t p0 = rank * Q + (rank < R ? rank : R);
            const uint32_t gcnt = cnt > gi * NC ? (cnt - gi * NC < NC ? cnt - gi * NC : NC) : 0;
            cb_wait_front(cb_out, NC);
            const uint32_t rd = get_read_ptr(cb_out);
            for (uint32_t p = 0; p < gcnt; ++p) {
                noc_async_write_page(q * IT + p0 + gi * NC + p, h_acc, rd + p * ty);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_out, NC);
        }
    }
}
