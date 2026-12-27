// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of paged_sdpa_sink_decode (sdpa_sink.py): either packs rows 0..GQA-1 of cb_out
// directly into the concatenated decode output o [1, 1, 1, H * D] (SPLIT_OUT=0), or
// writes the (2 + D_T) FP32 partial FlashAttention tiles for Split-K merge (SPLIT_OUT=1).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_out = 16, cb_wscr = 24;
constexpr uint32_t TB = 2048;
constexpr uint32_t FB = 4096;

FORCE_INLINE uint32_t bf16_row_word(uint32_t r) {
    return (r < 16 ? r : 16 + r) * 8;
}

FORCE_INLINE void zero_tile_bf16(uint32_t addr) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < TB; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

FORCE_INLINE void copy_bf16_row0(uint32_t src, uint32_t sr, uint32_t dst) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src) + bf16_row_word(sr);
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 8
    for (uint32_t k = 0; k < 8; ++k) {
        d[k] = s[k];
        d[128 + k] = s[128 + k];
    }
}

void kernel_main() {
    constexpr auto o_args = TensorAccessorArgs<0>();
    constexpr uint32_t ct0 = o_args.next_compile_time_args_offset();
    constexpr uint32_t GQA = get_compile_time_arg_val(ct0 + 0);
    constexpr uint32_t D_T = get_compile_time_arg_val(ct0 + 1);
    constexpr uint32_t S = get_compile_time_arg_val(ct0 + 2);
    constexpr bool SPLIT_OUT = get_compile_time_arg_val(ct0 + 3) != 0;
    constexpr uint32_t D_CNT = get_compile_time_arg_val(ct0 + 4);

    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t g = get_arg_val<uint32_t>(1);
    const uint32_t s_or_doff = get_arg_val<uint32_t>(2);

    if constexpr (SPLIT_OUT) {
        constexpr uint32_t STRIDE = 2 + D_T;
        const auto o_acc = TensorAccessor(o_args, o_addr, FB);
        cb_wait_front(cb_out, STRIDE);
        const uint32_t rd = get_read_ptr(cb_out);
        const uint32_t base = (g * S + s_or_doff) * STRIDE;
        for (uint32_t t = 0; t < STRIDE; ++t) {
            noc_async_write_page(base + t, o_acc, rd + t * FB);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, STRIDE);
    } else {
        constexpr uint32_t WBUF = 4;
        const auto o_acc = TensorAccessor(o_args, o_addr, TB);
        const uint32_t wbase = get_write_ptr(cb_wscr);
        for (uint32_t b = 0; b < WBUF; ++b) {
            zero_tile_bf16(wbase + b * TB);
        }
        noc_async_read_barrier();

        cb_wait_front(cb_out, D_CNT);
        invalidate_l1_cache();
        const uint32_t rd = get_read_ptr(cb_out);
        uint32_t buf = 0;
        uint32_t n_sent = 0;
        for (uint32_t r = 0; r < GQA; ++r) {
            const uint32_t page_base = (g * GQA + r) * D_T + s_or_doff;
            for (uint32_t d = 0; d < D_CNT; ++d) {
                const uint32_t dst = wbase + buf * TB;
                if (n_sent >= WBUF) {
                    noc_async_writes_flushed();
                }
                copy_bf16_row0(rd + d * TB, r, dst);
                tk::store_done(dst + 512u + 28u);
                noc_async_write_page(page_base + d, o_acc, dst);
                ++n_sent;
                buf = (buf + 1u) & (WBUF - 1u);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, D_CNT);
    }
}
