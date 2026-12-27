// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// tok_advance_ring.cpp: single-core device token-ring advance on CoreCoord(0, 0).
// Reads p = pos[0] and t = (pick or tok)[0]. If (p & 0x80000000) != 0 or p >= limit, returns with no writes.
// Otherwise writes t to tok[0] (when HAS_PICK), writes t to hist[(p + 1) % ROWS] (32 B logical row, stride aligned
// to DRAM_ALIGNMENT), and writes p + 1 to pos[0] and pos_u[0].

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

void kernel_main() {
    constexpr uint32_t ROWS = get_compile_time_arg_val(0);
    constexpr bool HAS_PICK = get_compile_time_arg_val(1) != 0;
    constexpr auto pos_args = TensorAccessorArgs<2>();
    constexpr auto posu_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto tok_args = TensorAccessorArgs<posu_args.next_compile_time_args_offset()>();
    constexpr auto hist_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
    constexpr auto pick_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();

    constexpr uint32_t HIST_LOGICAL_BYTES = 32u;
    constexpr uint32_t HIST_ALIGNED_PAGE =
        ((HIST_LOGICAL_BYTES + DRAM_ALIGNMENT - 1u) / DRAM_ALIGNMENT) * DRAM_ALIGNMENT;

    uint32_t a = 0;
    const uint32_t pos_addr = get_arg_val<uint32_t>(a++);
    const uint32_t posu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t tok_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hist_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pick_addr = get_arg_val<uint32_t>(a++);
    const uint32_t limit = get_arg_val<uint32_t>(a++);

    const auto pos_acc = TensorAccessor(pos_args, pos_addr, 32u);
    const auto posu_acc = TensorAccessor(posu_args, posu_addr, 32u);
    const auto tok_acc = TensorAccessor(tok_args, tok_addr, 32u);
    const auto hist_acc = TensorAccessor(hist_args, hist_addr, HIST_ALIGNED_PAGE);
    const auto pick_acc = TensorAccessor(pick_args, pick_addr, 128u);

    constexpr uint32_t cb_pos = 0, cb_tok = 1, cb_out = 2;
    cb_reserve_back(cb_pos, 1);
    cb_reserve_back(cb_tok, 1);
    cb_reserve_back(cb_out, 2);
    const uint32_t pos_l1 = get_write_ptr(cb_pos);
    const uint32_t tok_l1 = get_write_ptr(cb_tok);
    const uint32_t out_p_l1 = get_write_ptr(cb_out);
    const uint32_t out_t_l1 = out_p_l1 + 64u;

    noc_async_read(pos_acc.get_noc_addr(0), pos_l1, 32u);
    if constexpr (HAS_PICK) {
        noc_async_read(pick_acc.get_noc_addr(0), tok_l1, 32u);
    } else {
        noc_async_read(tok_acc.get_noc_addr(0), tok_l1, 32u);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    const uint32_t p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_l1)[0];
    const uint32_t t = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tok_l1)[0];

    if ((p & 0x80000000u) != 0u || p >= limit) {
        return;
    }

    const uint32_t next_p = p + 1u;
    const uint32_t slot = next_p % ROWS;

    volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_p_l1);
    volatile tt_l1_ptr uint32_t* ot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_t_l1);
    for (uint32_t w = 0; w < 8; ++w) {
        op[w] = 0u;
        ot[w] = 0u;
    }
    op[0] = next_p;
    ot[0] = t;
    tk::store_done(ot);

    if constexpr (HAS_PICK) {
        noc_async_write(out_t_l1, tok_acc.get_noc_addr(0), 32u);
    }
    noc_async_write(out_t_l1, hist_acc.get_noc_addr(slot), HIST_LOGICAL_BYTES);
    noc_async_write(out_p_l1, pos_acc.get_noc_addr(0), 32u);
    noc_async_write(out_p_l1, posu_acc.get_noc_addr(0), 32u);
    noc_async_write_barrier();
}
