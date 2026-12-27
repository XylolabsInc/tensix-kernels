// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of paged_sdpa_sink_decode Split-K Stage 2 merge: reads on-device cur_pos to compute
// the active split count n_active <= S, pushes n_active to cb_meta, and reads only active partial
// (m, l, acc) FP32 tile records from L1 into cb_m, cb_l, cb_acc for KV group g.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_m = 0, cb_l = 1, cb_acc = 2, cb_meta = 8, cb_scr = 9;
constexpr uint32_t FB = 4096;

void kernel_main() {
    constexpr auto p_args = TensorAccessorArgs<0>();
    constexpr auto pos_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr uint32_t ct0 = pos_args.next_compile_time_args_offset();
    constexpr uint32_t D_T = get_compile_time_arg_val(ct0 + 0);
    constexpr uint32_t S = get_compile_time_arg_val(ct0 + 1);
    constexpr uint32_t D_CNT = get_compile_time_arg_val(ct0 + 2);
    constexpr uint32_t WINDOW = get_compile_time_arg_val(ct0 + 3);
    constexpr uint32_t T_N = get_compile_time_arg_val(ct0 + 4);
    constexpr uint32_t STRIDE = 2 + D_T;

    const uint32_t p_addr = get_arg_val<uint32_t>(0);
    const uint32_t pos_addr = get_arg_val<uint32_t>(1);
    const uint32_t g = get_arg_val<uint32_t>(2);
    const uint32_t d_off = get_arg_val<uint32_t>(3);
    const auto p_acc = TensorAccessor(p_args, p_addr, FB);
    const auto pos_acc = TensorAccessor(pos_args, pos_addr, 4);

    // Read cur_pos and determine exact active split count (identical split math to sdpa_sink_reader.cpp)
    const uint32_t scr = get_write_ptr(cb_scr);
    const uint64_t pos_src = pos_acc.get_noc_addr(0, 0);
    const uint32_t pos_at = scr + ((static_cast<uint32_t>(pos_src) - scr) & 63);
    noc_async_read(pos_src, pos_at, 4);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const int32_t cur = *reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_at);
    const int32_t end = cur + 1;
    int32_t start = 0;
    if constexpr (WINDOW > 0) {
        const int32_t w0 = end - static_cast<int32_t>(WINDOW);
        if (w0 > 0) {
            start = w0;
        }
    }
    const uint32_t b0 = static_cast<uint32_t>(start) / 32;
    const uint32_t b1 = (end > start) ? (static_cast<uint32_t>(end - 1) / 32 + 1) : b0;
    const uint32_t total = (b1 > b0 && b1 <= T_N) ? (b1 - b0) : 0;
    uint32_t n_active = 1u;
    if (total > 0u) {
        const uint32_t per = (total + S - 1u) / S;
        n_active = (total + per - 1u) / per;
        if (n_active > S) {
            n_active = S;
        }
    }

    cb_reserve_back(cb_meta, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = n_active;
    asm volatile("fence" ::: "memory");
    TK_CB_STORE_DONE(get_write_ptr(cb_meta));
    cb_push_back(cb_meta, 1);

    if (n_active == 1u) {
        // Single active split (s = 0): m_0 is unused (w_0 = 1); read only l_0 and acc_0 in one barrier
        cb_reserve_back(cb_l, 1);
        cb_reserve_back(cb_acc, D_CNT);
        const uint32_t l_dst = get_write_ptr(cb_l);
        const uint32_t a_dst = get_write_ptr(cb_acc);
        const uint32_t base = (g * S) * STRIDE;
        noc_async_read_page(base + 1, p_acc, l_dst);
        for (uint32_t d = 0; d < D_CNT; ++d) {
            noc_async_read_page(base + 2 + d_off + d, p_acc, a_dst + d * FB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_l, 1);
        cb_push_back(cb_acc, D_CNT);
        return;
    }

    // Batch 1: read active partial m tiles so compute starts M = max_s m_s immediately
    cb_reserve_back(cb_m, n_active);
    const uint32_t m_dst = get_write_ptr(cb_m);
    for (uint32_t s = 0; s < n_active; ++s) {
        noc_async_read_page((g * S + s) * STRIDE + 0, p_acc, m_dst + s * FB);
    }
    noc_async_read_barrier();
    cb_push_back(cb_m, n_active);

    // Batch 2: read active partial l tiles and this core's n_active * D_CNT partial acc tiles in one barrier
    cb_reserve_back(cb_l, n_active);
    cb_reserve_back(cb_acc, n_active * D_CNT);
    const uint32_t l_dst = get_write_ptr(cb_l);
    const uint32_t a_dst = get_write_ptr(cb_acc);
    for (uint32_t s = 0; s < n_active; ++s) {
        const uint32_t base = (g * S + s) * STRIDE;
        noc_async_read_page(base + 1, p_acc, l_dst + s * FB);
        for (uint32_t d = 0; d < D_CNT; ++d) {
            noc_async_read_page(base + 2 + d_off + d, p_acc, a_dst + (s * D_CNT + d) * FB);
        }
    }
    noc_async_read_barrier();
    cb_push_back(cb_l, n_active);
    cb_push_back(cb_acc, n_active * D_CNT);
}
