// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Reader of paged_sdpa_sink_decode Split-K Stage 2 merge: reads S partial (m, l, acc[0..D_T-1])
// FP32 tile records from L1 into cb_m, cb_l, cb_acc for KV group g.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_m = 0, cb_l = 1, cb_acc = 2;
constexpr uint32_t FB = 4096;

void kernel_main() {
    constexpr auto p_args = TensorAccessorArgs<0>();
    constexpr uint32_t ct0 = p_args.next_compile_time_args_offset();
    constexpr uint32_t D_T = get_compile_time_arg_val(ct0 + 0);
    constexpr uint32_t S = get_compile_time_arg_val(ct0 + 1);
    constexpr uint32_t STRIDE = 2 + D_T;

    const uint32_t p_addr = get_arg_val<uint32_t>(0);
    const uint32_t g = get_arg_val<uint32_t>(1);
    const auto p_acc = TensorAccessor(p_args, p_addr, FB);

    // Push all S partial m tiles first so compute finds M = max_s m_s immediately
    cb_reserve_back(cb_m, S);
    const uint32_t m_dst = get_write_ptr(cb_m);
    for (uint32_t s = 0; s < S; ++s) {
        noc_async_read_page((g * S + s) * STRIDE + 0, p_acc, m_dst + s * FB);
    }
    noc_async_read_barrier();
    cb_push_back(cb_m, S);

    // Then stream (l_s, acc_s[0..D_T-1]) per split s
    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t base = (g * S + s) * STRIDE;
        cb_reserve_back(cb_l, 1);
        cb_reserve_back(cb_acc, D_T);
        noc_async_read_page(base + 1, p_acc, get_write_ptr(cb_l));
        const uint32_t a_dst = get_write_ptr(cb_acc);
        for (uint32_t d = 0; d < D_T; ++d) {
            noc_async_read_page(base + 2 + d, p_acc, a_dst + d * FB);
        }
        noc_async_read_barrier();
        cb_push_back(cb_l, 1);
        cb_push_back(cb_acc, D_T);
    }
}
