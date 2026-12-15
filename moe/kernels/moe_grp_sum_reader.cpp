// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of moe_grouped.combine_sum (moe_grouped.py): output tile o = R x HT + c (row tile R, column tile c of y
// [1, 1, S, H]) goes to core o mod C. For each of its tiles the Q = k_s x NH float32 partial tiles of yt
// [1, 1, S, Q x H] (partial q at column tiles q x HT ..) into c_0, in partial order.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_in = 0;

void kernel_main() {
    constexpr uint32_t HT = get_compile_time_arg_val(0);
    constexpr uint32_t Q = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);  // output tiles: S / 32 x HT
    constexpr auto t_args = TensorAccessorArgs<4>();
    const uint32_t yt_addr = get_arg_val<uint32_t>(0);
    const uint32_t core = get_arg_val<uint32_t>(1);
    const auto t_acc = TensorAccessor(t_args, yt_addr, 4096);
    for (uint32_t o = core; o < NT; o += C) {
        const uint32_t row = o / HT, c = o % HT;
        cb_reserve_back(cb_in, Q);
        const uint32_t dst = get_write_ptr(cb_in);
        for (uint32_t q = 0; q < Q; ++q) {
            noc_async_read_page(row * Q * HT + q * HT + c, t_acc, dst + q * 4096);
        }
        noc_async_read_barrier();
        cb_push_back(cb_in, Q);
    }
}
