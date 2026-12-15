// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Gate mover of attention/prep_kv.py: copies a slice [a0, a1) of gate tiles from fused qkv_raw
// (or interleaved qg) directly into gate_out.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = 0;
    constexpr uint32_t PER = get_compile_time_arg_val(0);
    constexpr uint32_t SRC0 = get_compile_time_arg_val(1);
    constexpr uint32_t PAGES = get_compile_time_arg_val(2);
    constexpr uint32_t DT = get_compile_time_arg_val(3);
    constexpr auto s_args = TensorAccessorArgs<4>();
    constexpr auto o_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t s_addr = get_arg_val<uint32_t>(i++);
    const uint32_t o_addr = get_arg_val<uint32_t>(i++);
    const uint32_t a0 = get_arg_val<uint32_t>(i++);
    const uint32_t a1 = get_arg_val<uint32_t>(i++);

    const uint32_t tb = get_tile_size(cb_x);
    const auto sa = TensorAccessor(s_args, s_addr, tb);
    const auto oa = TensorAccessor(o_args, o_addr, tb);
    cb_reserve_back(cb_x, PAGES);
    const uint32_t buf = get_write_ptr(cb_x);
    for (uint32_t g = a0; g < a1; ++g) {
        noc_async_read_page(SRC0 + (g / DT) * PER + (g % DT), sa, buf + (g - a0) * tb);
    }
    noc_async_read_barrier();
    for (uint32_t g = a0; g < a1; ++g) {
        noc_async_write_page(g, oa, buf + (g - a0) * tb);
    }
    noc_async_write_barrier();
}
