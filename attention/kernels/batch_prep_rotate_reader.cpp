// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "batch_prep_buffers.h"
#include "batch_prep_dataflow.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0);
    constexpr uint32_t heads = get_compile_time_arg_val(1);
    constexpr uint32_t kv_heads = get_compile_time_arg_val(2);
    constexpr uint32_t stride = get_compile_time_arg_val(3);
    constexpr auto x_args = TensorAccessorArgs<4>();
    constexpr auto cos_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto sin_args = TensorAccessorArgs<cos_args.next_compile_time_args_offset()>();
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const auto cos = TensorAccessor(cos_args, get_common_arg_val<uint32_t>(1), tile_bytes);
    const auto sin = TensorAccessor(sin_args, get_common_arg_val<uint32_t>(2), tile_bytes);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0));

    cb_reserve_back(cb_cos, nt);
    cb_reserve_back(cb_sin, nt);
    for (uint32_t t = 0; t < nt; ++t) {
        const uint32_t off = t * tile_bytes;
        noc_async_read_page(t, cos, get_write_ptr(cb_cos) + off);
        noc_async_read_page(t, sin, get_write_ptr(cb_sin) + off);
    }
    cb_reserve_back(cb_negative, 1);
    auto* negative = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_negative));
    *negative = 0xbf80;
    fence_after_l1_store(negative);
    cb_push_back(cb_negative, 1);
    noc_async_read_barrier();
    cb_push_back(cb_cos, nt);
    cb_push_back(cb_sin, nt);

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t head = first + i * stride;
        if (head >= heads) {
            cb_reserve_back(cb_v, nt);
            for (uint32_t t = 0; t < nt; ++t) {
                noc_async_read_page((head + kv_heads) * nt + t, x, get_write_ptr(cb_v) + t * tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_v, nt);
        }
        cb_reserve_back(cb_bridge, nt);
        noc_semaphore_wait_min(ready, i + 1);
        cb_push_back(cb_bridge, nt);
    }
    noc_semaphore_set(ready, 0);
    fence_after_l1_store(ready);
}
