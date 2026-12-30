// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "mla_decode_layout.h"

void kernel_main() {
    constexpr uint32_t ROT_START = get_compile_time_arg_val(0);
    constexpr auto ka = TensorAccessorArgs<1>();
    constexpr auto ca = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto k = TensorAccessor(ka, get_arg_val<uint32_t>(0), TILE_BYTES);
    const auto cos = TensorAccessor(ca, get_arg_val<uint32_t>(1), TILE_BYTES);
    const auto sin = TensorAccessor(sa, get_arg_val<uint32_t>(2), TILE_BYTES);
    cb_reserve_back(2, 2);
    cb_reserve_back(3, 2);
    cb_reserve_back(4, 2);
    for (uint32_t i = 0; i < 2; ++i) {
        noc_async_read_page(ROT_START + i, k, get_write_ptr(2) + i * TILE_BYTES);
        noc_async_read_page(i, cos, get_write_ptr(3) + i * TILE_BYTES);
        noc_async_read_page(i, sin, get_write_ptr(4) + i * TILE_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(2, 2);
    cb_push_back(3, 2);
    cb_push_back(4, 2);
}
