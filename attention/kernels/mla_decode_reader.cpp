// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "mla_decode_layout.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t SB = get_compile_time_arg_val(2);
    constexpr bool QUERY = get_compile_time_arg_val(3) != 0;
    constexpr auto xa = TensorAccessorArgs<4>();
    constexpr auto wa = TensorAccessorArgs<xa.next_compile_time_args_offset()>();
    constexpr auto ca = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    constexpr auto sa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0), TILE_BYTES);
    const auto w = TensorAccessor(wa, get_arg_val<uint32_t>(1), TILE_BYTES);
    const auto cos = TensorAccessor(ca, get_arg_val<uint32_t>(2), TILE_BYTES);
    const auto sin = TensorAccessor(sa, get_arg_val<uint32_t>(3), TILE_BYTES);
    const uint32_t head = get_arg_val<uint32_t>(4);
    const uint32_t strip = get_arg_val<uint32_t>(5);

    cb_reserve_back(0, KT);
    cb_reserve_back(1, KT * SB);
    const uint32_t xp = get_write_ptr(0);
    const uint32_t wp = get_write_ptr(1);
    for (uint32_t k = 0; k < KT; ++k) {
        for (uint32_t j = 0; j < SB; ++j) {
            noc_async_read_page((head * KT + k) * NT + strip * SB + j, w,
                                wp + (k * SB + j) * TILE_BYTES);
        }
    }
    zero_tiles(xp, KT);
    uint32_t rp = 0;
    if constexpr (QUERY) {
        if (strip == 0) {
            cb_reserve_back(2, 2);
            cb_reserve_back(3, 2);
            cb_reserve_back(4, 2);
            rp = get_write_ptr(2);
            zero_tiles(rp, 2);
            for (uint32_t i = 0; i < 2; ++i) {
                noc_async_read_page(i, cos, get_write_ptr(3) + i * TILE_BYTES);
                noc_async_read_page(i, sin, get_write_ptr(4) + i * TILE_BYTES);
            }
        }
    }
    noc_async_read_barrier();
    for (uint32_t k = 0; k < KT; ++k) {
        const uint32_t page = QUERY ? head * (KT + 2) + k : k;
        read_row(x, page, QUERY ? 0 : head, xp + k * TILE_BYTES, QUERY ? head : 0);
    }
    if constexpr (QUERY) {
        if (strip == 0) {
            for (uint32_t i = 0; i < 2; ++i) {
                read_row(x, head * (KT + 2) + KT + i, 0, rp + i * TILE_BYTES, head);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(0, KT);
    cb_push_back(1, KT * SB);
    if constexpr (QUERY) {
        if (strip == 0) {
            cb_push_back(2, 2);
            cb_push_back(3, 2);
            cb_push_back(4, 2);
        }
    }
}
