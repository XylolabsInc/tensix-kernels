// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "mla_decode_layout.h"

void kernel_main() {
    constexpr uint32_t LATENT = get_compile_time_arg_val(0);
    constexpr uint32_t PAGES = get_compile_time_arg_val(1);
    constexpr uint32_t WIDTH = LATENT + 2;
    constexpr auto la = TensorAccessorArgs<2>();
    constexpr auto ca = TensorAccessorArgs<la.next_compile_time_args_offset()>();
    constexpr auto pa = TensorAccessorArgs<ca.next_compile_time_args_offset()>();
    const auto latent = TensorAccessor(la, get_arg_val<uint32_t>(0), TILE_BYTES);
    const auto cache = TensorAccessor(ca, get_arg_val<uint32_t>(1), TILE_BYTES);
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(2), 64);

    const uint32_t pos_ptr = get_write_ptr(7);
    noc_async_read(pos.get_noc_addr(0), pos_ptr, sizeof(uint32_t));
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t p = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pos_ptr);
    if (p / 32 >= PAGES) {
        cb_wait_front(17, 2);
        cb_pop_front(17, 2);
        return;
    }
    const uint32_t page = p / 32 * WIDTH;
    const uint32_t row = p % 32;
    const uint32_t src = get_write_ptr(6);
    for (uint32_t i = 0; i < LATENT; ++i) {
        read_row(latent, i, 0, src + i * TILE_BYTES, 0);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < LATENT; ++i) {
        write_row(cache, page + i, row, src + i * TILE_BYTES, 0);
    }
    cb_wait_front(17, 2);
    const uint32_t rot = get_read_ptr(17);
    for (uint32_t i = 0; i < 2; ++i) {
        write_row(cache, page + LATENT + i, row, rot + i * TILE_BYTES, 0);
    }
    noc_async_write_barrier();
    cb_pop_front(17, 2);
}
