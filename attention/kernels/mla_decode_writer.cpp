// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "mla_decode_layout.h"

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t SB = get_compile_time_arg_val(2);
    constexpr bool QUERY = get_compile_time_arg_val(3) != 0;
    constexpr uint32_t HEADS = get_compile_time_arg_val(4);
    constexpr auto ya = TensorAccessorArgs<5>();
    const auto y = TensorAccessor(ya, get_arg_val<uint32_t>(0), TILE_BYTES);
    const uint32_t head = get_arg_val<uint32_t>(1);
    const uint32_t strip = get_arg_val<uint32_t>(2);

    // Query workers own disjoint BF16 face rows. Head zero also writes the zero padding
    // rows of its tiles. Value workers own whole output tiles in head-major channel order.
    auto write = [&](uint32_t cb, uint32_t width, uint32_t col) {
        cb_wait_front(cb, width);
        const uint32_t src = get_read_ptr(cb);
        for (uint32_t j = 0; j < width; ++j) {
            const uint32_t tile = src + j * TILE_BYTES;
            if constexpr (QUERY) {
                write_row(y, col + j, head, tile, head);
                if (head == 0) {
                    for (uint32_t f = 0; f < 4; ++f) {
                        const uint32_t first = (f / 2) * 16;
                        const uint32_t valid = HEADS > first ? HEADS - first : 0;
                        if (valid < 16) {
                            const uint32_t off = f * FACE_BYTES + valid * FACE_ROW_BYTES;
                            noc_async_write(tile + off, y.get_noc_addr(col + j, off),
                                            FACE_BYTES - valid * FACE_ROW_BYTES);
                        }
                    }
                }
            } else {
                noc_async_write_page(head * NT + col + j, y, tile);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb, width);
    };
    write(16, SB, strip * SB);
    if constexpr (QUERY) {
        if (strip == 0) {
            write(17, 2, NT);
        }
    }
}
