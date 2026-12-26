// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t tile_bytes = 2048, face_bytes = 512, row_bytes = 32;
static_assert(MEM_ZEROS_SIZE >= face_bytes);
static_assert(MEM_ZEROS_BASE % row_bytes == 0);
constexpr uint32_t users = get_compile_time_arg_val(0);
constexpr uint32_t dim_tiles = get_compile_time_arg_val(1);
constexpr uint32_t head_tiles = get_compile_time_arg_val(2);

FORCE_INLINE uint32_t row_offset(uint32_t row) {
    return (row / 16) * 2 * face_bytes + (row % 16) * row_bytes;
}

void kernel_main() {
    constexpr auto input_args = TensorAccessorArgs<3>();
    constexpr auto output_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    const auto input = TensorAccessor(input_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(1), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    // CB 0 is local scratch owned by this kernel for the entire launch.
    const uint32_t scratch = get_write_ptr(0);

    for (uint32_t col = first; col < end; ++col) {
        const uint32_t head = col / dim_tiles, dim = col % dim_tiles;
        const uint32_t source_offset = row_offset(head % 32);
        uint32_t page = (head / 32) * dim_tiles + dim;
        // Both ends of each L1 read start on a 32-byte face row.
        for (uint32_t u = 0; u < users; ++u, page += head_tiles * dim_tiles) {
            const uint32_t dest = scratch + row_offset(u);
            noc_async_read(input.get_noc_addr(page, source_offset), dest, row_bytes);
            noc_async_read(input.get_noc_addr(page, source_offset + face_bytes), dest + face_bytes, row_bytes);
        }
        if constexpr (users < 32) {
            const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t u = users; u < 32;) {
                const uint32_t face_end = u < 16 ? 16 : 32;
                const uint32_t size = (face_end - u) * row_bytes;
                const uint32_t dest = scratch + row_offset(u);
                noc_async_read(zeros, dest, size);
                noc_async_read(zeros, dest + face_bytes, size);
                u = face_end;
            }
        }
        noc_async_read_barrier();
        noc_async_write_page(col, output, scratch, tile_bytes);
        noc_async_write_barrier();
    }
}
