// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "api/dataflow/dataflow_api.h"

constexpr uint32_t TILE_BYTES = 2048;
constexpr uint32_t FACE_BYTES = 512;
constexpr uint32_t FACE_ROW_BYTES = 32;

inline uint32_t row_offset(uint32_t row) {
    return (row / 16) * 2 * FACE_BYTES + (row % 16) * FACE_ROW_BYTES;
}

inline void zero_tiles(uint32_t addr, uint32_t tiles) {
    const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < tiles * TILE_BYTES; off += MEM_ZEROS_SIZE) {
        const uint32_t remaining = tiles * TILE_BYTES - off;
        const uint32_t len = remaining < MEM_ZEROS_SIZE ? remaining : MEM_ZEROS_SIZE;
        noc_async_read(zeros, addr + off, len);
    }
}

template <typename Accessor>
inline void read_row(const Accessor& a, uint32_t page, uint32_t row, uint32_t dst, uint32_t dst_row) {
    for (uint32_t face = 0; face < 2; ++face) {
        const uint32_t off = face * FACE_BYTES;
        noc_async_read(a.get_noc_addr(page, row_offset(row) + off),
                       dst + row_offset(dst_row) + off, FACE_ROW_BYTES);
    }
}

template <typename Accessor>
inline void write_row(const Accessor& a, uint32_t page, uint32_t row, uint32_t src, uint32_t src_row) {
    for (uint32_t face = 0; face < 2; ++face) {
        const uint32_t off = face * FACE_BYTES;
        noc_async_write(src + row_offset(src_row) + off,
                        a.get_noc_addr(page, row_offset(row) + off), FACE_ROW_BYTES);
    }
}
