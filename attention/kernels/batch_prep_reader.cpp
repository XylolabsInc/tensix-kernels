// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"

#include "batch_prep_buffers.h"
#include "batch_prep_dataflow.h"

void prepare_scaler() {
    DataflowBuffer scaler(cb_scaler);
    scaler.reserve_back(1);
    Noc noc;
    noc.async_write_zeros(scaler, tile_bytes);
    noc.write_zeros_l1_barrier();
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scaler.get_write_ptr());
    // SUM reduction uses ones across the first row of each face.
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t word = 0; word < 8; ++word) {
            tile[face * 128 + word] = 0x3f803f80;
        }
    }
    fence_after_l1_store(&tile[3 * 128 + 7]);
    scaler.push_back(1);
}

void prepare_epsilon(uint16_t epsilon) {
    cb_reserve_back(cb_eps, 1);
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_eps));
    // Column broadcast reads the first column in faces 0 and 2.
    for (uint32_t row = 0; row < 16; ++row) {
        tile[row * 16] = epsilon;
        tile[512 + row * 16] = epsilon;
    }
    fence_after_l1_store(&tile[512 + 15 * 16]);
    cb_push_back(cb_eps, 1);
}

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0);
    constexpr uint32_t heads = get_compile_time_arg_val(1);
    constexpr uint32_t stride = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const auto x = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const uint32_t q_weight = get_common_arg_val<uint32_t>(1);
    const uint32_t k_weight = get_common_arg_val<uint32_t>(2);

    prepare_scaler();
    prepare_epsilon(get_common_arg_val<uint32_t>(3) >> 16);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t head = first + i * stride;
        const auto gamma = TensorAccessor(w_args, head < heads ? q_weight : k_weight, 64);
        cb_reserve_back(cb_x, nt);
        cb_reserve_back(cb_gamma, nt);
        const uint32_t x_base = get_write_ptr(cb_x);
        const uint32_t g = get_write_ptr(cb_gamma);
        for (uint32_t t = 0; t < nt; ++t) {
            const uint32_t off = t * tile_bytes;
            noc_async_read_page(head * nt + t, x, x_base + off);
            noc_async_read_page(t, gamma, g + off);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t t = 0; t < nt; ++t) {
            // The row broadcast reads the first row. Its second half lives in face 1.
            auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g + t * tile_bytes);
            for (uint32_t w = 0; w < 8; ++w) {
                tile[128 + w] = tile[8 + w];
            }
        }
        auto* last = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(g + (nt - 1) * tile_bytes);
        fence_after_l1_store(&last[128 + 7]);
        cb_push_back(cb_x, nt);
        cb_push_back(cb_gamma, nt);
    }
}
