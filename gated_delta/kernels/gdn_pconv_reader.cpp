// SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader of the prompt's causal conv (gdn_pconv_compute.cpp): the constant 0/1 tiles once, then per
// channel tile ct of this core's run: the conv state's tile (or zeros), the four row-replicated taps
// (plus the row-replicated bias when PCONV_BIAS=1) and the RT row tiles of x (the fused projection
// output's conv columns, read in place: no slice), in one batch with one barrier.

#ifndef PCONV_BIAS
#define PCONV_BIAS 0
#endif
#ifndef PCONV_FP32_ACC
#define PCONV_FP32_ACC 0
#endif

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_x = 0, cb_s = 1, cb_w = 2, cb_k = 3;
constexpr uint32_t cb_ns = 17;
constexpr uint32_t NW = PCONV_BIAS ? 5 : 4;
constexpr uint32_t NK = PCONV_FP32_ACC ? 9 : 12;

// bytes at addr zeroed by NOC reads of the core's zeros region (bytes a multiple of MEM_ZEROS_SIZE)
void noc_zero(uint32_t addr, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

#if PCONV_FP32_ACC
// A selector matmul reads every row, including rows whose coefficients are
// zero. Clear physical padding before those reads so 0 * NaN cannot propagate.
void clear_padding(uint32_t addr, uint32_t valid) {
    auto* tile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t r = valid; r < 32; r++) {
        const uint32_t off = (r / 16) * 256 + (r % 16) * 8;
        for (uint32_t w = 0; w < 8; w++) {
            tile[off + w] = 0;
            tile[off + 128 + w] = 0;
        }
    }
}

// The history is the last three raw rows. Preserve its BF16 bits without a
// selector matmul, whose FP32 accumulator can round very small inputs.
void copy_history(uint32_t dst, uint32_t sw, uint32_t xw, uint32_t rows, uint32_t tile_bytes) {
    constexpr uint32_t words_per_face = 128, words_per_row = 8;
    auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    for (uint32_t r = 0; r < 3; r++) {
        const uint32_t pos = rows + r;
        const bool old = pos < 3;
        const uint32_t src_row = old ? pos : (pos - 3) % 32;
        const uint32_t src_tile = old ? sw : xw + (pos - 3) / 32 * tile_bytes;
        const auto* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile);
        const uint32_t src_offset = (src_row / 16) * 2 * words_per_face + (src_row % 16) * words_per_row;
        for (uint32_t face = 0; face < 2; face++) {
            const uint32_t face_offset = face * words_per_face;
            for (uint32_t word = 0; word < words_per_row; word++) {
                out[r * words_per_row + face_offset + word] = in[src_offset + face_offset + word];
            }
        }
    }
    const uint32_t readback = out[words_per_face + 3 * words_per_row - 1];
    asm volatile("" :: "r"(readback) : "memory");
    asm volatile("fence" ::: "memory");
}
#endif

void kernel_main() {
    constexpr uint32_t RT = get_compile_time_arg_val(0);
    constexpr uint32_t STATE = get_compile_time_arg_val(1);  // 0: no conv state (zeros)
    constexpr auto x_a = TensorAccessorArgs<2>();
    constexpr auto s_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto w_a = TensorAccessorArgs<s_a.next_compile_time_args_offset()>();
    constexpr auto k_a = TensorAccessorArgs<w_a.next_compile_time_args_offset()>();
    uint32_t i = 0;
    const uint32_t ct0 = get_arg_val<uint32_t>(i++);
    const uint32_t n = get_arg_val<uint32_t>(i++);
    const uint32_t CT = get_arg_val<uint32_t>(i++);       // channel tiles in all (the taps' pitch)
    const uint32_t x_pitch = get_arg_val<uint32_t>(i++);  // x's tiles a row tile
    const uint32_t x_col = get_arg_val<uint32_t>(i++);    // x's first channel tile
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t s_addr = get_arg_val<uint32_t>(i++);
    const uint32_t w_addr = get_arg_val<uint32_t>(i++);
    const uint32_t k_addr = get_arg_val<uint32_t>(i++);
#if PCONV_FP32_ACC
    const uint32_t rows = get_arg_val<uint32_t>(i++);
#endif
    const uint32_t tb = get_tile_size(cb_x);  // bf16 tiles throughout
    const auto x_acc = TensorAccessor(x_a, x_addr, tb);
    const auto s_acc = TensorAccessor(s_a, s_addr, tb);
    const auto w_acc = TensorAccessor(w_a, w_addr, tb);
    const auto k_acc = TensorAccessor(k_a, k_addr, tb);

    {
        cb_reserve_back(cb_k, NK);
        const uint32_t kw = get_write_ptr(cb_k);
        for (uint32_t t = 0; t < NK; t++) {
            noc_async_read_page(t, k_acc, kw + t * tb);
        }
        noc_async_read_barrier();
        cb_push_back(cb_k, NK);
    }
    for (uint32_t j = 0; j < n; j++) {
        DeviceZoneScopedN("R-ct");
        const uint32_t ct = ct0 + j;
        cb_reserve_back(cb_s, 1);
        cb_reserve_back(cb_w, NW);
        cb_reserve_back(cb_x, RT);
#if PCONV_FP32_ACC
        cb_reserve_back(cb_ns, 1);
        const uint32_t ns = get_write_ptr(cb_ns);
        noc_zero(ns, tb);
#endif
        const uint32_t sw = get_write_ptr(cb_s), ww = get_write_ptr(cb_w), xw = get_write_ptr(cb_x);
        if constexpr (STATE) {
            noc_async_read_page(ct, s_acc, sw);
        } else {
            noc_zero(sw, tb);
        }
        for (uint32_t k = 0; k < NW; k++) {
            noc_async_read_page(k * CT + ct, w_acc, ww + k * tb);
        }
        for (uint32_t rt = 0; rt < RT; rt++) {
            noc_async_read_page(rt * x_pitch + x_col + ct, x_acc, xw + rt * tb);
        }
        noc_async_read_barrier();
#if PCONV_FP32_ACC
        invalidate_l1_cache();
        if constexpr (STATE) {
            clear_padding(sw, 3);
        }
        if (rows % 32 != 0) {
            clear_padding(xw + (RT - 1) * tb, rows % 32);
        }
        copy_history(ns, sw, xw, rows, tb);
        cb_push_back(cb_ns, 1);
#endif
        cb_push_back(cb_s, 1);
        cb_push_back(cb_w, NW);
        cb_push_back(cb_x, RT);
    }
}
