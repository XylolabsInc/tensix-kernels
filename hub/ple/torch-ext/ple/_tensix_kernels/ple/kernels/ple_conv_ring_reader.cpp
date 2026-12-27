// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader (NOC 1) for ple_conv_ring_add_fused: loads const (3 FP32 tiles), sig_g (1 BF16 tile with padding zeroed),
// val_row, gamma_conv, hyper (KA BF16 tiles each), and streams conv_taps[0..3] (4 BF16 tiles per k) into cb_taps.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace {

constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t FP32_TILE_BYTES = 4096;

static inline void broadcast_row0_to_4(uint32_t tile_l1) {
    volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1);
    volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1 + 512);
    for (uint32_t r = 1; r < 4; ++r) {
        for (uint32_t w = 0; w < 8; ++w) {
            f0[r * 8 + w] = f0[w];
            f1[r * 8 + w] = f1[w];
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t KA = get_compile_time_arg_val(0);
    constexpr bool GCONV_BCAST = get_compile_time_arg_val(1) != 0;
    constexpr auto h_args = TensorAccessorArgs<2>();
    constexpr auto v_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto t0_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto t1_args = TensorAccessorArgs<t0_args.next_compile_time_args_offset()>();
    constexpr auto t2_args = TensorAccessorArgs<t1_args.next_compile_time_args_offset()>();
    constexpr auto t3_args = TensorAccessorArgs<t2_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<t3_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t v_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t g_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t0_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t2_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t3_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t_start = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, BF16_TILE_BYTES);
    const auto v_acc = TensorAccessor(v_args, v_addr, BF16_TILE_BYTES);
    const auto s_acc = TensorAccessor(s_args, s_addr, BF16_TILE_BYTES);
    const auto g_acc = TensorAccessor(g_args, g_addr, BF16_TILE_BYTES);
    const auto t0_acc = TensorAccessor(t0_args, t0_addr, BF16_TILE_BYTES);
    const auto t1_acc = TensorAccessor(t1_args, t1_addr, BF16_TILE_BYTES);
    const auto t2_acc = TensorAccessor(t2_args, t2_addr, BF16_TILE_BYTES);
    const auto t3_acc = TensorAccessor(t3_args, t3_addr, BF16_TILE_BYTES);
    const auto c_acc = TensorAccessor(c_args, c_addr, FP32_TILE_BYTES);

    constexpr uint32_t cb_const = 0, cb_sig = 1, cb_val = 2, cb_gconv = 3, cb_hyper = 4, cb_taps = 5;

    // 1. Reduction constants (3 FP32 tiles).
    cb_reserve_back(cb_const, 3);
    const uint32_t c_l1 = get_write_ptr(cb_const);
    for (uint32_t i = 0; i < 3; ++i) {
        noc_async_read_page(i, c_acc, c_l1 + i * FP32_TILE_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(cb_const, 3);

    // 2. sig_g [1, 1, 4, 1]: sanitize padding cols 1..31 and rows 4..31 to zero so matmul ignores row 1..31 of val.
    cb_reserve_back(cb_sig, 1);
    const uint32_t s_l1 = get_write_ptr(cb_sig);
    noc_async_read_page(0, s_acc, s_l1);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint16_t* sb = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(s_l1);
    uint16_t sv[4];
    for (uint32_t r = 0; r < 4; ++r) {
        sv[r] = sb[r * 16u];
    }
    volatile tt_l1_ptr uint32_t* s32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s_l1);
    for (uint32_t w = 0; w < 512; ++w) {
        s32[w] = 0;
    }
    for (uint32_t r = 0; r < 4; ++r) {
        sb[r * 16u] = sv[r];
    }
    asm volatile("fence" ::: "memory");
    TK_CB_STORE_DONE(sb + 48u);
    cb_push_back(cb_sig, 1);

    // 3. val_row [1, 1, 1, H].
    cb_reserve_back(cb_val, KA);
    const uint32_t v_l1 = get_write_ptr(cb_val);
    for (uint32_t k = 0; k < KA; ++k) {
        noc_async_read_page(t_start + k, v_acc, v_l1 + k * BF16_TILE_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(cb_val, KA);

    // 4. gamma_conv [1, 1, 4, H] (or [1, 1, 1, H] broadcast to 4 rows).
    cb_reserve_back(cb_gconv, KA);
    const uint32_t g_l1 = get_write_ptr(cb_gconv);
    for (uint32_t k = 0; k < KA; ++k) {
        noc_async_read_page(t_start + k, g_acc, g_l1 + k * BF16_TILE_BYTES);
    }
    noc_async_read_barrier();
    if constexpr (GCONV_BCAST) {
        invalidate_l1_cache();
        for (uint32_t k = 0; k < KA; ++k) {
            broadcast_row0_to_4(g_l1 + k * BF16_TILE_BYTES);
        }
        asm volatile("fence" ::: "memory");
    }
    if constexpr (KA > 0u && (GCONV_BCAST)) {
        TK_CB_STORE_DONE(g_l1 + (KA - 1u) * BF16_TILE_BYTES + 512u + 124u);
    }
    cb_push_back(cb_gconv, KA);

    // 5. hyper [1, 1, 4, H].
    cb_reserve_back(cb_hyper, KA);
    const uint32_t h_l1 = get_write_ptr(cb_hyper);
    for (uint32_t k = 0; k < KA; ++k) {
        noc_async_read_page(t_start + k, h_acc, h_l1 + k * BF16_TILE_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(cb_hyper, KA);

    // 6. Stream conv_taps[0..3] 4 tiles per k into cb_taps (8-tile double-buffered CB).
    for (uint32_t k = 0; k < KA; ++k) {
        const uint32_t t = t_start + k;
        cb_reserve_back(cb_taps, 4);
        const uint32_t p = get_write_ptr(cb_taps);
        noc_async_read_page(t, t0_acc, p + 0 * BF16_TILE_BYTES);
        noc_async_read_page(t, t1_acc, p + 1 * BF16_TILE_BYTES);
        noc_async_read_page(t, t2_acc, p + 2 * BF16_TILE_BYTES);
        noc_async_read_page(t, t3_acc, p + 3 * BF16_TILE_BYTES);
        noc_async_read_barrier();
        cb_push_back(cb_taps, 4);
    }
}
