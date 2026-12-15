// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer (NOC 1) for mhc_pre (INJECT=0) and mhc_inject_pre (INJECT=1):
// 1. Preloads KA tiles of gamma into cb_gamma and 2 tiles of FP32 reduction constants into cb_const on NOC 1 in
//    parallel with Reader's NOC 0 preload.
// 2. When INJECT=1, streams cb_hdram (h_out) asynchronously to DRAM/L1 while RMSNorm executes.
// 3. Writes KA tiles of cb_out to normed.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_gamma = 3, cb_const = 4;
constexpr uint32_t cb_out = 16, cb_hdram = 17;
constexpr uint32_t TB = 2048;
constexpr uint32_t FB = 4096;

void kernel_main() {
    constexpr uint32_t KA = get_compile_time_arg_val(0);
    constexpr bool INJECT = get_compile_time_arg_val(1) != 0;
    constexpr auto g_args = TensorAccessorArgs<2>();
    constexpr auto c_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto ho_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t g_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ho_addr = get_arg_val<uint32_t>(a++);

    const auto g_acc = TensorAccessor(g_args, g_addr, TB);
    const auto c_acc = TensorAccessor(c_args, c_addr, FB);

    // Preload gamma and 2-tile FP32 reduction constants on NOC 1.
    cb_reserve_back(cb_gamma, KA);
    cb_reserve_back(cb_const, 2);
    const uint32_t lg = get_write_ptr(cb_gamma);
    const uint32_t lc = get_write_ptr(cb_const);
    for (uint32_t t = 0; t < KA; ++t) {
        noc_async_read_page(tile0 + t, g_acc, lg + t * TB);
    }
    noc_async_read_page(0, c_acc, lc);
    noc_async_read_page(1, c_acc, lc + FB);
    noc_async_read_barrier();
    cb_push_back(cb_gamma, KA);
    cb_push_back(cb_const, 2);

    if constexpr (INJECT) {
        const auto ho_acc = TensorAccessor(ho_args, ho_addr, TB);
        cb_wait_front(cb_hdram, KA);
        const uint32_t lho = get_read_ptr(cb_hdram);
        for (uint32_t t = 0; t < KA; ++t) {
            noc_async_write_page(tile0 + t, ho_acc, lho + t * TB);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_hdram, KA);
    }

    const auto o_acc = TensorAccessor(o_args, o_addr, TB);
    cb_wait_front(cb_out, KA);
    const uint32_t lo = get_read_ptr(cb_out);
    for (uint32_t t = 0; t < KA; ++t) {
        noc_async_write_page(tile0 + t, o_acc, lo + t * TB);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, KA);
}
