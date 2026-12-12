// SPDX-License-Identifier: Apache-2.0
// Clean-room 0-semaphore multicore Reader for MHC collapse (HAS_BRANCH=0) and fused inject (HAS_BRANCH=1).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr bool HAS_BRANCH = get_compile_time_arg_val(0) != 0;
    constexpr auto a_args = TensorAccessorArgs<1>();
    constexpr auto h_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    uint32_t arg = 0;
    const uint32_t a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t h_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t p_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t b_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t t0 = get_arg_val<uint32_t>(arg++);
    const uint32_t n_own = get_arg_val<uint32_t>(arg++);

    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t cb_a = 0, cb_h = 1;
    const auto a_acc = TensorAccessor(a_args, a_addr, BF_TILE);
    const auto h_acc = TensorAccessor(h_args, h_addr, BF_TILE);

    // Load A tile(s): tile 0 = pre_row (or comb_t); tile 1 (if HAS_BRANCH) = post_col
    constexpr uint32_t NA = HAS_BRANCH ? 2u : 1u;
    cb_reserve_back(cb_a, NA);
    const uint32_t la = get_write_ptr(cb_a);
    noc_async_read_page(0, a_acc, la);
    if constexpr (HAS_BRANCH) {
        const auto p_acc = TensorAccessor(p_args, p_addr, BF_TILE);
        noc_async_read_page(0, p_acc, la + BF_TILE);
    }
    noc_async_read_barrier();
    cb_push_back(cb_a, NA);

    if constexpr (HAS_BRANCH) {
        const auto b_acc = TensorAccessor(b_args, b_addr, BF_TILE);
        for (uint32_t i = 0; i < n_own; ++i) {
            cb_reserve_back(cb_h, 2);
            const uint32_t lh = get_write_ptr(cb_h);
            noc_async_read_page(t0 + i, h_acc, lh);
            noc_async_read_page(t0 + i, b_acc, lh + BF_TILE);
            noc_async_read_barrier();
            cb_push_back(cb_h, 2);
        }
    } else {
        for (uint32_t i = 0; i < n_own; ++i) {
            cb_reserve_back(cb_h, 1);
            const uint32_t lh = get_write_ptr(cb_h);
            noc_async_read_page(t0 + i, h_acc, lh);
            noc_async_read_barrier();
            cb_push_back(cb_h, 1);
        }
    }
}
