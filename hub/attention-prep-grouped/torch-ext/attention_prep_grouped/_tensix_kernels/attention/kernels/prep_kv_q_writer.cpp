// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Q writer of attention/prep_kv.py: writes the DT normalized and rotated Q tiles directly to q_out.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_out = 16;
    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const uint32_t o_addr = get_arg_val<uint32_t>(0);
    const uint32_t tb = get_tile_size(cb_out);
    const auto oa = TensorAccessor(o_args, o_addr, tb);
    cb_wait_front(cb_out, DT);
    const uint32_t lo = get_read_ptr(cb_out);
    for (uint32_t t = 0; t < DT; ++t) {
        noc_async_write_page(t, oa, lo + t * tb);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, DT);
}
