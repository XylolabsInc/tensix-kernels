// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"

#include "batch_prep_buffers.h"

void kernel_main() {
    constexpr uint32_t nt = get_compile_time_arg_val(0);
    const uint32_t count = get_arg_val<uint32_t>(0);
    const uint32_t x = get_arg_val<uint32_t>(1);
    const uint32_t y = get_arg_val<uint32_t>(2);
    const uint32_t transfer = get_write_ptr(cb_bridge);
    const uint64_t ready = get_noc_addr(x, y, get_semaphore(0));
    for (uint32_t i = 0; i < count; ++i) {
        cb_wait_front(cb_norm, nt);
        const uint32_t target = transfer + i * nt * tile_bytes;
        noc_async_write(get_read_ptr(cb_norm), get_noc_addr(x, y, target), nt * tile_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(ready, 1);
        cb_pop_front(cb_norm, nt);
    }
    noc_async_atomic_barrier();
}
