// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of gated_join (prep.py): output tiles c0 .. c1 - 1 of y, from the compute (cb_y) or, with no gate, the
// reader's joined tiles (cb_o) as they are.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_o = 0, cb_y = 16;
constexpr uint32_t TB = 2048;

void kernel_main() {
    constexpr auto y_args = TensorAccessorArgs<0>();
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t c0 = get_arg_val<uint32_t>(1);
    const uint32_t c1 = get_arg_val<uint32_t>(2);
    const uint32_t plain = get_arg_val<uint32_t>(3);
    const uint32_t cb = plain ? cb_o : cb_y;
    const auto y_acc = TensorAccessor(y_args, y_addr, TB);
    for (uint32_t c = c0; c < c1; c++) {
        cb_wait_front(cb, 1);
        noc_async_write_page(c, y_acc, get_read_ptr(cb));
        noc_async_write_barrier();
        cb_pop_front(cb, 1);
    }
}
