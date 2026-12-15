// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// flung_swiglu_split_writer.cpp: writes fused SwiGLU output tiles from CB 16 to [B, C, sq, H] bfloat16 TILE.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace fsg {
constexpr uint32_t cb_out = 16;
constexpr uint32_t PAIR_BLK = 2;
}  // namespace fsg

void kernel_main() {
    constexpr auto out_args = TensorAccessorArgs<0>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t t_start = get_arg_val<uint32_t>(1);
    const uint32_t t_count = get_arg_val<uint32_t>(2);

    const uint32_t tb = get_tile_size(fsg::cb_out);
    const auto outa = TensorAccessor(out_args, out_addr, tb);

    for (uint32_t done = 0; done < t_count;) {
        const uint32_t n = (t_count - done < fsg::PAIR_BLK) ? (t_count - done) : fsg::PAIR_BLK;
        cb_wait_front(fsg::cb_out, n);
        uint32_t l1 = get_read_ptr(fsg::cb_out);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write(l1, outa.get_noc_addr(t_start + done + k), tb);
            l1 += tb;
        }
        noc_async_write_barrier();
        cb_pop_front(fsg::cb_out, n);
        done += n;
    }
}
