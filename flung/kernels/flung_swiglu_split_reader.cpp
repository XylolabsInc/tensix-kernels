// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// flung_swiglu_split_reader.cpp: reads paired gate [0..NT-1] and up [NT..2*NT-1] tiles of [B, C, sq, 2*H]
// bfloat16 TILE inputs into CB 0 (gate) and CB 1 (up).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace fsg {
constexpr uint32_t cb_g = 0;
constexpr uint32_t cb_u = 1;
constexpr uint32_t PAIR_BLK = 2;
}  // namespace fsg

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr auto in_args = TensorAccessorArgs<1>();

    const uint32_t in_addr = get_arg_val<uint32_t>(0);
    const uint32_t t_start = get_arg_val<uint32_t>(1);
    const uint32_t t_count = get_arg_val<uint32_t>(2);

    const uint32_t tb = get_tile_size(fsg::cb_g);
    const auto ina = TensorAccessor(in_args, in_addr, tb);
    constexpr uint32_t IN_STRIDE = 2 * NT;

    for (uint32_t done = 0; done < t_count;) {
        const uint32_t n = (t_count - done < fsg::PAIR_BLK) ? (t_count - done) : fsg::PAIR_BLK;
        cb_reserve_back(fsg::cb_g, n);
        cb_reserve_back(fsg::cb_u, n);
        uint32_t lg = get_write_ptr(fsg::cb_g);
        uint32_t lu = get_write_ptr(fsg::cb_u);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t idx = t_start + done + k;
            const uint32_t tr = idx / NT;
            const uint32_t tc = idx - tr * NT;
            const uint32_t base = tr * IN_STRIDE + tc;
            noc_async_read(ina.get_noc_addr(base), lg, tb);
            noc_async_read(ina.get_noc_addr(base + NT), lu, tb);
            lg += tb;
            lu += tb;
        }
        noc_async_read_barrier();
        cb_push_back(fsg::cb_g, n);
        cb_push_back(fsg::cb_u, n);
        done += n;
    }
}
