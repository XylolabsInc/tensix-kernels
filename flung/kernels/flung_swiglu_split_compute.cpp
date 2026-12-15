// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// flung_swiglu_split_compute.cpp: computes silu(gate) * up in FP32 destination registers for pairs of tiles.

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/compute_kernel_hw_startup.h"

namespace fsg {
constexpr uint32_t cb_g = 0;
constexpr uint32_t cb_u = 1;
constexpr uint32_t cb_out = 16;
constexpr uint32_t PAIR_BLK = 2;
}  // namespace fsg

void kernel_main() {
    const uint32_t t_count = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(fsg::cb_g, fsg::cb_out);

    for (uint32_t done = 0; done < t_count;) {
        const uint32_t n = (t_count - done < fsg::PAIR_BLK) ? (t_count - done) : fsg::PAIR_BLK;
        cb_wait_front(fsg::cb_g, n);
        cb_wait_front(fsg::cb_u, n);

        tile_regs_acquire();
        copy_init(fsg::cb_g);
        for (uint32_t p = 0; p < n; ++p) {
            copy_tile(fsg::cb_g, p, 2 * p);
        }
        copy_init(fsg::cb_u);
        for (uint32_t p = 0; p < n; ++p) {
            copy_tile(fsg::cb_u, p, 2 * p + 1);
        }
        silu_tile_init();
        for (uint32_t p = 0; p < n; ++p) {
            silu_tile(2 * p);
        }
        mul_binary_tile_init();
        for (uint32_t p = 0; p < n; ++p) {
            mul_binary_tile(2 * p, 2 * p + 1, p);
        }
        tile_regs_commit();
        tile_regs_wait();

        cb_reserve_back(fsg::cb_out, n);
        for (uint32_t p = 0; p < n; ++p) {
            pack_tile(p, fsg::cb_out);
        }
        tile_regs_release();
        cb_push_back(fsg::cb_out, n);

        cb_pop_front(fsg::cb_g, n);
        cb_pop_front(fsg::cb_u, n);
        done += n;
    }
}
