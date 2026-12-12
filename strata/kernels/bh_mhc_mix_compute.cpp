// SPDX-License-Identifier: Apache-2.0
// Clean-room 0-semaphore FPU Compute for MHC collapse (pre @ hyper) and fused inject (comb_t @ hyper + post @ branch).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"

void kernel_main() {
    constexpr bool HAS_BRANCH = get_compile_time_arg_val(0) != 0;
    const uint32_t n_own = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_a = 0, cb_h = 1, cb_out = 16;
    constexpr uint32_t NA = HAS_BRANCH ? 2u : 1u;

    compute_kernel_hw_startup(cb_h, cb_a, cb_out);
    matmul_init(cb_a, cb_h, 0);
    cb_wait_front(cb_a, NA);

    for (uint32_t i = 0; i < n_own; ++i) {
        cb_wait_front(cb_h, NA);
        tile_regs_acquire();
        matmul_tiles(cb_a, cb_h, 0, 0, 0);
        if constexpr (HAS_BRANCH) {
            matmul_tiles(cb_a, cb_h, 1, 1, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        cb_push_back(cb_out, 1);
        tile_regs_release();
        cb_pop_front(cb_h, NA);
    }
    cb_pop_front(cb_a, NA);
}
