// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of gated_join (prep.py): per output tile, y = o * sigmoid(g) with o and g from the reader (bf16, exact in
// Dst), the sigmoid and the product on the SFPU in fp32, rounded to bf16 to nearest once (tk::round_full). Rows past
// the tokens are zero in o, so they stay zero.
#include "dense_ops.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_o = 0, cb_g = 1, cb_y = 16;

ALWI void load(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(cb_o, cb_g, cb_y);
    pack_reconfig_data_format(cb_y);
    for (uint32_t i = 0; i < n; i++) {
        cb_wait_front(cb_o, 1);
        cb_wait_front(cb_g, 1);
        cb_reserve_back(cb_y, 1);
        tile_regs_acquire();
        load(cb_o, 0, 0);
        load(cb_g, 0, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();  // an SFPU init; the round is a plain unary SFPU op
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_y);
        tile_regs_release();
        cb_push_back(cb_y, 1);
        cb_pop_front(cb_o, 1);
        cb_pop_front(cb_g, 1);
    }
}
