// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of moe_grouped.combine_sum (moe_grouped.py): per output tile its Q float32 partials (c_0, unpacked to dest
// as float32: the program sets UnpackToDestFp32 on c_0) into dest 0 .. Q - 1, summed on the SFPU in partial order
// (acc = t0; acc = acc + t1; ...) into dest 0, packed once to bf16 (c_16).

#include "dense_ops.h"

constexpr uint32_t cb_in = 0, cb_out = 16;

void kernel_main() {
    constexpr uint32_t Q = get_compile_time_arg_val(0);
    constexpr uint32_t C = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    static_assert(Q >= 1 && Q <= 8, "moe_grouped combine: at most 8 partials");
    const uint32_t core = get_arg_val<uint32_t>(0);
    tk::unary_like_init(cb_in, cb_in, cb_out);
    for (uint32_t o = core; o < NT; o += C) {
        cb_wait_front(cb_in, Q);
        tile_regs_acquire();
        tk::copy_init(cb_in);
        for (uint32_t q = 0; q < Q; ++q) {
            copy_tile(cb_in, q, q);
        }
        add_binary_tile_init();
        for (uint32_t q = 1; q < Q; ++q) {
            add_binary_tile(0, q, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, 1);
        pack_tile(0, cb_out);
        tile_regs_release();
        cb_push_back(cb_out, 1);
        tk::pop(cb_in, Q);
    }
}
