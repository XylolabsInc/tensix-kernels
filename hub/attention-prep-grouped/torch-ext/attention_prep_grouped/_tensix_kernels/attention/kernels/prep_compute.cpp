// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of attention_prep (prep.py), one head group of one token (heads in rows of cb_x's NT tiles):
// - NORM: the squares of every tile (bf16 times bf16, exact in fp32) into cb_sq; their row sums, tile 0 first,
//   accumulated in fp32 Dst by the matmul with a ones tile (every column holds its row's sum); times 1 / D, plus eps,
//   rsqrt (the SFPU, fp32) into cb_f; then per own tile y = x * f * w on the SFPU in fp32 into cb_y (fp32).
// - Per own tile: the rotation (rotary tiles: y_t c - y_p s for the first half, y_t c + y_p s for the second, the
//   partner p R / 64 tiles away, products and sum on the SFPU in fp32) or y as it is; rounded to bf16 to nearest once
//   (tk::round_full) and packed to cb_out.
// Without NORM, y is x itself (cb_x). The own tiles are the column split's share, ordered as prep_reader.cpp orders
// them: pairs pa .. pb - 1, their partners, then singles sa .. sb - 1.
#include "dense_ops.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_x = 0, cb_w = 1, cb_cos = 2, cb_sin = 3, cb_one = 4, cb_sq = 5, cb_f = 6, cb_y = 7;
constexpr uint32_t cb_out = 16;

// Copy tile i of cb into Dst d (the unpacker set up for cb's format and its unpack-to-dest mode).
ALWI void load(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    const uint32_t pa = get_arg_val<uint32_t>(0);
    const uint32_t pb = get_arg_val<uint32_t>(1);
    const uint32_t sa = get_arg_val<uint32_t>(2);
    const uint32_t sb = get_arg_val<uint32_t>(3);
    const uint32_t NT = get_arg_val<uint32_t>(4);
    const uint32_t RT = get_arg_val<uint32_t>(5);
    const bool norm = get_arg_val<uint32_t>(6) != 0;
    const uint32_t eps = get_arg_val<uint32_t>(7);
    const uint32_t inv_d = get_arg_val<uint32_t>(8);
    const uint32_t np = pb - pa;
    const uint32_t m = 2 * np + (sb - sa);
    auto tile_of = [&](uint32_t i) -> uint32_t {
        return i < np ? pa + i : (i < 2 * np ? pa + RT / 2 + (i - np) : sa + (i - 2 * np));
    };

    compute_kernel_hw_startup(cb_x, cb_x, cb_sq);
    cb_wait_front(cb_x, NT);
    if (norm) {
        // squares, fp32
        cb_reserve_back(cb_sq, NT);
        pack_reconfig_data_format(cb_sq);
        reconfig_data_format(cb_x, cb_x);
        mul_init(cb_x, cb_x);
        for (uint32_t t = 0; t < NT; t++) {
            tile_regs_acquire();
            mul_tiles(cb_x, cb_x, t, t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sq);
            tile_regs_release();
        }
        cb_push_back(cb_sq, NT);
        // row sums (sq @ ones, accumulated over the tiles), then (sum / D + eps)^(-1/2)
        cb_wait_front(cb_sq, NT);
        cb_wait_front(cb_one, 1);
        cb_reserve_back(cb_f, 1);
        pack_reconfig_data_format(cb_f);
        reconfig_data_format(cb_one, cb_sq);  // the matmul: in0 -> srcB, in1 -> srcA
        matmul_init(cb_sq, cb_one, 0);
        tile_regs_acquire();
        for (uint32_t t = 0; t < NT; t++) {
            matmul_tiles(cb_sq, cb_one, t, 0, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_d);
        add_unary_tile(0, eps);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_f);
        tile_regs_release();
        cb_push_back(cb_f, 1);
        cb_pop_front(cb_sq, NT);
        cb_pop_front(cb_one, 1);
        // y = x * f * w per own tile, fp32
        cb_wait_front(cb_f, 1);
        cb_wait_front(cb_w, m);
        cb_reserve_back(cb_y, m);
        pack_reconfig_data_format(cb_y);
        for (uint32_t i = 0; i < m; i++) {
            tile_regs_acquire();
            load(cb_x, tile_of(i), 0);
            load(cb_f, 0, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            load(cb_w, i, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_y);
            tile_regs_release();
        }
        cb_push_back(cb_y, m);
        cb_pop_front(cb_f, 1);
        cb_pop_front(cb_w, m);
        cb_wait_front(cb_y, m);
    }
    const uint32_t ys = norm ? cb_y : cb_x;
    auto y_of = [&](uint32_t i) -> uint32_t { return norm ? i : tile_of(i); };
    const bool rot = RT != 0 && np != 0;
    if (rot) {
        cb_wait_front(cb_cos, 2 * np);
        cb_wait_front(cb_sin, 2 * np);
    }
    cb_reserve_back(cb_out, m);
    pack_reconfig_data_format(cb_out);
    for (uint32_t i = 0; i < m; i++) {
        tile_regs_acquire();
        load(ys, y_of(i), 0);
        if (rot && i < 2 * np) {
            const uint32_t j = i < np ? i + np : i - np;  // the partner
            load(cb_cos, i, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);  // y_t c
            load(ys, y_of(j), 2);
            load(cb_sin, i, 3);
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);  // y_p s
            if (i < np) {
                sub_binary_tile_init();
                sub_binary_tile(0, 2, 0);
            } else {
                add_binary_tile_init();
                add_binary_tile(0, 2, 0);
            }
        }
        binop_with_scalar_tile_init();  // an SFPU init; the round is a plain unary SFPU op
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, m);
    if (rot) {
        cb_pop_front(cb_cos, 2 * np);
        cb_pop_front(cb_sin, 2 * np);
    }
    if (norm) {
        cb_pop_front(cb_y, m);
    }
    cb_pop_front(cb_x, NT);
}
