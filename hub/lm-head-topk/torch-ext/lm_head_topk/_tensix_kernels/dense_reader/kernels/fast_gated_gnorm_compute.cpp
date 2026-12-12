// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Compute of dense_reader/fast_rmsnorm.py (gated_group_rmsnorm): exact FP32 y * silu(z),
// group RMSNorm over NP packed tiles via HiFi4 matmuls with ones and FP32 rsqrt, and scaling
// by gamma weight w before rounding once to BF16.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/eltwise_unary/activations.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

constexpr uint32_t cb_py = 0, cb_pz = 1, cb_pw = 2, cb_one = 4;
constexpr uint32_t cb_gated = 5, cb_sq = 6, cb_rsum = 7, cb_f = 8, cb_out = 16;

ALWI void load_cb(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}

void kernel_main() {
    constexpr uint32_t NP = get_compile_time_arg_val(0);

    const uint32_t eps_bits = get_arg_val<uint32_t>(0);
    const uint32_t inv_g_bits = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_pz, cb_py, cb_gated);
    cb_wait_front(cb_py, NP);
    cb_wait_front(cb_pz, NP);
    cb_wait_front(cb_one, 1);

    // 1. gated = y * silu(z) in FP32 -> cb_gated (NP FP32 tiles)
    cb_reserve_back(cb_gated, NP);
    pack_reconfig_data_format(cb_gated);
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        load_cb(cb_pz, p, 0);
        silu_tile_init();
        silu_tile(0);
        load_cb(cb_py, p, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_gated);
        tile_regs_release();
    }
    cb_push_back(cb_gated, NP);
    cb_pop_front(cb_py, NP);
    cb_pop_front(cb_pz, NP);

    // 2. sq = gated * gated in FP32 -> cb_sq (NP FP32 tiles)
    cb_wait_front(cb_gated, NP);
    cb_reserve_back(cb_sq, NP);
    pack_reconfig_data_format(cb_sq);
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        load_cb(cb_gated, p, 0);
        load_cb(cb_gated, p, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    cb_push_back(cb_sq, NP);

    // 3. Row sums: sum_p (cb_sq[p] @ cb_one) -> cb_rsum (1 FP32 tile)
    cb_wait_front(cb_sq, NP);
    cb_reserve_back(cb_rsum, 1);
    pack_reconfig_data_format(cb_rsum);
    reconfig_data_format(cb_one, cb_sq);
    matmul_init(cb_sq, cb_one, 0);
    tile_regs_acquire();
    for (uint32_t p = 0; p < NP; ++p) {
        matmul_tiles(cb_sq, cb_one, p, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_rsum);
    tile_regs_release();
    cb_push_back(cb_rsum, 1);
    cb_pop_front(cb_sq, NP);

    // 4. Column sum -> inv_rms = rsqrt(mean(sq) + eps) -> cb_f (1 FP32 tile)
    cb_wait_front(cb_rsum, 1);
    cb_reserve_back(cb_f, 1);
    pack_reconfig_data_format(cb_f);
    reconfig_data_format(cb_rsum, cb_one);
    matmul_init(cb_one, cb_rsum, 0);
    tile_regs_acquire();
    matmul_tiles(cb_one, cb_rsum, 0, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_g_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_f);
    tile_regs_release();
    cb_push_back(cb_f, 1);
    cb_pop_front(cb_rsum, 1);
    cb_pop_front(cb_one, 1);

    // 5. Scale gated * inv_rms * w in FP32 and round once to BF16 -> cb_out (NP BF16 tiles)
    cb_wait_front(cb_f, 1);
    cb_wait_front(cb_pw, NP);
    cb_reserve_back(cb_out, NP);
    pack_reconfig_data_format(cb_out);
    for (uint32_t p = 0; p < NP; ++p) {
        tile_regs_acquire();
        load_cb(cb_gated, p, 0);
        load_cb(cb_f, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        load_cb(cb_pw, p, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        binop_with_scalar_tile_init();
        tk::round_full(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
    }
    cb_push_back(cb_out, NP);
    cb_pop_front(cb_f, 1);
    cb_pop_front(cb_gated, NP);
    cb_pop_front(cb_pw, NP);
}
