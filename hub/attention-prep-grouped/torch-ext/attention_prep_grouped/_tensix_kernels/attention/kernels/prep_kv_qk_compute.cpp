// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Q/K compute of attention/prep_kv.py: HiFi4 FP32-accumulated head RMSNorm + partial RoPE
// (tiles 0..RT-1 rotated, RT..DT-1 passed through) -> cb_out (bf16), plus optional BFP8_b pack
// into cb_b8 for K cores when PREP_KV_K_BFP8 is defined.

#pragma GCC optimize("O2")

#include "dense_ops.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/negative.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

namespace apkv {
constexpr uint32_t cb_x = 0, cb_one = 1, cb_w = 2, cb_cos = 3, cb_sin = 4;
constexpr uint32_t cb_sq = 5, cb_part = 6, cb_r = 7, cb_y1 = 8, cb_y2 = 9, cb_nsin = 10;
constexpr uint32_t cb_out = 16, cb_b8 = 17;
}  // namespace apkv

void kernel_main() {
    constexpr uint32_t INV_D = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t DT = get_compile_time_arg_val(2);
    constexpr uint32_t RT = get_compile_time_arg_val(3);
    constexpr uint32_t HALF = RT / 2;

    compute_kernel_hw_startup(apkv::cb_x, apkv::cb_x, apkv::cb_sq);
    cb_wait_front(apkv::cb_x, DT);
    cb_wait_front(apkv::cb_one, 1);
    cb_wait_front(apkv::cb_w, DT);
    cb_wait_front(apkv::cb_cos, RT);
    cb_wait_front(apkv::cb_sin, RT);

    // 1. Row sum of squares
    cb_reserve_back(apkv::cb_sq, DT);
    mul_init(apkv::cb_x, apkv::cb_x);
#ifdef PREP_KV_BATCH4
    for (uint32_t t0 = 0; t0 < DT; t0 += 4u) {
        const uint32_t m = (DT - t0 < 4u) ? (DT - t0) : 4u;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles(apkv::cb_x, apkv::cb_x, t0 + d, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, apkv::cb_sq);
        }
        tile_regs_release();
    }
#else
    for (uint32_t t = 0; t < DT; ++t) {
        tile_regs_acquire();
        mul_tiles(apkv::cb_x, apkv::cb_x, t, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, apkv::cb_sq);
        tile_regs_release();
    }
#endif
    cb_push_back(apkv::cb_sq, DT);
    cb_wait_front(apkv::cb_sq, DT);
    cb_reserve_back(apkv::cb_part, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(apkv::cb_sq, apkv::cb_one, apkv::cb_part);
    tile_regs_acquire();
    for (uint32_t t = 0; t < DT; ++t) {
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(apkv::cb_sq, apkv::cb_one, t, 0, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, apkv::cb_part);
    tile_regs_release();
    reduce_uninit();
    cb_push_back(apkv::cb_part, 1);
#ifndef PREP_KV_BATCH4
    cb_pop_front(apkv::cb_sq, DT);
#endif

    // 2. r = rsqrt(sum / head_dim + eps)
    cb_wait_front(apkv::cb_part, 1);
    cb_reserve_back(apkv::cb_r, 1);
    tile_regs_acquire();
    copy_init(apkv::cb_part);
    copy_tile(apkv::cb_part, 0, 0);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, INV_D);
    add_unary_tile(0, EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, apkv::cb_r);
    tile_regs_release();
    cb_push_back(apkv::cb_r, 1);
#ifndef PREP_KV_BATCH4
    cb_pop_front(apkv::cb_part, 1);
#endif

    // 3. Y = (X * r) * w
    cb_wait_front(apkv::cb_r, 1);
    cb_reserve_back(apkv::cb_y1, DT);
    mul_bcast_cols_init(apkv::cb_x, apkv::cb_r);
#ifdef PREP_KV_BATCH4
    for (uint32_t t0 = 0; t0 < DT; t0 += 4u) {
        const uint32_t m = (DT - t0 < 4u) ? (DT - t0) : 4u;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles_bcast_cols(apkv::cb_x, apkv::cb_r, t0 + d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, apkv::cb_y1);
        }
        tile_regs_release();
    }
#else
    for (uint32_t t = 0; t < DT; ++t) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(apkv::cb_x, apkv::cb_r, t, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, apkv::cb_y1);
        tile_regs_release();
    }
#endif
    cb_push_back(apkv::cb_y1, DT);
    cb_wait_front(apkv::cb_y1, DT);
    cb_reserve_back(apkv::cb_y2, DT);
    mul_bcast_rows_init(apkv::cb_y1, apkv::cb_w);
#ifdef PREP_KV_BATCH4
    for (uint32_t t0 = 0; t0 < DT; t0 += 4u) {
        const uint32_t m = (DT - t0 < 4u) ? (DT - t0) : 4u;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            mul_tiles_bcast_rows(apkv::cb_y1, apkv::cb_w, t0 + d, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, apkv::cb_y2);
        }
        tile_regs_release();
    }
#else
    for (uint32_t t = 0; t < DT; ++t) {
        tile_regs_acquire();
        mul_tiles_bcast_rows(apkv::cb_y1, apkv::cb_w, t, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, apkv::cb_y2);
        tile_regs_release();
    }
#endif
    cb_push_back(apkv::cb_y2, DT);
#ifndef PREP_KV_BATCH4
    cb_pop_front(apkv::cb_y1, DT);
    cb_pop_front(apkv::cb_x, DT);
    cb_pop_front(apkv::cb_w, DT);
#endif

    // 4. Partial RoPE on tiles 0..RT-1 + passthrough RT..DT-1 -> cb_out (bf16)
    cb_wait_front(apkv::cb_y2, DT);
    cb_reserve_back(apkv::cb_out, DT);
    cb_reserve_back(apkv::cb_nsin, HALF);
    for (uint32_t j = 0; j < HALF; ++j) {
        tile_regs_acquire();
        copy_init(apkv::cb_sin);
        copy_tile(apkv::cb_sin, j, 0);
        negative_tile_init();
        negative_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, apkv::cb_nsin);
        tile_regs_release();
    }
    cb_push_back(apkv::cb_nsin, HALF);
    cb_wait_front(apkv::cb_nsin, HALF);
    for (uint32_t t = 0; t < RT; ++t) {
        tile_regs_acquire();
        mul_bcast_rows_init(apkv::cb_y2, apkv::cb_cos);
        mul_tiles_bcast_rows(apkv::cb_y2, apkv::cb_cos, t, t, 0);
        if (t < HALF) {
            mul_tiles_bcast_rows(apkv::cb_y2, apkv::cb_nsin, t + HALF, t, 1);
        } else {
            mul_tiles_bcast_rows(apkv::cb_y2, apkv::cb_sin, t - HALF, t, 1);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, apkv::cb_out);
        tile_regs_release();
    }
#ifndef PREP_KV_BATCH4
    cb_pop_front(apkv::cb_nsin, HALF);
#endif
#ifdef PREP_KV_BATCH4
    copy_init(apkv::cb_y2);
    for (uint32_t t0 = RT; t0 < DT; t0 += 4u) {
        const uint32_t m = (DT - t0 < 4u) ? (DT - t0) : 4u;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            copy_tile(apkv::cb_y2, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, apkv::cb_out);
        }
        tile_regs_release();
    }
#else
    for (uint32_t t = RT; t < DT; ++t) {
        tile_regs_acquire();
        copy_init(apkv::cb_y2);
        copy_tile(apkv::cb_y2, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, apkv::cb_out);
        tile_regs_release();
    }
#endif
    cb_push_back(apkv::cb_out, DT);
#ifndef PREP_KV_BATCH4
    cb_pop_front(apkv::cb_r, 1);
    cb_pop_front(apkv::cb_y2, DT);
    cb_pop_front(apkv::cb_cos, RT);
    cb_pop_front(apkv::cb_sin, RT);
    cb_pop_front(apkv::cb_one, 1);
#endif

#if defined(PREP_KV_K_BFP8)
    cb_wait_front(apkv::cb_out, DT);
    cb_reserve_back(apkv::cb_b8, DT);
    reconfig_data_format_srca(apkv::cb_out);
    pack_reconfig_data_format(apkv::cb_b8);
    copy_init(apkv::cb_out);
#ifdef PREP_KV_BATCH4
    for (uint32_t t0 = 0; t0 < DT; t0 += 4u) {
        const uint32_t m = (DT - t0 < 4u) ? (DT - t0) : 4u;
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; ++d) {
            copy_tile(apkv::cb_out, t0 + d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; ++d) {
            pack_tile(d, apkv::cb_b8);
        }
        tile_regs_release();
    }
#else
    for (uint32_t t = 0; t < DT; ++t) {
        tile_regs_acquire();
        copy_tile(apkv::cb_out, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, apkv::cb_b8);
        tile_regs_release();
    }
#endif
    cb_push_back(apkv::cb_b8, DT);
    cb_pop_front(apkv::cb_out, DT);
#endif

#ifdef PREP_KV_BATCH4
    cb_pop_front(apkv::cb_sq, DT);
    cb_pop_front(apkv::cb_part, 1);
    cb_pop_front(apkv::cb_y1, DT);
    cb_pop_front(apkv::cb_x, DT);
    cb_pop_front(apkv::cb_w, DT);
    cb_pop_front(apkv::cb_nsin, HALF);
    cb_pop_front(apkv::cb_r, 1);
    cb_pop_front(apkv::cb_y2, DT);
    cb_pop_front(apkv::cb_cos, RT);
    cb_pop_front(apkv::cb_sin, RT);
    cb_pop_front(apkv::cb_one, 1);
#endif
}
