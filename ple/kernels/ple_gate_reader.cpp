// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader (NOC 1) for ple_gate_fused: loads the 3 FP32 reduction constant tiles (ones, 1/H, 1/sqrt(H)),
// hyper [1, 1, 4, H], unflattens key_flat [1, 1, 1, 4*H] into [4, H], and loads gamma_key / gamma_query
// (broadcasting row 0 across rows 0..3 if passed as [1, 1, 1, H]).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace {

constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t FP32_TILE_BYTES = 4096;

static inline void broadcast_row0_to_4(uint32_t tile_l1) {
    volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1);
    volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile_l1 + 512);
    for (uint32_t r = 1; r < 4; ++r) {
        for (uint32_t w = 0; w < 8; ++w) {
            f0[r * 8 + w] = f0[w];
            f1[r * 8 + w] = f1[w];
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr uint32_t WT = get_compile_time_arg_val(0);
    constexpr uint32_t KA = get_compile_time_arg_val(1);
    constexpr bool GK_BCAST = get_compile_time_arg_val(2) != 0;
    constexpr bool GQ_BCAST = get_compile_time_arg_val(3) != 0;
    constexpr auto k_args = TensorAccessorArgs<4>();
    constexpr auto q_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<gk_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t k_addr = get_arg_val<uint32_t>(a++);
    const uint32_t q_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gk_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gq_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t_start = get_arg_val<uint32_t>(a++);

    const auto k_acc = TensorAccessor(k_args, k_addr, BF16_TILE_BYTES);
    const auto q_acc = TensorAccessor(q_args, q_addr, BF16_TILE_BYTES);
    const auto gk_acc = TensorAccessor(gk_args, gk_addr, BF16_TILE_BYTES);
    const auto gq_acc = TensorAccessor(gq_args, gq_addr, BF16_TILE_BYTES);
    const auto c_acc = TensorAccessor(c_args, c_addr, FP32_TILE_BYTES);

    constexpr uint32_t cb_const = 0, cb_k = 1, cb_q = 2, cb_gk = 3, cb_gq = 4, cb_kraw = 5;

    // 1. Reduction constants (3 FP32 tiles: ones, 1/H, 1/sqrt(H)).
    cb_reserve_back(cb_const, 3);
    const uint32_t c_l1 = get_write_ptr(cb_const);
    for (uint32_t i = 0; i < 3; ++i) {
        noc_async_read_page(i, c_acc, c_l1 + i * FP32_TILE_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(cb_const, 3);

    // 2. Unflatten key_flat [1, 1, 1, 4*H] into [4, H] for local tiles [t_start, t_start + KA).
    cb_reserve_back(cb_k, KA);
    cb_reserve_back(cb_kraw, 8);
    const uint32_t k_l1 = get_write_ptr(cb_k);
    const uint32_t kraw_l1 = get_write_ptr(cb_kraw);  // 8 slots * 64 B: 4 streams * (face0 row0, face1 row0)
    for (uint32_t k = 0; k < KA; ++k) {
        const uint32_t t = t_start + k;
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t src_tile = s * WT + t;
            noc_async_read(k_acc.get_noc_addr(src_tile, 0), kraw_l1 + (s * 2) * 64, 64);
            noc_async_read(k_acc.get_noc_addr(src_tile, 512), kraw_l1 + (s * 2 + 1) * 64, 64);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(k_l1 + k * BF16_TILE_BYTES);
        for (uint32_t w = 0; w < 512; ++w) {
            dst[w] = 0;
        }
        volatile tt_l1_ptr uint32_t* dst_f1 = dst + 128;  // byte offset 512
        for (uint32_t s = 0; s < 4; ++s) {
            const volatile tt_l1_ptr uint32_t* s0 =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(kraw_l1 + (s * 2) * 64);
            const volatile tt_l1_ptr uint32_t* s1 =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(kraw_l1 + (s * 2 + 1) * 64);
            for (uint32_t w = 0; w < 8; ++w) {
                dst[s * 8 + w] = s0[w];
                dst_f1[s * 8 + w] = s1[w];
            }
        }
    }
    asm volatile("fence" ::: "memory");
    if constexpr (KA > 0u) {
        TK_CB_STORE_DONE(k_l1 + (KA - 1u) * BF16_TILE_BYTES + 512u + 124u);
    }
    cb_push_back(cb_k, KA);

    // 3. hyper [1, 1, 4, H].
    cb_reserve_back(cb_q, KA);
    const uint32_t q_l1 = get_write_ptr(cb_q);
    for (uint32_t k = 0; k < KA; ++k) {
        noc_async_read_page(t_start + k, q_acc, q_l1 + k * BF16_TILE_BYTES);
    }
    noc_async_read_barrier();
    cb_push_back(cb_q, KA);

    // 4. gamma_key and gamma_query.
    cb_reserve_back(cb_gk, KA);
    cb_reserve_back(cb_gq, KA);
    const uint32_t gk_l1 = get_write_ptr(cb_gk);
    const uint32_t gq_l1 = get_write_ptr(cb_gq);
    for (uint32_t k = 0; k < KA; ++k) {
        noc_async_read_page(t_start + k, gk_acc, gk_l1 + k * BF16_TILE_BYTES);
        noc_async_read_page(t_start + k, gq_acc, gq_l1 + k * BF16_TILE_BYTES);
    }
    noc_async_read_barrier();
    if constexpr (GK_BCAST || GQ_BCAST) {
        invalidate_l1_cache();
        for (uint32_t k = 0; k < KA; ++k) {
            if constexpr (GK_BCAST) {
                broadcast_row0_to_4(gk_l1 + k * BF16_TILE_BYTES);
            }
            if constexpr (GQ_BCAST) {
                broadcast_row0_to_4(gq_l1 + k * BF16_TILE_BYTES);
            }
        }
        asm volatile("fence" ::: "memory");
    }
    if constexpr (KA > 0u && (GK_BCAST || GQ_BCAST)) {
        TK_CB_STORE_DONE((GQ_BCAST ? gq_l1 : gk_l1) + (KA - 1u) * BF16_TILE_BYTES + 512u + 124u);
    }
    cb_push_back(cb_gk, KA);
    cb_push_back(cb_gq, KA);
}
