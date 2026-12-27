// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer (NOC 0) for ple_gate_fused:
//   Sync 1: single combined 8-float/core gather (sum_sq_k[0..3], sum_sq_q[0..3]) to Core 0, scatter into 2 FP32
//           tiles, and multicast back to all G cores.
//   Sync 2: 4-float/core partial dot-product gather to Core 0 -> 1 FP32 tile for Core 0 Compute.
//   Output: Core 0 zeroes padding columns/rows of sig_g [1, 1, 4, 1] and writes tile 0 to DRAM/L1.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace {

constexpr uint32_t BF16_TILE_BYTES = 2048;
constexpr uint32_t FP32_TILE_BYTES = 4096;

static inline uint32_t fp32_tile_idx(uint32_t row, uint32_t col) {
    return (col < 16u) ? (row * 16u + col) : (256u + row * 16u + (col - 16u));
}

}  // namespace

void kernel_main() {
    constexpr uint32_t G = get_compile_time_arg_val(0);
    constexpr uint32_t SEM_GATHER = get_compile_time_arg_val(1);
    constexpr uint32_t SEM_MCAST = get_compile_time_arg_val(2);
    constexpr uint32_t SEM_DOT = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();

    uint32_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t cid = get_arg_val<uint32_t>(a++);
    const uint32_t root_x = get_arg_val<uint32_t>(a++);
    const uint32_t root_y = get_arg_val<uint32_t>(a++);
    const uint32_t mcast_x0 = get_arg_val<uint32_t>(a++);
    const uint32_t mcast_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t mcast_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t mcast_y1 = get_arg_val<uint32_t>(a++);

    constexpr uint32_t cb_psum = 7, cb_gath = 8, cb_dot_psum = 14, cb_dot_gath = 15;
    constexpr uint32_t cb_out = 16, cb_send = 17, cb_raw = 18, cb_dot_raw = 19;

    const uint32_t sem_gather_addr = get_semaphore(SEM_GATHER);
    const uint32_t sem_mcast_addr = get_semaphore(SEM_MCAST);
    const uint32_t sem_dot_addr = get_semaphore(SEM_DOT);
    auto* sem_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gather_addr);
    auto* sem_mcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_mcast_addr);
    auto* sem_dot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_dot_addr);

    cb_reserve_back(cb_send, 1);
    const uint32_t send_l1 = get_write_ptr(cb_send);
    cb_reserve_back(cb_raw, 1);
    const uint32_t raw_l1 = get_write_ptr(cb_raw);
    cb_reserve_back(cb_dot_raw, 1);
    const uint32_t dot_raw_l1 = get_write_ptr(cb_dot_raw);

    // Sync 1: gather 8 floats per core (4 for K, 4 for Q), scatter into 2 FP32 tiles, multicast to all G cores.
    cb_wait_front(cb_psum, 2);
    invalidate_l1_cache();
    const uint32_t psum_l1 = get_read_ptr(cb_psum);
    const volatile tt_l1_ptr uint32_t* pk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(psum_l1);
    const volatile tt_l1_ptr uint32_t* pq =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(psum_l1 + FP32_TILE_BYTES);

    volatile tt_l1_ptr uint32_t* send32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(send_l1);
    for (uint32_t r = 0; r < 4; ++r) {
        send32[r] = pk[r * 16u];
        send32[4u + r] = pq[r * 16u];
    }
    asm volatile("fence" ::: "memory");
    cb_pop_front(cb_psum, 2);

    cb_reserve_back(cb_gath, 2);
    const uint32_t gath_l1 = get_write_ptr(cb_gath);

    if (cid == 0) {
        volatile tt_l1_ptr uint32_t* raw32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw_l1);
        for (uint32_t j = 0; j < 8; ++j) {
            raw32[j] = send32[j];
        }
        if constexpr (G > 1) {
            noc_semaphore_wait(sem_gather, G - 1);
            noc_semaphore_set(sem_gather, 0);
            invalidate_l1_cache();
        }
        volatile tt_l1_ptr uint32_t* gk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gath_l1);
        volatile tt_l1_ptr uint32_t* gq =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gath_l1 + FP32_TILE_BYTES);
        for (uint32_t w = 0; w < 1024; ++w) {
            gk[w] = 0;
            gq[w] = 0;
        }
        for (uint32_t g = 0; g < G; ++g) {
            for (uint32_t r = 0; r < 4; ++r) {
                const uint32_t idx = fp32_tile_idx(r, g);
                gk[idx] = raw32[g * 8u + r];
                gq[idx] = raw32[g * 8u + 4u + r];
            }
        }
        if constexpr (G > 1) {
            tk::store_done(gq + fp32_tile_idx(3u, G - 1u));
            const uint64_t mcast_dst = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, gath_l1);
            noc_async_write_multicast(gath_l1, mcast_dst, 2 * FP32_TILE_BYTES, G - 1);
            noc_async_write_barrier();
            *sem_mcast = 1;
            tk::store_done(sem_mcast_addr);
            const uint64_t mcast_sem =
                get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, sem_mcast_addr);
            noc_semaphore_set_multicast(sem_mcast_addr, mcast_sem, G - 1);
            noc_async_write_barrier();
            *sem_mcast = 0;
        } else {
            TK_CB_STORE_DONE(gq + fp32_tile_idx(3u, 0u));
            asm volatile("fence" ::: "memory");
        }
    } else {
        const uint64_t dst_raw = get_noc_addr(root_x, root_y, raw_l1 + cid * 32u);
        tk::store_done(send32 + 7);
        noc_async_write(send_l1, dst_raw, 32u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root_x, root_y, sem_gather_addr), 1);
        noc_semaphore_wait(sem_mcast, 1);
        noc_semaphore_set(sem_mcast, 0);
    }
    cb_push_back(cb_gath, 2);

    // Sync 2: gather 4 partial dot floats per core onto Core 0.
    cb_wait_front(cb_dot_psum, 1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* pd =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_dot_psum));
    for (uint32_t r = 0; r < 4; ++r) {
        send32[r] = pd[r * 16u];
    }
    asm volatile("fence" ::: "memory");
    cb_pop_front(cb_dot_psum, 1);

    if (cid > 0) {
        const uint64_t dst_dot = get_noc_addr(root_x, root_y, dot_raw_l1 + cid * 16u);
        tk::store_done(send32 + 3);
        noc_async_write(send_l1, dst_dot, 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root_x, root_y, sem_dot_addr), 1);
        return;
    }

    volatile tt_l1_ptr uint32_t* draw32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dot_raw_l1);
    for (uint32_t r = 0; r < 4; ++r) {
        draw32[r] = send32[r];
    }
    if constexpr (G > 1) {
        noc_semaphore_wait(sem_dot, G - 1);
        noc_semaphore_set(sem_dot, 0);
        invalidate_l1_cache();
    }

    cb_reserve_back(cb_dot_gath, 1);
    const uint32_t dg_l1 = get_write_ptr(cb_dot_gath);
    volatile tt_l1_ptr uint32_t* dg32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dg_l1);
    for (uint32_t w = 0; w < 1024; ++w) {
        dg32[w] = 0;
    }
    for (uint32_t g = 0; g < G; ++g) {
        for (uint32_t r = 0; r < 4; ++r) {
            dg32[fp32_tile_idx(r, g)] = draw32[g * 4u + r];
        }
    }
    asm volatile("fence" ::: "memory");
    TK_CB_STORE_DONE(dg32 + fp32_tile_idx(3u, G - 1u));
    cb_push_back(cb_dot_gath, 1);

    // Write [1, 1, 4, 1] sig_g tile with zeroed padding.
    cb_wait_front(cb_out, 1);
    invalidate_l1_cache();
    const uint32_t out_l1 = get_read_ptr(cb_out);
    volatile tt_l1_ptr uint16_t* ob = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(out_l1);
    uint16_t vals[4];
    for (uint32_t r = 0; r < 4; ++r) {
        vals[r] = ob[r * 16u];
    }
    volatile tt_l1_ptr uint32_t* o32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_l1);
    for (uint32_t w = 0; w < 512; ++w) {
        o32[w] = 0;
    }
    for (uint32_t r = 0; r < 4; ++r) {
        ob[r * 16u] = vals[r];
    }
    const auto out_acc = TensorAccessor(out_args, out_addr, BF16_TILE_BYTES);
    tk::store_done(ob + 48u);
    noc_async_write_page(0, out_acc, out_l1);
    noc_async_write_barrier();
    cb_pop_front(cb_out, 1);
}
