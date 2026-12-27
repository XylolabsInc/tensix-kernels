// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer (NOC 0) for ple_conv_ring_add_fused:
//   1. Gather 4 sum_sq floats per core onto Core 0 and multicast 1 FP32 tile back to all G cores.
//   2. For each owned tile t in [t_start, t_start + KA) (disjoint across cores):
//      a. Read ring[0][t], ring[3][t], ring[6][t] into cb_ring_taps (3 tiles) and push to Compute.
//      b. Shift ring[0..7][t] <- ring[1..8][t] in place using a 2-tile L1 scratch buffer (race-free: ring[0,3,6]
//         were already copied to L1, and each step reads ring[i+1] before writing ring[i]).
//      c. Wait for Compute's cb_gn_out (1 tile) and cb_out (1 tile), write ring[8][t] and hyper_out[t].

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
    constexpr uint32_t KA = get_compile_time_arg_val(1);
    constexpr uint32_t SEM_GATHER = get_compile_time_arg_val(2);
    constexpr uint32_t SEM_MCAST = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto ring_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    uint32_t ring_addr[9];
    for (uint32_t i = 0; i < 9; ++i) {
        ring_addr[i] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t t_start = get_arg_val<uint32_t>(a++);
    const uint32_t cid = get_arg_val<uint32_t>(a++);
    const uint32_t root_x = get_arg_val<uint32_t>(a++);
    const uint32_t root_y = get_arg_val<uint32_t>(a++);
    const uint32_t mcast_x0 = get_arg_val<uint32_t>(a++);
    const uint32_t mcast_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t mcast_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t mcast_y1 = get_arg_val<uint32_t>(a++);

    const auto out_acc = TensorAccessor(out_args, out_addr, BF16_TILE_BYTES);

    constexpr uint32_t cb_psum = 8, cb_gath = 9, cb_ring_taps = 13, cb_gn_out = 14, cb_out = 16;
    constexpr uint32_t cb_send = 17, cb_raw = 18, cb_rshift = 19;

    const uint32_t sem_gather_addr = get_semaphore(SEM_GATHER);
    const uint32_t sem_mcast_addr = get_semaphore(SEM_MCAST);
    auto* sem_gather = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gather_addr);
    auto* sem_mcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_mcast_addr);

    cb_reserve_back(cb_send, 1);
    const uint32_t send_l1 = get_write_ptr(cb_send);
    cb_reserve_back(cb_raw, 1);
    const uint32_t raw_l1 = get_write_ptr(cb_raw);
    cb_reserve_back(cb_rshift, 2);
    const uint32_t shift_l1 = get_write_ptr(cb_rshift);

    // 1. Gather 4 sum_sq floats per core onto Core 0 and multicast cb_gath (1 FP32 tile).
    cb_wait_front(cb_psum, 1);
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* psum32 =
        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_psum));
    volatile tt_l1_ptr uint32_t* send32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(send_l1);
    for (uint32_t r = 0; r < 4; ++r) {
        send32[r] = psum32[r * 16u];
    }
    asm volatile("fence" ::: "memory");
    cb_pop_front(cb_psum, 1);

    cb_reserve_back(cb_gath, 1);
    const uint32_t gath_l1 = get_write_ptr(cb_gath);

    if (cid == 0) {
        volatile tt_l1_ptr uint32_t* raw32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw_l1);
        for (uint32_t r = 0; r < 4; ++r) {
            raw32[r] = send32[r];
        }
        if constexpr (G > 1) {
            noc_semaphore_wait(sem_gather, G - 1);
            noc_semaphore_set(sem_gather, 0);
            invalidate_l1_cache();
        }
        volatile tt_l1_ptr uint32_t* g32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gath_l1);
        for (uint32_t w = 0; w < 1024; ++w) {
            g32[w] = 0;
        }
        for (uint32_t g = 0; g < G; ++g) {
            for (uint32_t r = 0; r < 4; ++r) {
                g32[fp32_tile_idx(r, g)] = raw32[g * 4u + r];
            }
        }
        if constexpr (G > 1) {
            tk::store_done(g32 + fp32_tile_idx(3u, G - 1u));
            const uint64_t mcast_dst = get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, gath_l1);
            noc_async_write_multicast(gath_l1, mcast_dst, FP32_TILE_BYTES, G - 1);
            noc_async_write_barrier();
            *sem_mcast = 1;
            tk::store_done(sem_mcast_addr);
            const uint64_t mcast_sem =
                get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, sem_mcast_addr);
            noc_semaphore_set_multicast(sem_mcast_addr, mcast_sem, G - 1);
            noc_async_write_barrier();
            *sem_mcast = 0;
        } else {
            TK_CB_STORE_DONE(g32 + fp32_tile_idx(3u, 0u));
            asm volatile("fence" ::: "memory");
        }
    } else {
        const uint64_t dst_raw = get_noc_addr(root_x, root_y, raw_l1 + cid * 16u);
        tk::store_done(send32 + 3);
        noc_async_write(send_l1, dst_raw, 16u);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root_x, root_y, sem_gather_addr), 1);
        noc_semaphore_wait(sem_mcast, 1);
        noc_semaphore_set(sem_mcast, 0);
    }
    cb_push_back(cb_gath, 1);

    // 2. Per owned tile: read dilated taps ring[0,3,6], shift ring[0..7] <- ring[1..8] in place, write ring[8] & out.
    for (uint32_t k = 0; k < KA; ++k) {
        const uint32_t t = t_start + k;
        const auto r0 = TensorAccessor(ring_args, ring_addr[0], BF16_TILE_BYTES);
        const auto r3 = TensorAccessor(ring_args, ring_addr[3], BF16_TILE_BYTES);
        const auto r6 = TensorAccessor(ring_args, ring_addr[6], BF16_TILE_BYTES);

        cb_reserve_back(cb_ring_taps, 3);
        const uint32_t rt_l1 = get_write_ptr(cb_ring_taps);
        noc_async_read_page(t, r0, rt_l1 + 0 * BF16_TILE_BYTES);
        noc_async_read_page(t, r3, rt_l1 + 1 * BF16_TILE_BYTES);
        noc_async_read_page(t, r6, rt_l1 + 2 * BF16_TILE_BYTES);
        noc_async_read_barrier();
        cb_push_back(cb_ring_taps, 3);

        // Shift ring[0..7][t] <- ring[1..8][t] sequentially with a 2-slot L1 buffer.
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t slot = shift_l1 + (i & 1u) * BF16_TILE_BYTES;
            if (i >= 2u) {
                noc_async_write_barrier();
            }
            const auto src_ring = TensorAccessor(ring_args, ring_addr[i + 1], BF16_TILE_BYTES);
            const auto dst_ring = TensorAccessor(ring_args, ring_addr[i], BF16_TILE_BYTES);
            noc_async_read_page(t, src_ring, slot);
            noc_async_read_barrier();
            noc_async_write_page(t, dst_ring, slot);
        }

        // Wait for Compute's gn (for ring[8]) and hyper_out, write both, and barrier before popping CB slots.
        const auto r8 = TensorAccessor(ring_args, ring_addr[8], BF16_TILE_BYTES);
        cb_wait_front(cb_gn_out, 1);
        noc_async_write_page(t, r8, get_read_ptr(cb_gn_out));

        cb_wait_front(cb_out, 1);
        noc_async_write_page(t, out_acc, get_read_ptr(cb_out));
        noc_async_write_barrier();

        cb_pop_front(cb_gn_out, 1);
        cb_pop_front(cb_out, 1);
    }
}
