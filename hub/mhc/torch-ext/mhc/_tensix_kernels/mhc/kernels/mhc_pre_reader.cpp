// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader (NOC 0) for mhc_pre (INJECT=0) and mhc_inject_pre (INJECT=1):
// 1. Loads KA tiles of hyper into cb_h (and when INJECT=1, KA tiles of branch_out into cb_b and 1 tile of inject_col
//    into cb_inj) on NOC 0 while Writer preloads gamma and reduction constants on NOC 1.
// 2. Waits for local partial sum-of-squares tile cb_psum (4 stream floats in col 0 rows 0..3), gathers all G cores'
//    partials to Core 0, builds cb_gath [4, G] FP32 tile on Core 0, and rectangular-multicasts cb_gath back to all G
//    cores.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_h = 0, cb_b = 1, cb_inj = 2;
constexpr uint32_t cb_psum = 7, cb_gath = 8, cb_gscr = 12;
constexpr uint32_t TB = 2048;
constexpr uint32_t FB = 4096;

inline void zero_l1(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

void kernel_main() {
    constexpr uint32_t KA = get_compile_time_arg_val(0);
    constexpr uint32_t G = get_compile_time_arg_val(1);
    constexpr bool INJECT = get_compile_time_arg_val(2) != 0;
    constexpr auto h_args = TensorAccessorArgs<3>();
    constexpr auto b_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto inj_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t cid = get_arg_val<uint32_t>(a++);
    const uint32_t tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t b_addr = get_arg_val<uint32_t>(a++);
    const uint32_t inj_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c0_x = get_arg_val<uint32_t>(a++);
    const uint32_t c0_y = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);

    const uint32_t sem_gath_addr = get_semaphore(0);
    const uint32_t sem_bcast_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_gath = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gath_addr);
    volatile tt_l1_ptr uint32_t* sem_bcast = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);

    // Reserve gather/multicast CBs at fixed base addresses across all G cores.
    cb_reserve_back(cb_gscr, 1);
    const uint32_t scr_base = get_write_ptr(cb_gscr);
    cb_reserve_back(cb_gath, 1);
    const uint32_t gath_base = get_write_ptr(cb_gath);

    const auto h_acc = TensorAccessor(h_args, h_addr, TB);
    cb_reserve_back(cb_h, KA);
    const uint32_t lh = get_write_ptr(cb_h);
    for (uint32_t t = 0; t < KA; ++t) {
        noc_async_read_page(tile0 + t, h_acc, lh + t * TB);
    }
    if constexpr (INJECT) {
        const auto b_acc = TensorAccessor(b_args, b_addr, TB);
        const auto inj_acc = TensorAccessor(inj_args, inj_addr, TB);
        cb_reserve_back(cb_b, KA);
        cb_reserve_back(cb_inj, 1);
        const uint32_t lb = get_write_ptr(cb_b);
        const uint32_t li = get_write_ptr(cb_inj);
        for (uint32_t t = 0; t < KA; ++t) {
            noc_async_read_page(tile0 + t, b_acc, lb + t * TB);
        }
        noc_async_read_page(0, inj_acc, li);
        noc_async_read_barrier();
        cb_push_back(cb_h, KA);
        cb_push_back(cb_b, KA);
        cb_push_back(cb_inj, 1);
    } else {
        noc_async_read_barrier();
        cb_push_back(cb_h, KA);
    }

    // Gather 4 stream partial sums from cb_psum (face 0, col 0, rows 0..3 -> word offsets 0, 16, 32, 48).
    cb_wait_front(cb_psum, 1);
    invalidate_l1_cache();
    volatile tt_l1_ptr uint32_t* psum = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_psum));
    volatile tt_l1_ptr uint32_t* local_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_base + cid * 16);
    for (uint32_t s = 0; s < 4; ++s) {
        local_buf[s] = psum[s * 16];
    }
    asm volatile("fence" ::: "memory");
    cb_pop_front(cb_psum, 1);

    if (cid == 0) {
        if constexpr (G > 1) {
            noc_semaphore_wait(sem_gath, G - 1);
            noc_semaphore_set(sem_gath, 0);
            invalidate_l1_cache();
        }
        zero_l1(gath_base, FB);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* all_ps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr_base);
        volatile tt_l1_ptr uint32_t* gtile = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gath_base);
        for (uint32_t c = 0; c < G; ++c) {
            for (uint32_t s = 0; s < 4; ++s) {
                const uint32_t off = (c < 16) ? (s * 16 + c) : (256 + s * 16 + (c - 16));
                gtile[off] = all_ps[c * 4 + s];
            }
        }
        if constexpr (G > 1) {
            constexpr uint32_t last_core = G - 1u;
            constexpr uint32_t last_word = last_core < 16u ? 48u + last_core : 256u + 48u + last_core - 16u;
            tk::store_done(gtile + last_word);
            const uint64_t mcast_data = get_noc_multicast_addr(mx0, my0, mx1, my1, gath_base);
            noc_async_write_multicast(gath_base, mcast_data, FB, G - 1);
            noc_async_write_barrier();
            *sem_bcast = 1;
            tk::store_done(sem_bcast_addr);
            const uint64_t mcast_sem = get_noc_multicast_addr(mx0, my0, mx1, my1, sem_bcast_addr);
            noc_semaphore_set_multicast(sem_bcast_addr, mcast_sem, G - 1);
            noc_async_write_barrier();
            noc_semaphore_set(sem_bcast, 0);
        } else {
            TK_CB_STORE_DONE(gtile + 48u);
            asm volatile("fence" ::: "memory");
        }
        cb_push_back(cb_gath, 1);
    } else {
        noc_semaphore_set(sem_bcast, 0);
        tk::store_done(local_buf + 3);
        noc_async_write(scr_base + cid * 16, get_noc_addr(c0_x, c0_y, scr_base + cid * 16), 16);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(c0_x, c0_y, sem_gath_addr), 1);
        noc_semaphore_wait(sem_bcast, 1);
        noc_semaphore_set(sem_bcast, 0);
        cb_push_back(cb_gath, 1);
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
