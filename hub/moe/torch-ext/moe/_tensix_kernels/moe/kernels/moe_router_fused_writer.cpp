// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Writer for moe_router_fused (router_fused.py):
// 1. Streams odd subblocks (sb % 2 == 1) of the Split-K DRAM-sharded router weight into cb_w1 on NOC 0.
// 2. Drains FP32 partial tiles from cb_part subblock-by-subblock and scatters row-0 128 B slices (64 B face 0 + 64 B
//    face 1) to reduction cores 0..NT-1 into cb_recv[cid].
// 3. On reduction cores 0..NT-1: waits for all G partials, pushes cb_recv to compute, then sends the reduced 128 B
//    row-0 FP32 vector from cb_red_out to Core 0's cb_gather.
// 4. On Core 0: waits for all NT reduced tiles, runs exact integer top-k + Q30 softmax (+ optional sigmoid_q30 shared
//    expert slot), and writes ids_out (uint16) and w_out (bf16) via TensorAccessor (TILE or ROW_MAJOR, DRAM or L1).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "moe_router_math.h"

constexpr uint32_t cb_w1 = 2, cb_recv = 3, cb_gather = 4, cb_out_i = 5, cb_out_w = 6;
constexpr uint32_t cb_part = 16, cb_red_out = 17;
constexpr uint32_t TB = 2048;   // BF16 tile bytes
constexpr uint32_t FB = 4096;   // FP32 tile bytes

inline void zero_l1(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

void kernel_main() {
    constexpr uint32_t E = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t SBW = get_compile_time_arg_val(3);
    constexpr uint32_t NS = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t DEPTH1 = get_compile_time_arg_val(6);
    constexpr bool HAS_SLOT = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t SLOT_ID = get_compile_time_arg_val(8);
    constexpr uint32_t IDS_PAGE = get_compile_time_arg_val(9);
    constexpr uint32_t W_PAGE = get_compile_time_arg_val(10);
    constexpr bool HAS_BIAS = get_compile_time_arg_val(11) != 0;
    constexpr uint32_t KIND = get_compile_time_arg_val(12);  // 0 softmax, 1 sigmoid + score_bias, 2 sigmoid
    constexpr bool NORM = get_compile_time_arg_val(13) != 0;
    constexpr uint32_t SCALE_Q30 = get_compile_time_arg_val(14);
    constexpr bool HAS_SCORE_BIAS = get_compile_time_arg_val(15) != 0;
    constexpr auto i_args = TensorAccessorArgs<16>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sb_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t cid = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t nk = get_arg_val<uint32_t>(a++);
    const uint32_t w_tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wout_addr = get_arg_val<uint32_t>(a++);
    uint32_t red_x[NT], red_y[NT];
    for (uint32_t n = 0; n < NT; ++n) {
        red_x[n] = get_arg_val<uint32_t>(a++);
        red_y[n] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t bias_addr = get_arg_val<uint32_t>(a++);
    const uint32_t score_bias_addr = get_arg_val<uint32_t>(a++);

    const uint32_t sem_part_addr = get_semaphore(0);
    const uint32_t sem_red_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_part_addr);
    volatile tt_l1_ptr uint32_t* sem_red = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_red_addr);

    // Every core has identical CB descriptors so cb_recv and cb_gather share identical base addresses across cores.
    constexpr uint32_t G_SUM = G + (HAS_BIAS ? 1u : 0u);
    cb_reserve_back(cb_recv, G_SUM);
    const uint32_t recv_base = get_write_ptr(cb_recv);
    if constexpr (HAS_BIAS) {
        if (cid < NT) {
            const auto b_acc = TensorAccessor(b_args, bias_addr, FB);
            noc_async_read_page(cid, b_acc, recv_base + G * FB);
        }
    }
    cb_reserve_back(cb_gather, 1);
    const uint32_t gather_base = get_write_ptr(cb_gather);

    if (nk == 0) {
        // Core owns zero K-tiles: scatter zeros to every reduction core.
        const uint32_t zsrc = MEM_ZEROS_BASE;
        for (uint32_t n = 0; n < NT; ++n) {
            noc_async_write(zsrc, get_noc_addr(red_x[n], red_y[n], recv_base + cid * FB), 64);
            noc_async_write(zsrc, get_noc_addr(red_x[n], red_y[n], recv_base + cid * FB + 1024), 64);
        }
        noc_async_write_barrier();
        for (uint32_t n = 0; n < NT; ++n) {
            noc_semaphore_inc(get_noc_addr(red_x[n], red_y[n], sem_part_addr), 1);
        }
    } else {
        const uint32_t sb_tiles = nk * SBW;
        const uint32_t sb_bytes = sb_tiles * TB;
        const uint32_t n_odd = NS / 2;
        const uint32_t init_odd = n_odd < DEPTH1 ? n_odd : DEPTH1;

        if (init_odd > 0) {
            cb_reserve_back(cb_w1, init_odd * sb_tiles);
            const uint32_t wbase = get_write_ptr(cb_w1);
            for (uint32_t o = 0; o < init_odd; ++o) {
                const uint32_t sb = 2 * o + 1;
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, w_addr + (w_tile0 + sb * sb_tiles) * TB),
                    wbase + o * sb_bytes,
                    sb_bytes,
                    noc_index,
                    vc);
            }
            noc_async_read_barrier();
            cb_push_back(cb_w1, init_odd * sb_tiles);
        }

        uint32_t next_odd = init_odd;
        for (uint32_t sb = 0; sb < NS; ++sb) {
            cb_wait_front(cb_part, SBW);
            const uint32_t rd = get_read_ptr(cb_part);
            for (uint32_t j = 0; j < SBW; ++j) {
                const uint32_t n = sb * SBW + j;
                const uint32_t tile_l1 = rd + j * FB;
                noc_async_write(tile_l1, get_noc_addr(red_x[n], red_y[n], recv_base + cid * FB), 64);
                noc_async_write(tile_l1 + 1024, get_noc_addr(red_x[n], red_y[n], recv_base + cid * FB + 1024), 64);
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < SBW; ++j) {
                const uint32_t n = sb * SBW + j;
                noc_semaphore_inc(get_noc_addr(red_x[n], red_y[n], sem_part_addr), 1);
            }
            cb_pop_front(cb_part, SBW);

            if ((sb & 1u) != 0u && next_odd < n_odd) {
                const uint32_t nsb = 2 * next_odd + 1;
                cb_reserve_back(cb_w1, sb_tiles);
                const uint32_t dst = get_write_ptr(cb_w1);
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, w_addr + (w_tile0 + nsb * sb_tiles) * TB),
                    dst,
                    sb_bytes,
                    noc_index,
                    vc);
                noc_async_read_barrier();
                cb_push_back(cb_w1, sb_tiles);
                ++next_odd;
            }
        }
    }

    // Reduction cores 0..NT-1: wait for all G partials, run FP32 SFPU sum on compute, send 128 B to Core 0.
    if (cid < NT) {
        noc_semaphore_wait(sem_part, G);
        noc_semaphore_set(sem_part, 0);
        if constexpr (HAS_BIAS) {
            noc_async_read_barrier();
        }
        cb_push_back(cb_recv, G_SUM);

        cb_wait_front(cb_red_out, 1);
        const uint32_t rptr = get_read_ptr(cb_red_out);
        noc_async_write(rptr, get_noc_addr(red_x[0], red_y[0], gather_base + cid * 128), 64);
        noc_async_write(rptr + 1024, get_noc_addr(red_x[0], red_y[0], gather_base + cid * 128 + 64), 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(red_x[0], red_y[0], sem_red_addr), 1);
        cb_pop_front(cb_red_out, 1);
    }

    // Core 0: exact integer top-k + Q30 softmax/sigmoid + optional shared-expert slot -> ids_out and w_out.
    if (cid == 0) {
        const uint32_t lb = gather_base + NT * 128u;
        if constexpr (KIND == 1 && HAS_SCORE_BIAS) {
            constexpr uint32_t ET = E / 32u;
            const auto sb_acc = TensorAccessor(sb_args, score_bias_addr, FB);
            for (uint32_t t = 0; t < ET; ++t) {
                noc_async_read(sb_acc.get_noc_addr(t, 0), lb + t * 128u, 64);
                noc_async_read(sb_acc.get_noc_addr(t, 1024), lb + t * 128u + 64u, 64);
            }
        }
        cb_reserve_back(cb_out_i, 1);
        cb_reserve_back(cb_out_w, 1);
        const uint32_t li = get_write_ptr(cb_out_i);
        const uint32_t lw = get_write_ptr(cb_out_w);
        zero_l1(li, IDS_PAGE > 64 ? IDS_PAGE : 64);
        zero_l1(lw, W_PAGE > 64 ? W_PAGE : 64);

        noc_semaphore_wait(sem_red, NT);
        noc_semaphore_set(sem_red, 0);
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint32_t* vals = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_base);

        uint32_t ti[K];
        uint64_t sc[K];
        if constexpr (KIND != 1) {
            uint32_t tk[K];
            for (uint32_t j = 0; j < K; ++j) {
                tk[j] = 0u;
                ti[j] = E;
            }
            for (uint32_t e = 0; e < E; ++e) {
                const uint32_t kk = moe_rf::order_key(vals[e]);
                if (ti[K - 1] != E && kk <= tk[K - 1]) {
                    continue;  // lower expert ID wins ties
                }
                uint32_t j = K - 1;
                while (j > 0 && (ti[j - 1] == E || kk > tk[j - 1])) {
                    tk[j] = tk[j - 1];
                    ti[j] = ti[j - 1];
                    --j;
                }
                tk[j] = kk;
                ti[j] = e;
            }
            if constexpr (KIND == 0) {
                const int64_t lmax = moe_rf::to_q32(vals[ti[0]]);
                for (uint32_t j = 0; j < K; ++j) {
                    const uint64_t d = static_cast<uint64_t>(lmax) - static_cast<uint64_t>(moe_rf::to_q32(vals[ti[j]]));
                    sc[j] = d > (static_cast<uint64_t>(64) << 32) ? 0 : moe_rf::exp_q30(-static_cast<int64_t>(d));
                }
            } else {
                for (uint32_t j = 0; j < K; ++j) {
                    sc[j] = moe_rf::sigmoid_q30(moe_rf::to_q32(vals[ti[j]]));
                }
            }
        } else {
            volatile tt_l1_ptr uint32_t* sbias = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lb);
            int64_t* bq = reinterpret_cast<int64_t*>(lb + E * 4u);
            int64_t* xq = bq + E;
            uint32_t* hq = reinterpret_cast<uint32_t*>(xq + E);
            int64_t lk[K];
            for (uint32_t j = 0; j < K; ++j) {
                lk[j] = INT64_MIN;
            }
            for (uint32_t e = 0; e < E; ++e) {
                bq[e] = moe_rf::to_q32(sbias[e]);
                const int64_t x = moe_rf::to_q32(vals[e]);
                xq[e] = x;
                uint32_t lo, hi;
                moe_rf::sigmoid_bounds(x, lo, hi);
                hq[e] = hi;
                const int64_t v = moe_rf::saturating_add(static_cast<int64_t>(lo) << 2, bq[e]);
                if (v <= lk[K - 1]) {
                    continue;
                }
                uint32_t j = K - 1;
                while (j > 0 && v > lk[j - 1]) {
                    lk[j] = lk[j - 1];
                    --j;
                }
                lk[j] = v;
            }
            int64_t tk[K];
            for (uint32_t j = 0; j < K; ++j) {
                tk[j] = INT64_MIN;
                ti[j] = E;
                sc[j] = 0;
            }
            for (uint32_t e = 0; e < E; ++e) {
                if (moe_rf::saturating_add(static_cast<int64_t>(hq[e]) << 2, bq[e]) < lk[K - 1]) {
                    continue;
                }
                const uint64_t s = moe_rf::sigmoid_q30(xq[e]);
                const int64_t v = moe_rf::saturating_add(static_cast<int64_t>(s) << 2, bq[e]);
                if (v <= tk[K - 1]) {
                    continue;  // lower expert ID wins ties
                }
                uint32_t j = K - 1;
                while (j > 0 && v > tk[j - 1]) {
                    tk[j] = tk[j - 1];
                    ti[j] = ti[j - 1];
                    sc[j] = sc[j - 1];
                    --j;
                }
                tk[j] = v;
                ti[j] = e;
                sc[j] = s;
            }
        }

        uint64_t sum = 0;
        for (uint32_t j = 0; j < K; ++j) {
            sum += sc[j];
        }
        const uint64_t inv = NORM && sum ? moe_rf::udiv64(static_cast<uint64_t>(SCALE_Q30) << 30, sum) : 0;

        volatile tt_l1_ptr uint16_t* oi = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(li);
        volatile tt_l1_ptr uint16_t* ow = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lw);
        for (uint32_t j = 0; j < K; ++j) {
            uint64_t q;
            if constexpr (NORM) {
                q = (sc[j] * inv) >> 30;
            } else if constexpr (SCALE_Q30 == (1u << 30)) {
                q = sc[j];
            } else {
                q = (sc[j] * SCALE_Q30) >> 30;
            }
            oi[j] = static_cast<uint16_t>(ti[j]);
            ow[j] = moe_rf::q30_to_bf16(q);
        }
        if constexpr (HAS_SLOT) {
            oi[K] = static_cast<uint16_t>(SLOT_ID);
            ow[K] = moe_rf::q30_to_bf16(moe_rf::sigmoid_q30(moe_rf::to_q32(vals[E])));
        }
        asm volatile("fence" ::: "memory");

        const auto i_acc = TensorAccessor(i_args, ids_addr, IDS_PAGE);
        const auto w_acc = TensorAccessor(w_args, wout_addr, W_PAGE);
        noc_async_write(li, i_acc.get_noc_addr(0), IDS_PAGE);
        noc_async_write(lw, w_acc.get_noc_addr(0), W_PAGE);
        noc_async_write_barrier();
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
