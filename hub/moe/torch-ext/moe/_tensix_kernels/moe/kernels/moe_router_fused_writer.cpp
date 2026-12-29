// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer for moe_router_fused (router_fused.py):
// 1. Streams odd subblocks (sb % 2 == 1) of the Split-K DRAM-sharded router weight into cb_w1 on NOC 0.
// 2. Drains FP32 partial tiles from cb_part subblock-by-subblock and scatters row-0 128 B slices (64 B face 0 + 64 B
//    face 1) to reduction cores 0..NT-1 into cb_recv[cid].
// 3. On reduction cores 0..NT-1: waits for all G partials, pushes cb_recv to compute, then runs parallel per-tile
//    local top-k (up to 32 experts/core) and sends the local records to Core 0 (skipping NOC/semaphore when NT == 1).
// 4. On Core 0: merges the ET * K local winners (lower expert ID wins ties), computes Q30 softmax/sigmoid (+ optional
//    shared-expert slot), and writes ids_out (uint16) and w_out (bf16) via TensorAccessor.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"
#include "moe_router_math.h"

constexpr uint32_t cb_w1 = 2, cb_recv = 3, cb_gather = 4, cb_out_i = 5, cb_out_w = 6;
constexpr uint32_t cb_part = 16, cb_red_out = 17;
constexpr uint32_t TB = 2048;   // BF16 tile bytes
constexpr uint32_t FB = 4096;   // FP32 tile bytes

struct alignas(8) SigmoidCand {
    int64_t key;
    uint64_t sc;
    uint32_t id;
    uint32_t pad;
};
static_assert(sizeof(SigmoidCand) == 24, "SigmoidCand size");

struct alignas(8) RawCand {
    uint32_t key;
    uint32_t bits;
    uint32_t id;
    uint32_t pad;
};
static_assert(sizeof(RawCand) == 16, "RawCand size");

inline void zero_l1(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

FORCE_INLINE uint32_t tile_row0_f32(const volatile tt_l1_ptr uint32_t* p, uint32_t j) {
    return j < 16u ? p[j] : p[256u + (j - 16u)];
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
    constexpr uint32_t FLAGS = get_compile_time_arg_val(13);
    constexpr bool NORM = (FLAGS & 1u) != 0;
    // Keep the high bits in the existing flags word so the accessors start at the same slot.
    constexpr uint64_t SCALE_Q30 =
        (static_cast<uint64_t>((FLAGS >> 8) & 3u) << 32) | get_compile_time_arg_val(14);
    constexpr bool HAS_SCORE_BIAS = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t FIXED_ONES = get_compile_time_arg_val(16);
    constexpr auto i_args = TensorAccessorArgs<17>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto b_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto sb_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

    static_assert(!HAS_SLOT || E % 32u == 0u, "moe_router_fused: slot needs E % 32 == 0");
    constexpr uint32_t ET = (E + 31u) / 32u;
    constexpr bool PAR_TOPK = (KIND == 1u) && (ET > 1u) && (K <= 16u);
    constexpr uint32_t REC_BYTES = (KIND == 1u) ? (K * sizeof(SigmoidCand)) : (K * sizeof(RawCand));
    constexpr uint32_t REC_STRIDE = ((REC_BYTES + 15u) / 16u) * 16u;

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
    // Scratch region inside cb_gather placed past incoming gather records
    constexpr uint32_t SCR_OFF = PAR_TOPK ? (ET * REC_STRIDE + 64u) : (NT * 128u + 64u);
    const uint32_t scr_base = gather_base + SCR_OFF;

    // Prefetch this core's own score_bias tile (128 B) at t = 0 while Split-K runs
    if constexpr (KIND == 1u && HAS_SCORE_BIAS) {
        if constexpr (PAR_TOPK) {
            if (cid < ET) {
                const auto sb_acc = TensorAccessor(sb_args, score_bias_addr, FB);
                noc_async_read(sb_acc.get_noc_addr(cid, 0), scr_base, 64);
                noc_async_read(sb_acc.get_noc_addr(cid, 1024), scr_base + 64u, 64);
            }
        } else if (cid == 0) {
            const auto sb_acc = TensorAccessor(sb_args, score_bias_addr, FB);
            for (uint32_t t = 0; t < ET; ++t) {
                noc_async_read(sb_acc.get_noc_addr(t, 0), scr_base + t * 128u, 64);
                noc_async_read(sb_acc.get_noc_addr(t, 1024), scr_base + t * 128u + 64u, 64);
            }
        }
    }

    if (nk == 0) {
        const uint32_t zsrc = MEM_ZEROS_BASE;
        for (uint32_t n = 0; n < NT; ++n) {
            noc_async_write(zsrc, get_noc_addr(red_x[n], red_y[n], recv_base + cid * FB), 64);
            noc_async_write(zsrc, get_noc_addr(red_x[n], red_y[n], recv_base + cid * FB + 1024), 64);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(red_x[n], red_y[n], sem_part_addr), 1);
        }
    } else {
        const uint32_t sb_tiles = nk * SBW;
        const uint32_t sb_bytes = sb_tiles * TB;
        const uint32_t n_odd = NS / 2;
        uint32_t odd_issued = n_odd < DEPTH1 ? n_odd : DEPTH1;

        if (odd_issued > 0) {
            cb_reserve_back(cb_w1, odd_issued * sb_tiles);
            const uint32_t wbase = get_write_ptr(cb_w1);
            for (uint32_t o = 0; o < odd_issued; ++o) {
                const uint32_t sb = 2 * o + 1;
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, w_addr + (w_tile0 + sb * sb_tiles) * TB),
                    wbase + o * sb_bytes,
                    sb_bytes,
                    noc_index,
                    vc);
            }
            noc_async_read_barrier();
            cb_push_back(cb_w1, odd_issued * sb_tiles);
        }

        for (uint32_t sb = 0; sb < NS; ++sb) {
            cb_wait_front(cb_part, SBW);
            const uint32_t pbase = get_read_ptr(cb_part);
            for (uint32_t j = 0; j < SBW; ++j) {
                const uint32_t n = sb * SBW + j;
                const uint32_t src = pbase + j * FB;
                const uint32_t dst = recv_base + cid * FB;
                noc_async_write(src, get_noc_addr(red_x[n], red_y[n], dst), 64);
                noc_async_write(src + 1024, get_noc_addr(red_x[n], red_y[n], dst + 1024), 64);
            }
            noc_async_write_barrier();
            for (uint32_t j = 0; j < SBW; ++j) {
                const uint32_t n = sb * SBW + j;
                noc_semaphore_inc(get_noc_addr(red_x[n], red_y[n], sem_part_addr), 1);
            }
            cb_pop_front(cb_part, SBW);

            if ((sb & 1u) && odd_issued < n_odd) {
                const uint32_t next_sb = 2 * odd_issued + 1;
                cb_reserve_back(cb_w1, sb_tiles);
                const uint32_t dst = get_write_ptr(cb_w1);
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, w_addr + (w_tile0 + next_sb * sb_tiles) * TB),
                    dst,
                    sb_bytes,
                    noc_index,
                    vc);
                noc_async_read_barrier();
                cb_push_back(cb_w1, sb_tiles);
                ++odd_issued;
            }
        }
    }

    // Reduction cores 0..NT-1: wait for all G partials, push cb_recv to compute.
    uint32_t red_ptr_c0 = 0;
    if (cid < NT) {
        if constexpr (HAS_BIAS || (KIND == 1u && HAS_SCORE_BIAS && PAR_TOPK)) {
            noc_async_read_barrier();
        }
        noc_semaphore_wait(sem_part, G);
        noc_semaphore_set(sem_part, 0);
        cb_push_back(cb_recv, G_SUM);

        cb_wait_front(cb_red_out, 1);
        const uint32_t rptr = get_read_ptr(cb_red_out);
        if constexpr (NT == 1u) {
            red_ptr_c0 = rptr;
        } else if constexpr (PAR_TOPK) {
            invalidate_l1_cache();
            const volatile tt_l1_ptr uint32_t* rv = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(rptr);
            if (cid < ET) {
                const uint32_t e_base = cid * 32u;
                const uint32_t e_lim = (cid + 1u == ET) ? E - e_base : 32u;
                const uint32_t dst_addr = gather_base + cid * REC_STRIDE;
                if constexpr (KIND == 1u) {
                    const volatile tt_l1_ptr uint32_t* sbias =
                        reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr_base);
                    int64_t bq[32], xq[32];
                    uint32_t hq[32];
                    int64_t lk[K];
                    for (uint32_t j = 0; j < K; ++j) {
                        lk[j] = INT64_MIN;
                    }
                    for (uint32_t e = 0; e < e_lim; ++e) {
                        bq[e] = moe_rf::to_q32(sbias[e]);
                        const int64_t x = moe_rf::to_q32(tile_row0_f32(rv, e));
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
                    SigmoidCand* out_c = (cid == 0)
                        ? reinterpret_cast<SigmoidCand*>(dst_addr)
                        : reinterpret_cast<SigmoidCand*>(scr_base + 128u);
                    for (uint32_t j = 0; j < K; ++j) {
                        out_c[j].key = INT64_MIN;
                        out_c[j].sc = 0;
                        out_c[j].id = E;
                        asm volatile("" ::: "memory");
                        out_c[j].pad = 0;
                    }
                    const uint32_t* last_word = &out_c[K - 1u].pad;
                    for (uint32_t e = 0; e < e_lim; ++e) {
                        if (moe_rf::saturating_add(static_cast<int64_t>(hq[e]) << 2, bq[e]) < lk[K - 1]) {
                            continue;
                        }
                        const uint64_t s = moe_rf::sigmoid_q30(xq[e]);
                        const int64_t v = moe_rf::saturating_add(static_cast<int64_t>(s) << 2, bq[e]);
                        if (v <= out_c[K - 1].key) {
                            continue;  // lower expert ID wins ties
                        }
                        uint32_t j = K - 1;
                        while (j > 0 && v > out_c[j - 1].key) {
                            out_c[j] = out_c[j - 1];
                            --j;
                        }
                        out_c[j].key = v;
                        out_c[j].sc = s;
                        asm volatile("" ::: "memory");
                        out_c[j].id = e_base + e;
                        last_word = &out_c[j].id;
                    }
                    if (cid != 0) {
                        tk::store_done(last_word);
                        noc_async_write(
                            scr_base + 128u,
                            get_noc_addr(red_x[0], red_y[0], dst_addr),
                            REC_STRIDE);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(red_x[0], red_y[0], sem_red_addr), 1);
                    } else {
                        asm volatile("fence" ::: "memory");
                    }
                } else {
                    RawCand* out_c = (cid == 0)
                        ? reinterpret_cast<RawCand*>(dst_addr)
                        : reinterpret_cast<RawCand*>(scr_base);
                    for (uint32_t j = 0; j < K; ++j) {
                        out_c[j].key = 0u;
                        out_c[j].bits = 0u;
                        out_c[j].id = E;
                        out_c[j].pad = 0u;
                    }
                    for (uint32_t e = 0; e < e_lim; ++e) {
                        const uint32_t bits = tile_row0_f32(rv, e);
                        const uint32_t kk = moe_rf::order_key(bits);
                        if (out_c[K - 1].id != E && kk <= out_c[K - 1].key) {
                            continue;  // lower expert ID wins ties
                        }
                        uint32_t j = K - 1;
                        while (j > 0 && (out_c[j - 1].id == E || kk > out_c[j - 1].key)) {
                            out_c[j] = out_c[j - 1];
                            --j;
                        }
                        out_c[j].key = kk;
                        out_c[j].bits = bits;
                        out_c[j].id = e_base + e;
                    }
                    asm volatile("fence" ::: "memory");
                    if (cid != 0) {
                        noc_async_write(
                            scr_base,
                            get_noc_addr(red_x[0], red_y[0], dst_addr),
                            REC_STRIDE);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(red_x[0], red_y[0], sem_red_addr), 1);
                    }
                }
            } else if constexpr (HAS_SLOT) {
                if (cid == ET) {
                    // Send the slot logit word (16 B aligned) to Core 0.
                    noc_async_write(rptr, get_noc_addr(red_x[0], red_y[0], gather_base + ET * REC_STRIDE), 16);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(red_x[0], red_y[0], sem_red_addr), 1);
                }
            }
            cb_pop_front(cb_red_out, 1);
        } else {
            noc_async_write(rptr, get_noc_addr(red_x[0], red_y[0], gather_base + cid * 128), 64);
            noc_async_write(rptr + 1024, get_noc_addr(red_x[0], red_y[0], gather_base + cid * 128 + 64), 64);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(red_x[0], red_y[0], sem_red_addr), 1);
            cb_pop_front(cb_red_out, 1);
        }
    }

    // Core 0: merge top-k, compute Q30 softmax/sigmoid (+ optional shared-expert slot) -> ids_out, w_out.
    if (cid == 0) {
        cb_reserve_back(cb_out_i, 1);
        cb_reserve_back(cb_out_w, 1);
        const uint32_t li = get_write_ptr(cb_out_i);
        const uint32_t lw = get_write_ptr(cb_out_w);
        zero_l1(li, IDS_PAGE > 64 ? IDS_PAGE : 64);
        zero_l1(lw, W_PAGE > 64 ? W_PAGE : 64);

        if constexpr (NT > 1u) {
            constexpr uint32_t WAIT_N = PAR_TOPK ? (ET - 1u + (HAS_SLOT ? 1u : 0u)) : NT;
            noc_semaphore_wait(sem_red, WAIT_N);
            noc_semaphore_set(sem_red, 0);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        uint32_t ti[K];
        uint64_t sc[K];
        uint32_t slot_bits = 0u;

        if constexpr (PAR_TOPK) {
            if constexpr (HAS_SLOT) {
                slot_bits = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gather_base + ET * REC_STRIDE);
            }
            if constexpr (KIND == 1u) {
                int64_t tk[K];
                for (uint32_t j = 0; j < K; ++j) {
                    tk[j] = INT64_MIN;
                    ti[j] = E;
                    sc[j] = 0;
                }
                for (uint32_t t = 0; t < ET; ++t) {
                    const volatile SigmoidCand* cs =
                        reinterpret_cast<const volatile SigmoidCand*>(gather_base + t * REC_STRIDE);
                    for (uint32_t m = 0; m < K; ++m) {
                        const uint32_t id = cs[m].id;
                        if (id >= E) {
                            break;
                        }
                        const int64_t v = cs[m].key;
                        if (ti[K - 1] != E && (v < tk[K - 1] || (v == tk[K - 1] && id > ti[K - 1]))) {
                            break;  // sorted descending within tile
                        }
                        const uint64_t s = cs[m].sc;
                        uint32_t j = K - 1;
                        while (j > 0 && (ti[j - 1] == E || v > tk[j - 1] || (v == tk[j - 1] && id < ti[j - 1]))) {
                            tk[j] = tk[j - 1];
                            ti[j] = ti[j - 1];
                            sc[j] = sc[j - 1];
                            --j;
                        }
                        tk[j] = v;
                        ti[j] = id;
                        sc[j] = s;
                    }
                }
            } else {
                uint32_t tk[K], tb[K];
                for (uint32_t j = 0; j < K; ++j) {
                    tk[j] = 0u;
                    tb[j] = 0u;
                    ti[j] = E;
                }
                for (uint32_t t = 0; t < ET; ++t) {
                    const volatile RawCand* cs =
                        reinterpret_cast<const volatile RawCand*>(gather_base + t * REC_STRIDE);
                    for (uint32_t m = 0; m < K; ++m) {
                        const uint32_t id = cs[m].id;
                        if (id >= E) {
                            break;
                        }
                        const uint32_t kk = cs[m].key;
                        if (ti[K - 1] != E && (kk < tk[K - 1] || (kk == tk[K - 1] && id > ti[K - 1]))) {
                            break;  // sorted descending within tile
                        }
                        const uint32_t bits = cs[m].bits;
                        uint32_t j = K - 1;
                        while (j > 0 && (ti[j - 1] == E || kk > tk[j - 1] || (kk == tk[j - 1] && id < ti[j - 1]))) {
                            tk[j] = tk[j - 1];
                            tb[j] = tb[j - 1];
                            ti[j] = ti[j - 1];
                            --j;
                        }
                        tk[j] = kk;
                        tb[j] = bits;
                        ti[j] = id;
                    }
                }
                if constexpr (KIND == 0u) {
                    const int64_t lmax = moe_rf::to_q32(tb[0]);
                    for (uint32_t j = 0; j < K; ++j) {
                        const uint64_t d = static_cast<uint64_t>(lmax) - static_cast<uint64_t>(moe_rf::to_q32(tb[j]));
                        sc[j] = d > (static_cast<uint64_t>(64) << 32) ? 0 : moe_rf::exp_q30(-static_cast<int64_t>(d));
                    }
                } else {
                    for (uint32_t j = 0; j < K; ++j) {
                        sc[j] = moe_rf::sigmoid_q30(moe_rf::to_q32(tb[j]));
                    }
                }
            }
        } else {
            // Directly read the single reduction tile, or use the serial gather.
            uint32_t vals[E];
            if constexpr (NT == 1u) {
                const volatile tt_l1_ptr uint32_t* rv =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(red_ptr_c0);
                for (uint32_t e = 0; e < E; ++e) {
                    vals[e] = tile_row0_f32(rv, e);
                }
                cb_pop_front(cb_red_out, 1);
            } else {
                const volatile tt_l1_ptr uint32_t* gv =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(gather_base);
                for (uint32_t e = 0; e < E; ++e) {
                    vals[e] = gv[e];
                }
                if constexpr (HAS_SLOT) {
                    slot_bits = gv[E];
                }
            }
            if constexpr (KIND != 1u) {
                uint32_t tk[K];
                for (uint32_t j = 0; j < K; ++j) {
                    tk[j] = 0u;
                    ti[j] = E;
                }
                for (uint32_t e = 0; e < E; ++e) {
                    const uint32_t kk = moe_rf::order_key(vals[e]);
                    if (ti[K - 1] != E && kk <= tk[K - 1]) {
                        continue;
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
                if constexpr (KIND == 0u) {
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
                const volatile tt_l1_ptr uint32_t* sbias =
                    reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(scr_base);
                int64_t bq[E], xq[E];
                uint32_t hq[E];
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
                        continue;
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
        }

        uint64_t sum = 0;
        for (uint32_t j = 0; j < K; ++j) {
            sum += sc[j];
        }
        const uint64_t inv = NORM && sum ? moe_rf::udiv64(SCALE_Q30 << 30, sum) : 0;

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
            ow[K] = moe_rf::q30_to_bf16(moe_rf::sigmoid_q30(moe_rf::to_q32(slot_bits)));
        }
        if constexpr (FIXED_ONES > 0) {
            constexpr uint32_t BASE_OUT = K + (HAS_SLOT ? 1u : 0u);
            for (uint32_t f = 0; f < FIXED_ONES; ++f) {
                oi[BASE_OUT + f] = static_cast<uint16_t>(E + f);
                ow[BASE_OUT + f] = 0x3F80u;
            }
        }
        constexpr uint32_t OUT_N = K + (HAS_SLOT ? 1u : 0u) + FIXED_ONES;
        tk::store_done(ow + ((OUT_N - 1u) & ~1u));
        const auto i_acc = TensorAccessor(i_args, ids_addr, IDS_PAGE);
        const auto w_acc = TensorAccessor(w_args, wout_addr, W_PAGE);
        noc_async_write(li, i_acc.get_noc_addr(0), IDS_PAGE);
        noc_async_write(lw, w_acc.get_noc_addr(0), W_PAGE);
        noc_async_write_barrier();
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
