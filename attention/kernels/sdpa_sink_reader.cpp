// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of paged_sdpa_sink_decode (sdpa_sink.py): reads on-device cur_pos and page_table,
// extracts a KV group's GQA query heads into rows 0..GQA-1 of cb_q, pushes initial (m0, l0),
// and streams paged K and V blocks with double-buffered TRID prefetch (plus additive FP32
// masks on partial boundary blocks) for this core's split slice [my_b0, my_b1).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_m0 = 3, cb_l0 = 4, cb_mask = 5, cb_one = 6;
constexpr uint32_t cb_meta = 8, cb_scr = 9;
constexpr uint32_t TB = 2048;
constexpr uint32_t FB = 4096;
constexpr uint32_t NEG_LARGE_BITS = 0xf16ce3eeu;  // -1e30f (finite, safe under subtract/exp)
constexpr uint32_t ONE_BITS = 0x3f800000u;        // 1.0f

FORCE_INLINE uint32_t bf16_row_word(uint32_t r) {
    return (r < 16 ? r : 16 + r) * 8;
}

FORCE_INLINE void zero_tile_bf16(uint32_t addr) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < TB; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

FORCE_INLINE void copy_bf16_row(uint32_t src, uint32_t sr, uint32_t dst, uint32_t dr) {
    const tt_l1_ptr uint32_t* s = reinterpret_cast<const tt_l1_ptr uint32_t*>(src) + bf16_row_word(sr);
    tt_l1_ptr uint32_t* d = reinterpret_cast<tt_l1_ptr uint32_t*>(dst) + bf16_row_word(dr);
#pragma GCC unroll 8
    for (uint32_t k = 0; k < 8; ++k) {
        d[k] = s[k];
        d[128 + k] = s[128 + k];
    }
}

FORCE_INLINE void zero_tile_fp32(uint32_t addr) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < FB; off += MEM_ZEROS_SIZE) {
        noc_async_read(z, addr + off, MEM_ZEROS_SIZE);
    }
}

FORCE_INLINE void fill_fp32_col0(uint32_t addr, uint32_t bits) {
    tt_l1_ptr uint32_t* p = reinterpret_cast<tt_l1_ptr uint32_t*>(addr);
#pragma GCC unroll 16
    for (uint32_t r = 0; r < 16; ++r) {
        p[r * 16] = bits;
        p[512 + r * 16] = bits;
    }
}

FORCE_INLINE void fill_fp32_tile(uint32_t addr, uint32_t bits) {
    tt_l1_ptr uint32_t* p = reinterpret_cast<tt_l1_ptr uint32_t*>(addr);
#pragma GCC unroll 16
    for (uint32_t i = 0; i < 1024; ++i) {
        p[i] = bits;
    }
}

template <uint32_t GQA>
FORCE_INLINE void build_mask_tile(uint32_t addr, uint32_t lo, uint32_t hi) {
    uint32_t m0[16], m1[16];
#pragma GCC unroll 16
    for (uint32_t c = 0; c < 16; ++c) {
        m0[c] = (c >= lo && c < hi) ? 0u : NEG_LARGE_BITS;
        m1[c] = (c + 16 >= lo && c + 16 < hi) ? 0u : NEG_LARGE_BITS;
    }
    tt_l1_ptr uint32_t* p = reinterpret_cast<tt_l1_ptr uint32_t*>(addr);
    constexpr uint32_t r_top = GQA < 16 ? GQA : 16;
    for (uint32_t r = 0; r < r_top; ++r) {
        tt_l1_ptr uint32_t* f0 = p + r * 16;
        tt_l1_ptr uint32_t* f1 = p + 256 + r * 16;
#pragma GCC unroll 16
        for (uint32_t c = 0; c < 16; ++c) {
            f0[c] = m0[c];
            f1[c] = m1[c];
        }
    }
    if constexpr (GQA > 16) {
        for (uint32_t r = 0; r < GQA - 16; ++r) {
            tt_l1_ptr uint32_t* f2 = p + 512 + r * 16;
            tt_l1_ptr uint32_t* f3 = p + 768 + r * 16;
#pragma GCC unroll 16
            for (uint32_t c = 0; c < 16; ++c) {
                f2[c] = m0[c];
                f3[c] = m1[c];
            }
        }
    }
}

void kernel_main() {
    constexpr auto q_args = TensorAccessorArgs<0>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr uint32_t ct0 = t_args.next_compile_time_args_offset();
    constexpr uint32_t G = get_compile_time_arg_val(ct0 + 0);
    constexpr uint32_t GQA = get_compile_time_arg_val(ct0 + 1);
    constexpr uint32_t D_T = get_compile_time_arg_val(ct0 + 2);
    constexpr uint32_t WINDOW = get_compile_time_arg_val(ct0 + 3);
    constexpr uint32_t S = get_compile_time_arg_val(ct0 + 4);
    constexpr uint32_t HAS_SINKS = get_compile_time_arg_val(ct0 + 5);
    constexpr uint32_t T_BYTES = get_compile_time_arg_val(ct0 + 6);
    constexpr uint32_t T_N = get_compile_time_arg_val(ct0 + 7);
    constexpr uint32_t KV_TB = get_compile_time_arg_val(ct0 + 8);

    uint32_t a = 0;
    const uint32_t q_addr = get_arg_val<uint32_t>(a++);
    const uint32_t k_addr = get_arg_val<uint32_t>(a++);
    const uint32_t v_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t p_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t_addr = get_arg_val<uint32_t>(a++);
    const uint32_t g = get_arg_val<uint32_t>(a++);
    const uint32_t s = get_arg_val<uint32_t>(a++);

    const uint32_t scr = get_write_ptr(cb_scr);
    const uint32_t pos_buf = scr + D_T * TB;
    const uint32_t pt_buf = pos_buf + 128;

    const auto p_acc = TensorAccessor(p_args, p_addr, 4);
    const uint64_t p_src = p_acc.get_noc_addr(0, 0);
    const uint32_t p_at = pos_buf + ((static_cast<uint32_t>(p_src) - pos_buf) & 63);
    noc_async_read(p_src, p_at, 4);

    const auto t_acc = TensorAccessor(t_args, t_addr, T_BYTES);
    const uint64_t t_src = t_acc.get_noc_addr(0, 0);
    const uint32_t t_at = pt_buf + ((static_cast<uint32_t>(t_src) - pt_buf) & 63);
    noc_async_read(t_src, t_at, T_BYTES);

    // Issue Q reads and optional sink read in parallel with pos/page_table
    const auto q_acc = TensorAccessor(q_args, q_addr, TB);
    const uint32_t h0 = g * GQA;
    const uint32_t hr0 = h0 / 32;
    const uint32_t hr1 = (h0 + GQA - 1) / 32;
    if (hr0 == hr1) {
        for (uint32_t d = 0; d < D_T; ++d) {
            noc_async_read_page(hr0 * D_T + d, q_acc, scr + d * TB);
        }
    }

    cb_reserve_back(cb_m0, 1);
    cb_reserve_back(cb_l0, 1);
    const uint32_t m0_dst = get_write_ptr(cb_m0);
    const uint32_t l0_dst = get_write_ptr(cb_l0);
    const bool owns_sink = (HAS_SINKS != 0) && (s == 0);
    if (owns_sink) {
        const auto s_acc = TensorAccessor(s_args, s_addr, FB);
        noc_async_read_page(g, s_acc, m0_dst);
    }

    // Zero cb_q and fill cb_one while NOC reads are in flight
    cb_reserve_back(cb_q, D_T);
    const uint32_t q_dst = get_write_ptr(cb_q);
    for (uint32_t d = 0; d < D_T; ++d) {
        zero_tile_bf16(q_dst + d * TB);
    }
    if (owns_sink) {
        zero_tile_fp32(l0_dst);
    } else {
        zero_tile_fp32(m0_dst);
        zero_tile_fp32(l0_dst);
    }
    cb_reserve_back(cb_one, 1);
    fill_fp32_tile(get_write_ptr(cb_one), ONE_BITS);
    asm volatile("fence" ::: "memory");
    TK_CB_STORE_DONE(get_write_ptr(cb_one) + FB - 4u);
    cb_push_back(cb_one, 1);

    noc_async_read_barrier();
    invalidate_l1_cache();

    if (owns_sink) {
        fill_fp32_col0(l0_dst, ONE_BITS);
        asm volatile("fence" ::: "memory");
    } else {
        fill_fp32_col0(m0_dst, NEG_LARGE_BITS);
        asm volatile("fence" ::: "memory");
    }
    TK_CB_STORE_DONE((owns_sink ? l0_dst : m0_dst) + (512u + 15u * 16u) * 4u);
    cb_push_back(cb_m0, 1);
    cb_push_back(cb_l0, 1);

    const int32_t cur = *reinterpret_cast<volatile tt_l1_ptr int32_t*>(p_at);
    const int32_t end = cur + 1;
    int32_t start = 0;
    if constexpr (WINDOW > 0) {
        const int32_t w0 = end - static_cast<int32_t>(WINDOW);
        if (w0 > 0) {
            start = w0;
        }
    }
    const uint32_t b0 = static_cast<uint32_t>(start) / 32;
    const uint32_t b1 = (end > start) ? (static_cast<uint32_t>(end - 1) / 32 + 1) : b0;
    const uint32_t total = (b1 > b0 && b1 <= T_N) ? (b1 - b0) : 0;

    uint32_t my_b0 = b0, my_b1 = b0;
    if (total > 0) {
        const uint32_t per = (total + S - 1) / S;
        const uint32_t off0 = s * per;
        const uint32_t off1 = off0 + per < total ? off0 + per : total;
        if (off0 < total) {
            my_b0 = b0 + off0;
            my_b1 = b0 + off1;
        }
    }
    const uint32_t my_n = my_b1 - my_b0;
    const uint32_t m_first = (my_n > 0 && my_b0 == b0 && (static_cast<uint32_t>(start) & 31u) != 0) ? 1u : 0u;
    const uint32_t m_last = (my_n > 0 && my_b1 == b1 && (static_cast<uint32_t>(end) & 31u) != 0) ? 1u : 0u;

    cb_reserve_back(cb_meta, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
    meta[0] = my_n;
    meta[1] = m_first;
    meta[2] = m_last;
    asm volatile("fence" ::: "memory");
    TK_CB_STORE_DONE(meta + 2u);
    cb_push_back(cb_meta, 1);

    if (hr0 == hr1) {
        const uint32_t r0 = h0 % 32;
        for (uint32_t d = 0; d < D_T; ++d) {
            for (uint32_t q = 0; q < GQA; ++q) {
                copy_bf16_row(scr + d * TB, r0 + q, q_dst + d * TB, q);
            }
        }
    } else {
        const uint32_t first_n = 32 - (h0 % 32);
        for (uint32_t d = 0; d < D_T; ++d) {
            noc_async_read_page(hr0 * D_T + d, q_acc, scr + d * TB);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t d = 0; d < D_T; ++d) {
            for (uint32_t q = 0; q < first_n; ++q) {
                copy_bf16_row(scr + d * TB, (h0 % 32) + q, q_dst + d * TB, q);
            }
            noc_async_read_page(hr1 * D_T + d, q_acc, scr + d * TB);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t d = 0; d < D_T; ++d) {
            for (uint32_t q = first_n; q < GQA; ++q) {
                copy_bf16_row(scr + d * TB, q - first_n, q_dst + d * TB, q);
            }
        }
    }
    asm volatile("fence" ::: "memory");
    if constexpr (D_T > 0u && GQA > 0u) {
        TK_CB_STORE_DONE(q_dst + (D_T - 1u) * TB + bf16_row_word(GQA - 1u) * 4u + 540u);
    }
    cb_push_back(cb_q, D_T);

    if (my_n == 0) {
        return;
    }

    volatile tt_l1_ptr uint32_t* pt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(t_at);
    const auto k_acc = TensorAccessor(k_args, k_addr, KV_TB);
    const auto v_acc = TensorAccessor(v_args, v_addr, KV_TB);

    // Prime block 0: issue K(0) on trid=1 and V(0) on trid=3 immediately
    const uint32_t pb0 = pt[my_b0];
    const uint32_t base0 = (pb0 * G + g) * D_T;
    cb_reserve_back(cb_k, D_T);
    const uint32_t k0_dst = get_write_ptr(cb_k);
    noc_async_read_set_trid(1);
    for (uint32_t d = 0; d < D_T; ++d) {
        noc_async_read_page(base0 + d, k_acc, k0_dst + d * KV_TB);
    }
    cb_reserve_back(cb_v, D_T);
    const uint32_t v0_dst = get_write_ptr(cb_v);
    noc_async_read_set_trid(3);
    for (uint32_t d = 0; d < D_T; ++d) {
        noc_async_read_page(base0 + d, v_acc, v0_dst + d * KV_TB);
    }

    for (uint32_t bi = 0; bi < my_n; ++bi) {
        const uint32_t b = my_b0 + bi;
        const uint32_t tk = 1u + (bi & 1u);
        const uint32_t tv = 3u + (bi & 1u);

        const bool has_mask = (bi == 0 && m_first != 0) || (bi == my_n - 1 && m_last != 0);
        if (has_mask) {
            const uint32_t k0 = b * 32;
            const uint32_t lo = (static_cast<uint32_t>(start) > k0) ? (static_cast<uint32_t>(start) - k0) : 0u;
            const uint32_t hi = (static_cast<uint32_t>(end) < k0 + 32) ? (static_cast<uint32_t>(end) - k0) : 32u;
            cb_reserve_back(cb_mask, 1);
            build_mask_tile<GQA>(get_write_ptr(cb_mask), lo, hi);
            asm volatile("fence" ::: "memory");
            if constexpr (GQA > 0u) {
                TK_CB_STORE_DONE(get_write_ptr(cb_mask) + ((GQA > 16u ? 768u + (GQA - 17u) * 16u : 256u + (GQA - 1u) * 16u) + 15u) * 4u);
            }
            cb_push_back(cb_mask, 1);
        }

        // Wait K(bi) only, push to compute, immediately prefetch K(bi+1)
        noc_async_read_barrier_with_trid(tk);
        cb_push_back(cb_k, D_T);
        if (bi + 1 < my_n) {
            const uint32_t nbase = (pt[b + 1] * G + g) * D_T;
            cb_reserve_back(cb_k, D_T);
            const uint32_t nk_dst = get_write_ptr(cb_k);
            noc_async_read_set_trid(1u + ((bi + 1u) & 1u));
            for (uint32_t d = 0; d < D_T; ++d) {
                noc_async_read_page(nbase + d, k_acc, nk_dst + d * KV_TB);
            }
        }

        // Wait V(bi) only, push to compute, immediately prefetch V(bi+1)
        noc_async_read_barrier_with_trid(tv);
        cb_push_back(cb_v, D_T);
        if (bi + 1 < my_n) {
            const uint32_t nbase = (pt[b + 1] * G + g) * D_T;
            cb_reserve_back(cb_v, D_T);
            const uint32_t nv_dst = get_write_ptr(cb_v);
            noc_async_read_set_trid(3u + ((bi + 1u) & 1u));
            for (uint32_t d = 0; d < D_T; ++d) {
                noc_async_read_page(nbase + d, v_acc, nv_dst + d * KV_TB);
            }
        }
    }
    noc_async_read_set_trid(0);
}
