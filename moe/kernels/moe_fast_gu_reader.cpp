// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of moe/moe_fast.py gate_up_fast kernel: consumes moe8.pack() tensors (P["gu"],
// P["gu_table"]), overlaps ids/weights/table startup with incremental KW-tile x loading via
// zero-division bank stepping, issues DRAM weight reads ahead of x reads during the first unit,
// streams per-unit gate/up bias when BIAS=1, and reuses cb_x in L1 for subsequent units.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"
#include "split.h"

namespace mfast {

constexpr uint32_t BF_TILE = 2048;

template <uint32_t MAX_REQ>
inline void read_dram_chunked(uint32_t bank, uint32_t src_off, uint32_t dst_l1, uint32_t bytes, uint32_t vc) {
    uint32_t off = 0;
    while (off < bytes) {
        const uint32_t rem = bytes - off;
        const uint32_t len = (MAX_REQ > 0 && rem > MAX_REQ) ? MAX_REQ : rem;
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, src_off + off), dst_l1 + off, len, noc_index, vc);
        off += len;
    }
}

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

template <uint32_t X_MODE, typename Acc>
FORCE_INLINE uint64_t next_x_addr(uint32_t page, uint32_t x_addr, uint32_t& xb, uint32_t& xoff, const Acc& acc) {
    if constexpr (X_MODE == 1) {
        const uint64_t a = get_noc_addr_from_bank_id<false>(xb, x_addr + xoff);
        if (++xb == NUM_L1_BANKS) {
            xb = 0;
            xoff += BF_TILE;
        }
        return a;
    } else if constexpr (X_MODE == 2) {
        const uint64_t a = get_noc_addr_from_bank_id<true>(xb, x_addr + xoff);
        if (++xb == NUM_DRAM_BANKS) {
            xb = 0;
            xoff += BF_TILE;
        }
        return a;
    } else {
        return acc.get_noc_addr(page);
    }
}

}  // namespace mfast

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t CPB = get_compile_time_arg_val(4);
    constexpr uint32_t BANKS = get_compile_time_arg_val(5);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(6);
    constexpr bool IDS32 = get_compile_time_arg_val(7) != 0;
    constexpr bool CONTIG = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(9);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t RING = get_compile_time_arg_val(10);
    constexpr uint32_t WCH = get_compile_time_arg_val(11);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(12);
    constexpr uint32_t XROWS = get_compile_time_arg_val(13);
    constexpr bool SPLIT_LAST = get_compile_time_arg_val(14) != 0;
    constexpr bool COMPACT = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t G = get_compile_time_arg_val(16);
    constexpr bool BIAS = get_compile_time_arg_val(17) != 0;
    constexpr uint32_t TB = get_compile_time_arg_val(18);
    constexpr bool GROUP_SPLIT = get_compile_time_arg_val(19) != 0;
    constexpr uint32_t X_MODE = get_compile_time_arg_val(20);
    constexpr bool X_INCR = get_compile_time_arg_val(21) != 0;
    constexpr auto x_args = TensorAccessorArgs<22>();
    constexpr auto i_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * NC;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t TID0 = 1;
    static_assert(
        KT % KW == 0 && K <= 16 && RING >= 1 && RING <= 4 && WCH >= RING + 1 && G >= 1
            && (!COMPACT || (G == 1 && !BIAS)) && (!SPLIT_LAST || G == 1) && (!GROUP_SPLIT || (G > 1 && !SPLIT_LAST && !COMPACT)),
        "moe_fast_gu reader");

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_ws = 2, cb_meta = 3, cb_b = 5, cb_bst = 6, cb_scr = 9;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    [[maybe_unused]] const auto x_acc = TensorAccessor(x_args, x_addr, mfast::BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const auto w_acc = TensorAccessor(w_args, w_addr, 64);
    const auto t_acc = TensorAccessor(t_args, t_addr, 64);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    constexpr uint32_t Q = PAIRS / BANKS, R = PAIRS % BANKS;
    constexpr uint32_t MAX_UNITS = (K + CPB - 1u) / CPB;
    const uint32_t my_units = SPLIT_LAST ? MAX_UNITS : ((j < K) ? ((K - 1u - j) / CPB + 1u) : 0u);
    constexpr uint32_t KG = K * G;
    const uint32_t my_total = GROUP_SPLIT ? ((j < KG) ? ((KG - 1u - j) / CPB + 1u) : 0u) : (my_units * G);
    auto slot_of = [&](uint32_t u) -> uint32_t {
        if constexpr (SPLIT_LAST) {
            return (u + 1u == MAX_UNITS) ? (K - 1u) : (j + u * CPB);
        } else {
            return j + u * CPB;
        }
    };
    auto wi_slot = [&](uint32_t wi) -> uint32_t {
        return GROUP_SPLIT ? ((j + wi * CPB) / G) : slot_of(wi / G);
    };
    auto wi_group = [&](uint32_t wi) -> uint32_t {
        return GROUP_SPLIT ? ((j + wi * CPB) % G) : (wi % G);
    };

    if constexpr (X_INCR) {
        if (my_total == 0u) {
            if constexpr (COMPACT) {
                cb_reserve_back(cb_meta, 1);
                cb_push_back(cb_meta, 1);
            }
            return;
        }
    }

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read_set_trid(5);
    noc_async_read(i_acc.get_noc_addr(0), scr, 64);
    noc_async_read(w_acc.get_noc_addr(0), scr + 64, 64);

    constexpr uint32_t MAX_TOTAL = GROUP_SPLIT ? ((KG + CPB - 1u) / CPB) : (MAX_UNITS * G);
    if constexpr (!COMPACT) {
        cb_reserve_back(cb_ws, MAX_TOTAL);
    }
    const uint32_t lws_base = COMPACT ? 0u : get_write_ptr(cb_ws);
    uint32_t lb_base = 0u;
    uint32_t stg_base = 0u;
    if constexpr (BIAS) {
        constexpr uint32_t BST_PAGES = (MAX_TOTAL * NC * 64u + mfast::BF_TILE - 1u) / mfast::BF_TILE;
        cb_reserve_back(cb_b, MAX_TOTAL * NC);
        lb_base = get_write_ptr(cb_b);
        cb_reserve_back(cb_bst, BST_PAGES);
        stg_base = get_write_ptr(cb_bst);
    }
    cb_reserve_back(cb_x, KT);
    const uint32_t lx = get_write_ptr(cb_x);
    uint32_t xb = 0, xoff = 0;

    noc_async_read_set_trid(6);
    if constexpr (!COMPACT) {
        mfast::zero_bytes(z, lws_base, my_total * mfast::BF_TILE);
    }
    if constexpr (BIAS) {
        if constexpr (X_INCR) {
            mfast::zero_bytes(z, lb_base, NC * mfast::BF_TILE);
        } else {
            mfast::zero_bytes(z, lb_base, my_total * NC * mfast::BF_TILE);
        }
    }
    if constexpr (X_INCR) {
        if constexpr (XROWS == 1) {
            mfast::zero_bytes(z, lx, KW * mfast::BF_TILE);
        }
    } else if constexpr (XROWS == 1) {
        mfast::zero_bytes(z, lx, KT * mfast::BF_TILE);
    } else if constexpr (XROWS == 0) {
        for (uint32_t k = 0; k < KT; ++k) {
            const uint64_t xa = mfast::next_x_addr<X_MODE>(k, x_addr, xb, xoff, x_acc);
            noc_async_read(xa, lx + k * mfast::BF_TILE, mfast::BF_TILE);
        }
    }

    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_barrier_with_trid(5);
    invalidate_l1_cache();

    volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr);
    volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    volatile tt_l1_ptr uint16_t* wts = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + 64);

    const uint32_t rows = scr + 128;
    noc_async_read_set_trid(7);
    const uint32_t tbl_n = GROUP_SPLIT ? my_total : my_units;
    for (uint32_t u = 0; u < tbl_n; ++u) {
        const uint32_t s = GROUP_SPLIT ? wi_slot(u) : slot_of(u);
        noc_async_read_page(IDS32 ? ids32[s] : ids16[s], t_acc, rows + u * 64);
    }

    if constexpr (COMPACT) {
        cb_reserve_back(cb_meta, 1);
        volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
        for (uint32_t u = 0; u < my_units; ++u) {
            const uint32_t s = slot_of(u);
            const uint32_t e = IDS32 ? ids32[s] : ids16[s];
            const uint32_t rank = (bank + BANKS - (e % BANKS)) % BANKS;
            const uint32_t pc = Q + (rank < R ? 1u : 0u);
            uint32_t p_take = pc;
            if constexpr (SPLIT_LAST) {
                if (u + 1u == MAX_UNITS) {
                    const uint32_t p_lo = pc / 2u;
                    p_take = (j == 0u) ? p_lo : (pc - p_lo);
                }
            }
            meta[u] = (static_cast<uint32_t>(wts[s]) << 16) | (p_take & 0xFFFFu);
        }
        asm volatile("fence" ::: "memory");
        if (my_units != 0u) {
            TK_CB_STORE_DONE(meta + my_units - 1u);
        }
        cb_push_back(cb_meta, 1);
    } else {
        (void)cb_meta;
    }

    auto issue_bias_read = [&](uint32_t wi_i) {
        const uint32_t s_i = wi_slot(wi_i);
        const uint32_t gi_i = wi_group(wi_i);
        const uint32_t e_i = IDS32 ? ids32[s_i] : ids16[s_i];
        const uint32_t row_i = GROUP_SPLIT ? wi_i : (wi_i / G);
        const uint32_t off_i = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows + row_i * 64)[bank];
        const uint32_t rank_i = (bank + BANKS - (e_i % BANKS)) % BANKS;
        const uint32_t cnt_i = 2u * (Q + (rank_i < R ? 1u : 0u));
        const uint32_t gcnt_i =
            (cnt_i > gi_i * NC) ? ((cnt_i - gi_i * NC < NC) ? (cnt_i - gi_i * NC) : NC) : 0u;
        if (gcnt_i > 0u) {
            noc_async_read_set_trid(7);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, gu_addr + off_i + KT * cnt_i * TB + gi_i * NC * 64u),
                stg_base + wi_i * NC * 64u,
                gcnt_i * 64u,
                noc_index,
                vc);
        }
    };

    auto unpack_bias = [&](uint32_t wi_i) {
        const uint32_t s_i = wi_slot(wi_i);
        const uint32_t gi_i = wi_group(wi_i);
        const uint32_t e_i = IDS32 ? ids32[s_i] : ids16[s_i];
        const uint32_t rank_i = (bank + BANKS - (e_i % BANKS)) % BANKS;
        const uint32_t cnt_i = 2u * (Q + (rank_i < R ? 1u : 0u));
        const uint32_t gcnt_i =
            (cnt_i > gi_i * NC) ? ((cnt_i - gi_i * NC < NC) ? (cnt_i - gi_i * NC) : NC) : 0u;
        const uint32_t bt_base = lb_base + wi_i * NC * mfast::BF_TILE;
        const uint32_t stg = stg_base + wi_i * NC * 64u;
        for (uint32_t t = 0; t < gcnt_i; ++t) {
            const volatile tt_l1_ptr uint32_t* s0 =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(stg + t * 64u);
            volatile tt_l1_ptr uint32_t* d0 =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bt_base + t * mfast::BF_TILE);
            volatile tt_l1_ptr uint32_t* d1 =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bt_base + t * mfast::BF_TILE + 512u);
            for (uint32_t q = 0; q < 8u; ++q) {
                d0[q] = s0[q];
                d1[q] = s0[8u + q];
            }
        }
        asm volatile("fence" ::: "memory");
        if (gcnt_i != 0u) {
            TK_CB_STORE_DONE(bt_base + (gcnt_i - 1u) * mfast::BF_TILE + 540u);
        }
        cb_push_back(cb_b, NC);
    };

    if constexpr (!X_INCR) {
        if constexpr (!COMPACT || BIAS || XROWS != 2) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(6);
        }
        if constexpr (XROWS > 0) {
            noc_async_read_set_trid(6);
            for (uint32_t k = 0; k < KT; ++k) {
                const uint64_t xa = mfast::next_x_addr<X_MODE>(k, x_addr, xb, xoff, x_acc);
                const uint32_t xd = lx + k * mfast::BF_TILE;
                noc_async_read(xa, xd, 32);
                noc_async_read(xa + 512, xd + 512, 32);
            }
        }
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(7);
        invalidate_l1_cache();
        if constexpr (XROWS > 0) {
            noc_async_read_barrier_with_trid(6);
        }
        cb_push_back(cb_x, KT);

        if constexpr (!COMPACT) {
            for (uint32_t wi = 0; wi < my_total; ++wi) {
                const uint32_t s = wi_slot(wi);
                const uint16_t wv = wts[s];
                const uint32_t t = lws_base + wi * mfast::BF_TILE;
                volatile tt_l1_ptr uint16_t* r0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(t);
                for (uint32_t c = 0; c < 16; ++c) {
                    r0[c] = wv;
                    r0[256 + c] = wv;
                }
            }
            asm volatile("fence" ::: "memory");
            if (my_total > 0u) {
                TK_CB_STORE_DONE(lws_base + (my_total - 1u) * mfast::BF_TILE + 540u);
                cb_push_back(cb_ws, my_total);
            }
        }
        if constexpr (BIAS) {
            for (uint32_t wi = 0; wi < my_total; ++wi) {
                issue_bias_read(wi);
            }
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(7);
            invalidate_l1_cache();
            for (uint32_t wi = 0; wi < my_total; ++wi) {
                unpack_bias(wi);
            }
        }
    } else {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(7);
        invalidate_l1_cache();
        if constexpr (BIAS) {
            issue_bias_read(0u);
        }
    }

    const uint32_t w_base = get_write_ptr(cb_w);
    uint32_t ring_n = 0;
    uint32_t ring_head = 0;
    uint32_t cb_slot = 0;
    uint8_t slot_clean_from[WCH];
    for (uint32_t q = 0; q < WCH; ++q) {
        slot_clean_from[q] = static_cast<uint8_t>(NC);
    }

    uint32_t g = 0;
    for (uint32_t wi = 0; wi < my_total; ++wi) {
        const uint32_t u = GROUP_SPLIT ? wi : (wi / G);
        const uint32_t s = wi_slot(wi);
        const uint32_t gi = wi_group(wi);
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        const uint32_t off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows + u * 64)[bank];
        const uint32_t rank = (bank + BANKS - (e % BANKS)) % BANKS;
        const uint32_t pc = Q + (rank < R ? 1u : 0u);
        const uint32_t cnt = 2u * pc;
        const uint32_t gcnt = (G == 1u)
            ? cnt
            : ((cnt > gi * NC) ? ((cnt - gi * NC < NC) ? (cnt - gi * NC) : NC) : 0u);
        const uint32_t goff = off + gi * KT * NC * TB;
        uint32_t p_off = 0u;
        uint32_t sub_gcnt = gcnt;
        if constexpr (SPLIT_LAST) {
            if (u + 1u == MAX_UNITS) {
                const uint32_t p_lo = pc / 2u;
                p_off = (j == 0u) ? 0u : p_lo;
                sub_gcnt = 2u * ((j == 0u) ? p_lo : (pc - p_lo));
            }
        }
        const uint32_t col_off_b = (2u * p_off) * TB;

        for (uint32_t c = 0; c < CHUNKS; ++c, ++g) {
            const bool writer_chunk = SPLIT && tk::split_writer<SPLIT_ARG>(g);
            if (!writer_chunk) {
                cb_reserve_back(cb_w, (ring_n + 1) * CH_TILES);
                uint32_t dst = get_write_ptr(cb_w) + ring_n * CH_BYTES;
                if (dst >= w_base + W_BYTES) {
                    dst -= W_BYTES;
                }
                const uint32_t src = gu_addr + goff + c * KW * gcnt * TB;
                noc_async_read_set_trid(TID0 + ring_head);
                if constexpr (COMPACT) {
                    if (CONTIG && sub_gcnt == gcnt && p_off == 0u) {
                        if (sub_gcnt > 0u) {
                            mfast::read_dram_chunked<MAX_REQ>(bank, src, dst, KW * sub_gcnt * TB, vc);
                        }
                    } else {
                        for (uint32_t k = 0; k < KW; ++k) {
                            if (sub_gcnt > 0u) {
                                noc_async_read(
                                    get_noc_addr_from_bank_id<true>(bank, src + k * gcnt * TB + col_off_b),
                                    dst + k * sub_gcnt * TB,
                                    sub_gcnt * TB,
                                    noc_index,
                                    vc);
                            }
                        }
                    }
                } else if (CONTIG && sub_gcnt == NC && p_off == 0u) {
                    mfast::read_dram_chunked<MAX_REQ>(bank, src, dst, CH_BYTES, vc);
                    slot_clean_from[cb_slot] = static_cast<uint8_t>(NC);
                } else {
                    const bool need_zero = (sub_gcnt < slot_clean_from[cb_slot]);
                    for (uint32_t k = 0; k < KW; ++k) {
                        if (sub_gcnt > 0u) {
                            noc_async_read(
                                get_noc_addr_from_bank_id<true>(bank, src + k * gcnt * TB + col_off_b),
                                dst + k * NC * TB,
                                sub_gcnt * TB,
                                noc_index,
                                vc);
                        }
                        if (need_zero) {
                            mfast::zero_bytes(z, dst + (k * NC + sub_gcnt) * TB, (NC - sub_gcnt) * TB);
                        }
                    }
                    slot_clean_from[cb_slot] = static_cast<uint8_t>(sub_gcnt);
                }
                cb_slot = (cb_slot + 1 == WCH) ? 0 : cb_slot + 1;
                ++ring_n;
                ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
            }

            if constexpr (X_INCR) {
                if (c == 0u) {
                    if (wi == 0u) {
                        if constexpr (!COMPACT || BIAS || XROWS == 1) {
                            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                            }
                            noc_async_read_barrier_with_trid(6);
                        }
                        if constexpr (!COMPACT) {
                            for (uint32_t wj = 0; wj < my_total; ++wj) {
                                const uint32_t sj = wi_slot(wj);
                                const uint16_t wv = wts[sj];
                                const uint32_t t = lws_base + wj * mfast::BF_TILE;
                                volatile tt_l1_ptr uint16_t* r0 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(t);
                                for (uint32_t q = 0; q < 16; ++q) {
                                    r0[q] = wv;
                                    r0[256 + q] = wv;
                                }
                            }
                            asm volatile("fence" ::: "memory");
                            if (my_total != 0u) {
                                TK_CB_STORE_DONE(lws_base + (my_total - 1u) * mfast::BF_TILE + 540u);
                            }
                            cb_push_back(cb_ws, my_total);
                        }
                        if constexpr (BIAS) {
                            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                            }
                            noc_async_read_barrier_with_trid(7);
                            invalidate_l1_cache();
                            unpack_bias(0u);
                            if (1u < my_total) {
                                issue_bias_read(1u);
                            }
                        }
                    } else if constexpr (BIAS) {
                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                        }
                        noc_async_read_barrier_with_trid(6);
                        noc_async_read_barrier_with_trid(7);
                        invalidate_l1_cache();
                        unpack_bias(wi);
                        if (wi + 1u < my_total) {
                            issue_bias_read(wi + 1u);
                            noc_async_read_set_trid(6);
                            mfast::zero_bytes(z, lb_base + (wi + 1u) * NC * mfast::BF_TILE, NC * mfast::BF_TILE);
                        }
                    }
                }

                if (wi == 0u) {
                    const uint32_t k0 = c * KW;
                    if constexpr (XROWS > 0) {
                        if constexpr (XROWS == 1) {
                            if (c > 0u) {
                                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                                }
                                noc_async_read_barrier_with_trid(6);
                            }
                        }
                        noc_async_read_set_trid(6);
                        for (uint32_t k = 0; k < KW; ++k) {
                            const uint64_t xa = mfast::next_x_addr<X_MODE>(k0 + k, x_addr, xb, xoff, x_acc);
                            const uint32_t xd = lx + (k0 + k) * mfast::BF_TILE;
                            noc_async_read(xa, xd, 32);
                            noc_async_read(xa + 512, xd + 512, 32);
                        }
                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                        }
                        noc_async_read_barrier_with_trid(6);
                        cb_push_back(cb_x, KW);
                        if constexpr (XROWS == 1) {
                            if (c + 1u < CHUNKS || (BIAS && c == 0u && 1u < my_total)) {
                                noc_async_read_set_trid(6);
                                if (c + 1u < CHUNKS) {
                                    mfast::zero_bytes(z, lx + (k0 + KW) * mfast::BF_TILE, KW * mfast::BF_TILE);
                                }
                                if constexpr (BIAS) {
                                    if (c == 0u && 1u < my_total) {
                                        mfast::zero_bytes(z, lb_base + NC * mfast::BF_TILE, NC * mfast::BF_TILE);
                                    }
                                }
                            }
                        } else if constexpr (BIAS) {
                            if (c == 0u && 1u < my_total) {
                                noc_async_read_set_trid(6);
                                mfast::zero_bytes(z, lb_base + NC * mfast::BF_TILE, NC * mfast::BF_TILE);
                            }
                        }
                    } else {
                        noc_async_read_set_trid(6);
                        for (uint32_t k = 0; k < KW; ++k) {
                            const uint64_t xa = mfast::next_x_addr<X_MODE>(k0 + k, x_addr, xb, xoff, x_acc);
                            noc_async_read(xa, lx + (k0 + k) * mfast::BF_TILE, mfast::BF_TILE);
                        }
                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                        }
                        noc_async_read_barrier_with_trid(6);
                        cb_push_back(cb_x, KW);
                        if constexpr (BIAS) {
                            if (c == 0u && 1u < my_total) {
                                noc_async_read_set_trid(6);
                                mfast::zero_bytes(z, lb_base + NC * mfast::BF_TILE, NC * mfast::BF_TILE);
                            }
                        }
                    }
                }
            }

            if (!writer_chunk && ring_n == RING) {
                const uint32_t tail = (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(TID0 + tail);
                cb_push_back(cb_w, CH_TILES);
                --ring_n;
            }
        }
    }
    noc_async_read_barrier();
    while (ring_n > 0) {
        cb_push_back(cb_w, CH_TILES);
        --ring_n;
    }
    noc_async_read_set_trid(0);
}
