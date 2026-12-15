// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of moe/moe_fast.py's TRID-ring gate_up_fast kernel: streams the writer's share of
// weight chunks through a TRID ring into c_4, then pipelines all unit output pages to h with
// a single write barrier at the end.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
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

}  // namespace mfast

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t CPB = get_compile_time_arg_val(2);
    constexpr uint32_t BANKS = get_compile_time_arg_val(3);
    constexpr uint32_t PAIRS = get_compile_time_arg_val(4);
    constexpr bool IDS32 = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(6);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t KT = get_compile_time_arg_val(7);
    constexpr uint32_t KW = get_compile_time_arg_val(8);
    constexpr bool CONTIG = get_compile_time_arg_val(9) != 0;
    constexpr uint32_t RING = get_compile_time_arg_val(10);
    constexpr uint32_t WCH = get_compile_time_arg_val(11);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(12);
    constexpr bool SPLIT_LAST = get_compile_time_arg_val(13) != 0;
    constexpr bool COMPACT = get_compile_time_arg_val(14) != 0;
    constexpr uint32_t G = get_compile_time_arg_val(15);
    constexpr uint32_t TB = get_compile_time_arg_val(16);
    constexpr bool GROUP_SPLIT = get_compile_time_arg_val(17) != 0;
    constexpr auto h_args = TensorAccessorArgs<18>();
    constexpr auto i_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();

    constexpr uint32_t H = NC / 2;
    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * NC;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t Q = PAIRS / BANKS, R = PAIRS % BANKS;
    constexpr uint32_t TID0 = 8;
    static_assert(
        RING >= 1 && RING <= 4 && WCH >= RING + 1 && G >= 1 && (!COMPACT || G == 1) && (!SPLIT_LAST || G == 1),
        "moe_fast_gu writer");

    constexpr uint32_t cb_w2 = 4, cb_scr = 10, cb_out = 16;

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j = get_arg_val<uint32_t>(a++);
    const uint32_t gu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t_addr = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    const auto h_acc = TensorAccessor(h_args, h_addr, mfast::BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read(i_acc.get_noc_addr(0), scr, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr);
    volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);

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

    if constexpr (SPLIT) {
        const auto t_acc = TensorAccessor(t_args, t_addr, 64);
        const uint32_t rows = scr + 64;
        const uint32_t tbl_n = GROUP_SPLIT ? my_total : my_units;
        for (uint32_t u = 0; u < tbl_n; ++u) {
            const uint32_t s = GROUP_SPLIT ? wi_slot(u) : slot_of(u);
            noc_async_read_page(IDS32 ? ids32[s] : ids16[s], t_acc, rows + u * 64);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        const uint32_t w_base = get_write_ptr(cb_w2);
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
            {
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
                    if (!tk::split_writer<SPLIT_ARG>(g)) {
                        continue;
                    }
                    cb_reserve_back(cb_w2, (ring_n + 1) * CH_TILES);
                    uint32_t dst = get_write_ptr(cb_w2) + ring_n * CH_BYTES;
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
                if (ring_n == RING) {
                    const uint32_t tail = (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                    }
                    noc_async_read_barrier_with_trid(TID0 + tail);
                    cb_push_back(cb_w2, CH_TILES);
                    --ring_n;
                }
                }
            }
        }
        noc_async_read_barrier();
        while (ring_n > 0) {
            cb_push_back(cb_w2, CH_TILES);
            --ring_n;
        }
        noc_async_read_set_trid(0);
    }

    uint32_t total_pages = 0;
    uint32_t rd_base = 0;
    bool have_base = false;
    for (uint32_t wi = 0; wi < my_total; ++wi) {
        const uint32_t u = GROUP_SPLIT ? wi : (wi / G);
        const uint32_t s = wi_slot(wi);
        const uint32_t gi = wi_group(wi);
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        const uint32_t rank = (bank + BANKS - (e % BANKS)) % BANKS;
        const uint32_t pc = Q + (rank < R ? 1u : 0u);
        const uint32_t p0 = rank * Q + (rank < R ? rank : R);
        {
            uint32_t p_off = 0u;
            uint32_t p_take = (G == 1u)
                ? pc
                : ((pc > gi * H) ? ((pc - gi * H < H) ? (pc - gi * H) : H) : 0u);
            if constexpr (SPLIT_LAST) {
                if (u + 1u == MAX_UNITS) {
                    const uint32_t p_lo = pc / 2u;
                    p_off = (j == 0u) ? 0u : p_lo;
                    p_take = (j == 0u) ? p_lo : (pc - p_lo);
                }
            }
            const uint32_t step_pages = COMPACT ? p_take : H;
            if (step_pages == 0u) {
                continue;
            }
            cb_wait_front(cb_out, total_pages + step_pages);
            if (!have_base) {
                rd_base = get_read_ptr(cb_out);
                have_base = true;
            }
            const uint32_t rd = rd_base + total_pages * mfast::BF_TILE;
            for (uint32_t p = 0; p < p_take; ++p) {
                noc_async_write_page(s * PAIRS + p0 + gi * H + p_off + p, h_acc, rd + p * mfast::BF_TILE);
            }
            total_pages += step_pages;
        }
    }
    noc_async_write_barrier();
    if (total_pages > 0u) {
        cb_pop_front(cb_out, total_pages);
    }
}
