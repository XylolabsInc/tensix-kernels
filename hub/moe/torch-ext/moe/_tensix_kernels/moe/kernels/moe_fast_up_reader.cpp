// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of moe/moe_relu2.py up_relu2_fast kernel: overlaps ids/weights/table startup with
// incremental KW-tile x loading via zero-division bank stepping, issues DRAM weight reads ahead
// of x reads during the first unit, and reuses all KT tiles of cb_x in L1 for subsequent units.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"
#include "split.h"

namespace mup {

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

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

}  // namespace mup

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t K = get_compile_time_arg_val(3);
    constexpr uint32_t CPB = get_compile_time_arg_val(4);
    constexpr uint32_t BANKS = get_compile_time_arg_val(5);
    constexpr uint32_t IT = get_compile_time_arg_val(6);
    constexpr bool IDS32 = get_compile_time_arg_val(7) != 0;
    constexpr bool CONTIG = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(9);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t RING = get_compile_time_arg_val(10);
    constexpr uint32_t WCH = get_compile_time_arg_val(11);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(12);
    constexpr uint32_t XROWS = get_compile_time_arg_val(13);
    constexpr uint32_t G = get_compile_time_arg_val(14);
    constexpr bool GROUP_SPLIT = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t X_MODE = get_compile_time_arg_val(16);
    constexpr bool X_INCR = get_compile_time_arg_val(17) != 0;
    constexpr uint32_t TB = get_compile_time_arg_val(18);
    constexpr auto x_args = TensorAccessorArgs<19>();
    constexpr auto i_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * NC;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t TID0 = 1;
    static_assert(
        KT % KW == 0 && K <= 16 && NC >= 1 && NC <= 4 && RING >= 1 && RING <= 4 && WCH >= RING + 1 && G >= 1,
        "moe_fast_up reader");

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_meta = 3, cb_scr = 9;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t up_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    [[maybe_unused]] const auto x_acc = TensorAccessor(x_args, x_addr, mup::BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const auto w_acc = TensorAccessor(w_args, w_addr, 64);
    const auto t_acc = TensorAccessor(t_args, t_addr, 64);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    constexpr uint32_t Q = IT / BANKS, R = IT % BANKS;
    const uint32_t my_slots = (j < K) ? ((K - 1u - j) / CPB + 1u) : 0u;
    constexpr uint32_t KG = K * G;
    const uint32_t my_total = GROUP_SPLIT ? ((j < KG) ? ((KG - 1u - j) / CPB + 1u) : 0u) : (my_slots * G);
    auto wi_slot = [&](uint32_t wi) -> uint32_t {
        return GROUP_SPLIT ? ((j + wi * CPB) / G) : (j + (wi / G) * CPB);
    };
    auto wi_group = [&](uint32_t wi) -> uint32_t {
        return GROUP_SPLIT ? ((j + wi * CPB) % G) : (wi % G);
    };

    if constexpr (X_INCR) {
        if (my_total == 0u) {
            cb_reserve_back(cb_meta, 1);
            cb_push_back(cb_meta, 1);
            return;
        }
    }

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read_set_trid(5);
    noc_async_read(i_acc.get_noc_addr(0), scr, 64);
    noc_async_read(w_acc.get_noc_addr(0), scr + 64, 64);

    cb_reserve_back(cb_x, KT);
    const uint32_t lx = get_write_ptr(cb_x);
    uint32_t xb = 0, xoff = 0;

    noc_async_read_set_trid(6);
    if constexpr (X_INCR) {
        if constexpr (XROWS == 1) {
            mup::zero_bytes(z, lx, KW * mup::BF_TILE);
        }
    } else if constexpr (XROWS == 1) {
        mup::zero_bytes(z, lx, KT * mup::BF_TILE);
    } else if constexpr (XROWS == 0) {
        for (uint32_t k = 0; k < KT; ++k) {
            const uint64_t xa = mup::next_x_addr<X_MODE>(k, x_addr, xb, xoff, x_acc);
            noc_async_read(xa, lx + k * mup::BF_TILE, mup::BF_TILE);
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
    const uint32_t tbl_n = GROUP_SPLIT ? my_total : my_slots;
    for (uint32_t u = 0; u < tbl_n; ++u) {
        const uint32_t s = GROUP_SPLIT ? wi_slot(u) : (j + u * CPB);
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        if (e != 0xFFFFu) {
            noc_async_read_page(e, t_acc, rows + u * 64);
        }
    }

    cb_reserve_back(cb_meta, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta));
    for (uint32_t wi = 0; wi < my_total; ++wi) {
        const uint32_t s = wi_slot(wi);
        const uint32_t gi = wi_group(wi);
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        const uint32_t wb = static_cast<uint32_t>(wts[s]) << 16;
        uint32_t gcnt = 0u;
        if (e != 0xFFFFu) {
            const uint32_t rank = (bank + BANKS - (e % BANKS)) % BANKS;
            const uint32_t cnt = Q + (rank < R ? 1u : 0u);
            gcnt = (cnt > gi * NC) ? ((cnt - gi * NC < NC) ? (cnt - gi * NC) : NC) : 0u;
        }
        meta[wi] = wb | (gcnt & 0xFFFFu);
    }
    asm volatile("fence" ::: "memory");
    if (my_total != 0u) {
        TK_CB_STORE_DONE(meta + my_total - 1u);
    }
    cb_push_back(cb_meta, 1);

    if constexpr (!X_INCR) {
        if constexpr (XROWS != 2) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(6);
        }
        if constexpr (XROWS > 0) {
            noc_async_read_set_trid(6);
            for (uint32_t k = 0; k < KT; ++k) {
                const uint64_t xa = mup::next_x_addr<X_MODE>(k, x_addr, xb, xoff, x_acc);
                const uint32_t dst = lx + k * mup::BF_TILE;
                noc_async_read(xa, dst, 32);
                noc_async_read(xa + 512, dst + 512, 32);
            }
        }
    }

    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_barrier_with_trid(7);
    invalidate_l1_cache();
    if constexpr (!X_INCR) {
        if constexpr (XROWS > 0) {
            noc_async_read_barrier_with_trid(6);
        }
        cb_push_back(cb_x, KT);
    }

    const uint32_t w_base = get_write_ptr(cb_w);
    uint32_t ring_n = 0;
    uint32_t ring_head = 0;

    uint32_t g = 0;
    for (uint32_t wi = 0; wi < my_total; ++wi) {
        const uint32_t u = GROUP_SPLIT ? wi : (wi / G);
        const uint32_t s = wi_slot(wi);
        const uint32_t gi = wi_group(wi);
        const uint32_t e = IDS32 ? ids32[s] : ids16[s];
        uint32_t gcnt = 0u;
        uint32_t goff = 0u;
        if (e != 0xFFFFu) {
            const uint32_t off = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rows + u * 64)[bank];
            const uint32_t rank = (bank + BANKS - (e % BANKS)) % BANKS;
            const uint32_t cnt = Q + (rank < R ? 1u : 0u);
            gcnt = (cnt > gi * NC) ? ((cnt - gi * NC < NC) ? (cnt - gi * NC) : NC) : 0u;
            goff = off + gi * KT * NC * TB;
        }
        for (uint32_t c = 0; c < CHUNKS; ++c, ++g) {
            const bool writer_chunk = SPLIT && tk::split_writer<SPLIT_ARG>(g);
            if (!writer_chunk) {
                cb_reserve_back(cb_w, (ring_n + 1) * CH_TILES);
                uint32_t dst = get_write_ptr(cb_w) + ring_n * CH_BYTES;
                if (dst >= w_base + W_BYTES) {
                    dst -= W_BYTES;
                }
                const uint32_t src = up_addr + goff + c * KW * gcnt * TB;
                noc_async_read_set_trid(TID0 + ring_head);
                if (gcnt > 0u) {
                    if constexpr (CONTIG) {
                        mup::read_dram_chunked<MAX_REQ>(bank, src, dst, KW * gcnt * TB, vc);
                    } else {
                        for (uint32_t k = 0; k < KW; ++k) {
                            noc_async_read(
                                get_noc_addr_from_bank_id<true>(bank, src + k * gcnt * TB),
                                dst + k * gcnt * TB,
                                gcnt * TB,
                                noc_index,
                                vc);
                        }
                    }
                }
                ++ring_n;
                ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
            }
            if constexpr (X_INCR) {
                if (wi == 0u) {
                    const uint32_t k0 = c * KW;
                    if constexpr (XROWS > 0) {
                        if constexpr (XROWS == 1) {
                            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                            }
                            noc_async_read_barrier_with_trid(6);
                        }
                        noc_async_read_set_trid(6);
                        for (uint32_t k = 0; k < KW; ++k) {
                            const uint64_t xa = mup::next_x_addr<X_MODE>(k0 + k, x_addr, xb, xoff, x_acc);
                            const uint32_t xd = lx + (k0 + k) * mup::BF_TILE;
                            noc_async_read(xa, xd, 32);
                            noc_async_read(xa + 512, xd + 512, 32);
                        }
                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                        }
                        noc_async_read_barrier_with_trid(6);
                        cb_push_back(cb_x, KW);
                        if constexpr (XROWS == 1) {
                            if (c + 1u < CHUNKS) {
                                noc_async_read_set_trid(6);
                                mup::zero_bytes(z, lx + (k0 + KW) * mup::BF_TILE, KW * mup::BF_TILE);
                            }
                        }
                    } else {
                        noc_async_read_set_trid(6);
                        for (uint32_t k = 0; k < KW; ++k) {
                            const uint64_t xa = mup::next_x_addr<X_MODE>(k0 + k, x_addr, xb, xoff, x_acc);
                            noc_async_read(xa, lx + (k0 + k) * mup::BF_TILE, mup::BF_TILE);
                        }
                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                        }
                        noc_async_read_barrier_with_trid(6);
                        cb_push_back(cb_x, KW);
                    }
                }
            }
            if (!writer_chunk && ring_n == RING) {
                const uint32_t tail =
                    (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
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
