// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of dense_reader/fast_linear.py: streams contiguous subblock-major weight chunks
// [n_sb, KT, SBW] (bfloat4_b, bfloat8_b, or bfloat16) from a core assigned DRAM bank through
// a TRID ring into c_1, overlapped with zero-division bank-stepped activation x reads into c_0.
// Issues DRAM weight prefetches ahead of activation reads so DRAM latency overlaps L1 x reads.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"
#include "split.h"

namespace flin {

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

template <bool X_DRAM>
FORCE_INLINE uint64_t next_x_addr(uint32_t x_addr, uint32_t& xb, uint32_t& xoff) {
    const uint64_t a = get_noc_addr_from_bank_id<X_DRAM>(xb, x_addr + xoff);
    if constexpr (X_DRAM) {
        if (++xb == NUM_DRAM_BANKS) {
            xb = 0;
            xoff += BF_TILE;
        }
    } else {
        if (++xb == NUM_L1_BANKS) {
            xb = 0;
            xoff += BF_TILE;
        }
    }
    return a;
}

}  // namespace flin

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t MT = get_compile_time_arg_val(3);
    constexpr uint32_t TB = get_compile_time_arg_val(4);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(5);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t RING = get_compile_time_arg_val(6);
    constexpr uint32_t WCH = get_compile_time_arg_val(7);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(8);
    constexpr bool X_STREAM = get_compile_time_arg_val(9) != 0;
    constexpr uint32_t XROWS = get_compile_time_arg_val(10);
    constexpr uint32_t XCH = get_compile_time_arg_val(11);
    constexpr bool HAS_SCALE = get_compile_time_arg_val(12) != 0;
    constexpr bool X_DRAM = get_compile_time_arg_val(13) != 0;
    constexpr auto x_args = TensorAccessorArgs<14>();
    constexpr auto sc_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t TID0 = 1;
    static_assert(KT % KW == 0, "fast_linear reader: KT % KW == 0");
    static_assert(RING >= 1 && RING <= 6 && WCH >= RING + 1, "fast_linear reader: ring/WCH");
    static_assert(XROWS == 0 || MT == 1, "fast_linear reader: XROWS requires MT == 1");

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_sc = 5;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t w_off = get_arg_val<uint32_t>(a++);
    const uint32_t n_sb = get_arg_val<uint32_t>(a++);
    const uint32_t mt0 = get_arg_val<uint32_t>(a++);
    const uint32_t mt_valid = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t sc_addr = HAS_SCALE ? get_arg_val<uint32_t>(a++) : 0;
    const uint32_t sc_col = HAS_SCALE ? get_arg_val<uint32_t>(a++) : 0;

    if constexpr (HAS_SCALE) {
        const auto sc_acc = TensorAccessor(sc_args, sc_addr, flin::BF_TILE);
        cb_reserve_back(cb_sc, 1);
        const uint32_t lsc = get_write_ptr(cb_sc);
        const uint32_t sc_tile = sc_col >> 5;
        const uint32_t sc_in = sc_col & 31u;
        const uint32_t byte_off = ((sc_in >= 16u) ? 512u : 0u) + (sc_in & 15u) * 2u;
        noc_async_read_page(sc_tile, sc_acc, lsc);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint16_t v = *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(lsc + byte_off);
        const uint32_t vv = static_cast<uint32_t>(v) | (static_cast<uint32_t>(v) << 16);
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lsc);
        if constexpr (XROWS > 0) {
            for (uint32_t i = 0; i < 8; ++i) {
                dst[i] = vv;
                dst[128 + i] = vv;
            }
        } else {
            for (uint32_t i = 0; i < 512; ++i) {
                dst[i] = vv;
            }
        }
        asm volatile("fence" ::: "memory");
        TK_CB_STORE_DONE(dst + (XROWS > 0 ? 135u : 511u));
        cb_push_back(cb_sc, 1);
    }

    const uint32_t w_base = get_write_ptr(cb_w);
    uint32_t ring_n = 0;
    uint32_t ring_head = 0;
    const uint32_t total_g = n_sb * CHUNKS;

    if constexpr (!X_STREAM) {
        // Issue first reader DRAM weight prefetch at t=0 so DRAM latency overlaps activation reads!
        uint32_t g_start = 0;
        while (g_start < total_g && SPLIT && tk::split_writer<SPLIT_ARG>(g_start)) {
            ++g_start;
        }
        if (g_start < total_g) {
            cb_reserve_back(cb_w, CH_TILES);
            const uint32_t dst0 = get_write_ptr(cb_w);
            noc_async_read_set_trid(TID0);
            flin::read_dram_chunked<MAX_REQ>(bank, w_addr + w_off + g_start * CH_BYTES, dst0, CH_BYTES, vc);
            ring_n = 1;
            ring_head = (RING == 1) ? 0 : 1;
            ++g_start;
        }

        cb_reserve_back(cb_x, KT);
        const uint32_t lx = get_write_ptr(cb_x);
        noc_async_read_set_trid(7);
        const uint32_t p0 = mt0 * KT;
        uint32_t xb = X_DRAM ? (p0 % NUM_DRAM_BANKS) : (p0 % NUM_L1_BANKS);
        uint32_t xoff = (X_DRAM ? (p0 / NUM_DRAM_BANKS) : (p0 / NUM_L1_BANKS)) * flin::BF_TILE;
        if constexpr (XROWS > 0) {
            if constexpr (XROWS == 1) {
                flin::zero_bytes(get_noc_addr(MEM_ZEROS_BASE), lx, KT * flin::BF_TILE);
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(7);
            }
            for (uint32_t k = 0; k < KT; ++k) {
                const uint64_t xa = flin::next_x_addr<X_DRAM>(x_addr, xb, xoff);
                noc_async_read(xa, lx + k * flin::BF_TILE, 32);
                noc_async_read(xa + 512, lx + k * flin::BF_TILE + 512, 32);
            }
        } else {
            for (uint32_t k = 0; k < KT; ++k) {
                const uint64_t xa = flin::next_x_addr<X_DRAM>(x_addr, xb, xoff);
                noc_async_read(xa, lx + k * flin::BF_TILE, flin::BF_TILE);
            }
        }

        // Wait for x and push immediately so compute starts as soon as g0 lands!
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(7);
        cb_push_back(cb_x, KT);

        if constexpr (RING == 1) {
            if (ring_n == 1) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(TID0);
                cb_push_back(cb_w, CH_TILES);
                ring_n = 0;
            }
        }

        for (uint32_t g = g_start; g < total_g; ++g) {
            if (SPLIT && tk::split_writer<SPLIT_ARG>(g)) {
                continue;
            }
            cb_reserve_back(cb_w, (ring_n + 1) * CH_TILES);
            uint32_t dst = get_write_ptr(cb_w) + ring_n * CH_BYTES;
            if (dst >= w_base + W_BYTES) {
                dst -= W_BYTES;
            }
            noc_async_read_set_trid(TID0 + ring_head);
            flin::read_dram_chunked<MAX_REQ>(bank, w_addr + w_off + g * CH_BYTES, dst, CH_BYTES, vc);
            ++ring_n;
            ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
            if (ring_n == RING) {
                const uint32_t tail = (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(TID0 + tail);
                cb_push_back(cb_w, CH_TILES);
                --ring_n;
            }
        }
    } else {
        // X_STREAM == 1: issue DRAM weight prefetch FIRST per chunk so DRAM overlaps L1 x reads!
        if constexpr (XROWS == 1) {
            noc_async_read_set_trid(7);
            flin::zero_bytes(get_noc_addr(MEM_ZEROS_BASE), get_write_ptr(cb_x), XCH * KW * flin::BF_TILE);
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(7);
        }
        [[maybe_unused]] const auto x_acc = TensorAccessor(x_args, x_addr, flin::BF_TILE);
        const uint32_t p0_base = mt0 * KT;
        const uint32_t xb0 = X_DRAM ? (p0_base % NUM_DRAM_BANKS) : (p0_base % NUM_L1_BANKS);
        const uint32_t xoff0 = (X_DRAM ? (p0_base / NUM_DRAM_BANKS) : (p0_base / NUM_L1_BANKS)) * flin::BF_TILE;

        uint32_t g = 0;
        for (uint32_t s = 0; s < n_sb; ++s) {
            uint32_t xb = xb0;
            uint32_t xoff = xoff0;
            for (uint32_t c = 0; c < CHUNKS; ++c, ++g) {
                const bool do_w = !SPLIT || !tk::split_writer<SPLIT_ARG>(g);
                if (do_w) {
                    cb_reserve_back(cb_w, (ring_n + 1) * CH_TILES);
                    uint32_t dst = get_write_ptr(cb_w) + ring_n * CH_BYTES;
                    if (dst >= w_base + W_BYTES) {
                        dst -= W_BYTES;
                    }
                    noc_async_read_set_trid(TID0 + ring_head);
                    flin::read_dram_chunked<MAX_REQ>(bank, w_addr + w_off + g * CH_BYTES, dst, CH_BYTES, vc);
                    ++ring_n;
                    ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
                }

                cb_reserve_back(cb_x, MT * KW);
                const uint32_t lx = get_write_ptr(cb_x);
                noc_async_read_set_trid(7);
                if constexpr (XROWS > 0) {
                    for (uint32_t k = 0; k < KW; ++k) {
                        const uint64_t xa = flin::next_x_addr<X_DRAM>(x_addr, xb, xoff);
                        noc_async_read(xa, lx + k * flin::BF_TILE, 32);
                        noc_async_read(xa + 512, lx + k * flin::BF_TILE + 512, 32);
                    }
                } else if constexpr (MT == 1) {
                    for (uint32_t k = 0; k < KW; ++k) {
                        const uint64_t xa = flin::next_x_addr<X_DRAM>(x_addr, xb, xoff);
                        noc_async_read(xa, lx + k * flin::BF_TILE, flin::BF_TILE);
                    }
                } else {
                    for (uint32_t m = 0; m < MT; ++m) {
                        const uint32_t rm = (m < mt_valid) ? (mt0 + m) : mt0;
                        for (uint32_t k = 0; k < KW; ++k) {
                            noc_async_read_page(rm * KT + c * KW + k, x_acc, lx + (m * KW + k) * flin::BF_TILE);
                        }
                    }
                }
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(7);
                cb_push_back(cb_x, MT * KW);

                if (do_w && ring_n == RING) {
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
    }

    noc_async_read_barrier();
    while (ring_n > 0) {
        cb_push_back(cb_w, CH_TILES);
        --ring_n;
    }
    noc_async_read_set_trid(0);
}
