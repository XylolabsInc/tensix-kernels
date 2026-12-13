// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Writer of dense_reader/fast_linear.py: optionally preloads residual tiles into c_8, streams
// the writer's share of contiguous subblock-major weight chunks through a TRID ring into c_4,
// and drains computed output subblocks from c_16 into interleaved output tensor y (L1 or DRAM).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "split.h"

namespace flin {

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
    constexpr bool GLU = get_compile_time_arg_val(9) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(10) != 0;
    constexpr bool HAS_RES2 = get_compile_time_arg_val(11) != 0;
    constexpr auto y_args = TensorAccessorArgs<12>();
    constexpr auto res_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto res2_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t OUT_SBW = GLU ? (SBW / 2) : SBW;
    constexpr uint32_t TID0 = 8;
    static_assert(RING >= 1 && RING <= 6 && WCH >= RING + 1, "fast_linear writer: ring/WCH");

    constexpr uint32_t cb_w2 = 4, cb_res = 8, cb_res2 = 9, cb_out = 16;

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t nt_out = get_arg_val<uint32_t>(a++);
    const uint32_t out_col0 = get_arg_val<uint32_t>(a++);
    const uint32_t nv_out = get_arg_val<uint32_t>(a++);
    const uint32_t mt0 = get_arg_val<uint32_t>(a++);
    const uint32_t mt_valid = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t w_off = get_arg_val<uint32_t>(a++);
    const uint32_t n_sb = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t res_addr = get_arg_val<uint32_t>(a++);
    const uint32_t res2_addr = get_arg_val<uint32_t>(a++);

    bool res_pushed = !HAS_RES;
    if constexpr (HAS_RES) {
        const uint32_t tr = get_tile_size(cb_res);
        const auto res_acc = TensorAccessor(res_args, res_addr, tr);
        const uint32_t res_tot = n_sb * MT * SBW;
        cb_reserve_back(cb_res, res_tot);
        const uint32_t rb = get_write_ptr(cb_res);
        noc_async_read_set_trid(7);
        uint32_t rb2 = 0;
        if constexpr (HAS_RES2) {
            cb_reserve_back(cb_res2, res_tot);
            rb2 = get_write_ptr(cb_res2);
        }
        [[maybe_unused]] const auto res2_acc = TensorAccessor(res2_args, res2_addr, tr);
        for (uint32_t s = 0; s < n_sb; ++s) {
            for (uint32_t m = 0; m < mt_valid; ++m) {
                for (uint32_t j = 0; j < SBW; ++j) {
                    const uint32_t col = s * SBW + j;
                    if (col < nv_out) {
                        const uint32_t page = (mt0 + m) * nt_out + out_col0 + col;
                        const uint32_t off = ((s * MT + m) * SBW + j) * tr;
                        noc_async_read_page(page, res_acc, rb + off);
                        if constexpr (HAS_RES2) {
                            noc_async_read_page(page, res2_acc, rb2 + off);
                        }
                    }
                }
            }
        }
        if constexpr (!SPLIT) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(7);
            cb_push_back(cb_res, res_tot);
            if constexpr (HAS_RES2) {
                cb_push_back(cb_res2, res_tot);
            }
            res_pushed = true;
        }
    }

    const uint32_t ty = get_tile_size(cb_out);
    const auto y_acc = TensorAccessor(y_args, y_addr, ty);

    auto drain_subblock = [&](uint32_t sb_idx) {
        cb_wait_front(cb_out, MT * OUT_SBW);
        const uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t m = 0; m < mt_valid; ++m) {
            for (uint32_t j = 0; j < OUT_SBW; ++j) {
                const uint32_t col = sb_idx * OUT_SBW + j;
                if (col < nv_out) {
                    noc_async_write_page(
                        (mt0 + m) * nt_out + out_col0 + col, y_acc, rd + (m * OUT_SBW + j) * ty);
                }
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, MT * OUT_SBW);
    };

    uint32_t drained_sb = 0;

    if constexpr (SPLIT) {
        const uint32_t w_base = get_write_ptr(cb_w2);
        uint32_t ring_n = 0;
        uint32_t ring_head = 0;
        uint32_t slot_sb[RING];
        uint32_t completed_sb = 0;

        const uint32_t total_g = n_sb * CHUNKS;
        for (uint32_t g = 0; g < total_g; ++g) {
            if (!tk::split_writer<SPLIT_ARG>(g)) {
                continue;
            }
            cb_reserve_back(cb_w2, (ring_n + 1) * CH_TILES);
            uint32_t dst = get_write_ptr(cb_w2) + ring_n * CH_BYTES;
            if (dst >= w_base + W_BYTES) {
                dst -= W_BYTES;
            }
            noc_async_read_set_trid(TID0 + ring_head);
            flin::read_dram_chunked<MAX_REQ>(bank, w_addr + w_off + g * CH_BYTES, dst, CH_BYTES, vc);
            slot_sb[ring_head] = g / CHUNKS;
            ++ring_n;
            ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
            if constexpr (HAS_RES) {
                if (!res_pushed) {
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                    }
                    noc_async_read_barrier_with_trid(7);
                    cb_push_back(cb_res, n_sb * MT * SBW);
                    if constexpr (HAS_RES2) {
                        cb_push_back(cb_res2, n_sb * MT * SBW);
                    }
                    res_pushed = true;
                }
            }
            if (ring_n == RING) {
                const uint32_t tail = (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(TID0 + tail);
                cb_push_back(cb_w2, CH_TILES);
                const uint32_t sb_ret = slot_sb[tail];
                --ring_n;
                if (sb_ret > completed_sb) {
                    completed_sb = sb_ret;
                }
                while (drained_sb + 2u <= completed_sb) {
                    drain_subblock(drained_sb++);
                }
            }
        }
        if constexpr (HAS_RES) {
            if (!res_pushed) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(7);
                cb_push_back(cb_res, n_sb * MT * SBW);
                if constexpr (HAS_RES2) {
                    cb_push_back(cb_res2, n_sb * MT * SBW);
                }
                res_pushed = true;
            }
        }
        noc_async_read_barrier();
        while (ring_n > 0) {
            cb_push_back(cb_w2, CH_TILES);
            --ring_n;
        }
        noc_async_read_set_trid(0);
    }

    while (drained_sb < n_sb) {
        drain_subblock(drained_sb++);
    }
    noc_async_write_barrier();
}
