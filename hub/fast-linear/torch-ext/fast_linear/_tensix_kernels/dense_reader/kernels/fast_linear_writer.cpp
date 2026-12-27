// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of dense_reader/fast_linear.py: optionally preloads residual tiles into c_8/c_9,
// streams the writer share of contiguous subblock-major weight chunks through a TRID ring
// into c_4, and drains computed output subblocks from c_16 into y (zero-division bank-stepped
// for MT == 1 interleaved tensors).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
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

template <bool IS_DRAM, uint32_t PAGE_BYTES>
FORCE_INLINE uint64_t next_page_addr(uint32_t base_addr, uint32_t& bank, uint32_t& off) {
    const uint64_t a = get_noc_addr_from_bank_id<IS_DRAM>(bank, base_addr + off);
    constexpr uint32_t NB = IS_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
    if (++bank == NB) {
        bank = 0;
        off += PAGE_BYTES;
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
    constexpr bool GLU = get_compile_time_arg_val(9) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(10) != 0;
    constexpr bool HAS_RES2 = get_compile_time_arg_val(11) != 0;
    constexpr uint32_t Y_MODE = get_compile_time_arg_val(12);
    constexpr bool RES_DRAM = get_compile_time_arg_val(13) != 0;
    constexpr bool RES2_DRAM = get_compile_time_arg_val(14) != 0;
    constexpr bool OUT_FP32 = get_compile_time_arg_val(15) != 0;
    [[maybe_unused]] constexpr auto y_args = TensorAccessorArgs<16>();
    [[maybe_unused]] constexpr auto res_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto res2_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t OUT_SBW = GLU ? (SBW / 2) : SBW;
    constexpr uint32_t Y_TILE = OUT_FP32 ? 4096 : 2048;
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

    const uint32_t page0 = mt0 * nt_out + out_col0;

    bool res_pushed = !HAS_RES;
    if constexpr (HAS_RES) {
        const uint32_t res_tot = n_sb * MT * SBW;
        cb_reserve_back(cb_res, res_tot);
        const uint32_t rb = get_write_ptr(cb_res);
        noc_async_read_set_trid(7);
        uint32_t rb2 = 0;
        if constexpr (HAS_RES2) {
            cb_reserve_back(cb_res2, res_tot);
            rb2 = get_write_ptr(cb_res2);
        }
        if constexpr (MT == 1) {
            if (mt_valid > 0) {
                constexpr uint32_t R1_NB = RES_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
                uint32_t r1b = page0 % R1_NB;
                uint32_t r1off = (page0 / R1_NB) * flin::BF_TILE;
                uint32_t r2b = 0, r2off = 0;
                if constexpr (HAS_RES2) {
                    constexpr uint32_t R2_NB = RES2_DRAM ? NUM_DRAM_BANKS : NUM_L1_BANKS;
                    r2b = page0 % R2_NB;
                    r2off = (page0 / R2_NB) * flin::BF_TILE;
                }
                for (uint32_t col = 0; col < nv_out; ++col) {
                    const uint32_t off = col * flin::BF_TILE;
                    noc_async_read(
                        flin::next_page_addr<RES_DRAM, flin::BF_TILE>(res_addr, r1b, r1off),
                        rb + off,
                        flin::BF_TILE);
                    if constexpr (HAS_RES2) {
                        noc_async_read(
                            flin::next_page_addr<RES2_DRAM, flin::BF_TILE>(res2_addr, r2b, r2off),
                            rb2 + off,
                            flin::BF_TILE);
                    }
                }
            }
        } else {
            const uint32_t tr = get_tile_size(cb_res);
            const auto res_acc = TensorAccessor(res_args, res_addr, tr);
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

    [[maybe_unused]] uint32_t yb = 0, yoff = 0;
    if constexpr (MT == 1 && (Y_MODE == 1 || Y_MODE == 2)) {
        constexpr uint32_t Y_NB = (Y_MODE == 2) ? NUM_DRAM_BANKS : NUM_L1_BANKS;
        yb = page0 % Y_NB;
        yoff = (page0 / Y_NB) * Y_TILE;
    }
    const uint32_t ty = get_tile_size(cb_out);
    [[maybe_unused]] const auto y_acc = TensorAccessor(y_args, y_addr, ty);

    auto drain_subblock = [&](uint32_t sb_idx) {
        cb_wait_front(cb_out, MT * OUT_SBW);
        const uint32_t rd = get_read_ptr(cb_out);
        if constexpr (MT == 1 && (Y_MODE == 3 || Y_MODE == 4)) {
            if (mt_valid > 0) {
                for (uint32_t j = 0; j < OUT_SBW; ++j) {
                    const uint32_t col = sb_idx * OUT_SBW + j;
                    if (col < nv_out) {
                        const uint32_t t = out_col0 + col;
                        const uint32_t pt = t >> 5;
                        const uint32_t r = t & 31u;
                        const uint32_t fl = (r < 16u) ? 0u : 2u;
                        const uint32_t fr = r & 15u;
                        const uint64_t da = get_noc_addr_from_bank_id<false>(
                            pt % NUM_L1_BANKS, y_addr + (pt / NUM_L1_BANKS) * flin::BF_TILE);
                        const uint32_t src = rd + j * flin::BF_TILE;
                        noc_async_write(src, da + fl * 512u + fr * 32u, 32u);
                        noc_async_write(src + 512u, da + (fl + 1u) * 512u + fr * 32u, 32u);
                        if constexpr (Y_MODE == 4) {
                            // The TP4 writer of the final valid row owns the unwritten rows.
                            if (t + 1u == nt_out) {
                                static_assert(MEM_ZEROS_SIZE >= 512);
                                for (uint32_t row = r + 1u; row < 32u;) {
                                    const uint32_t face_end = row < 16u ? 16u : 32u;
                                    const uint32_t off = (row / 16u) * 1024u + (row % 16u) * 32u;
                                    const uint32_t bytes = (face_end - row) * 32u;
                                    noc_async_write(MEM_ZEROS_BASE, da + off, bytes);
                                    noc_async_write(MEM_ZEROS_BASE, da + off + 512u, bytes);
                                    row = face_end;
                                }
                            }
                        }
                    }
                }
            }
        } else if constexpr (MT == 1 && (Y_MODE == 1 || Y_MODE == 2)) {
            if (mt_valid > 0) {
                for (uint32_t j = 0; j < OUT_SBW; ++j) {
                    const uint32_t col = sb_idx * OUT_SBW + j;
                    if (col < nv_out) {
                        const uint64_t dst = flin::next_page_addr<Y_MODE == 2, Y_TILE>(y_addr, yb, yoff);
                        noc_async_write(rd + j * Y_TILE, dst, Y_TILE);
                    }
                }
            }
        } else {
            for (uint32_t m = 0; m < mt_valid; ++m) {
                for (uint32_t j = 0; j < OUT_SBW; ++j) {
                    const uint32_t col = sb_idx * OUT_SBW + j;
                    if (col < nv_out) {
                        noc_async_write_page(
                            (mt0 + m) * nt_out + out_col0 + col, y_acc, rd + (m * OUT_SBW + j) * ty);
                    }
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

        uint32_t g = 0;
        uint32_t w_cur = w_addr + w_off;
        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            for (uint32_t ch = 0; ch < CHUNKS; ++ch, ++g, w_cur += CH_BYTES) {
                if (!tk::split_writer<SPLIT_ARG>(g)) {
                    continue;
                }
                cb_reserve_back(cb_w2, (ring_n + 1) * CH_TILES);
                uint32_t dst = get_write_ptr(cb_w2) + ring_n * CH_BYTES;
                if (dst >= w_base + W_BYTES) {
                    dst -= W_BYTES;
                }
                noc_async_read_set_trid(TID0 + ring_head);
                flin::read_dram_chunked<MAX_REQ>(bank, w_cur, dst, CH_BYTES, vc);
                slot_sb[ring_head] = sb;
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
                    const uint32_t tail =
                        (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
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
