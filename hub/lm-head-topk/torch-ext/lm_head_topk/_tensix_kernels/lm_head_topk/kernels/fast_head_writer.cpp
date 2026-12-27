// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of lm_head_topk's single-dispatch fast decode head (fast_head.py): streams the
// writer's share of BFP4_b weight chunks through a TRID ring into c_4, overlaps a NaN-safe
// branchless SWAR top-k scan over ROWS (1..32) rows of c_16 at a 2-subblock lag, and writes
// one top-k candidate record per core in dense_reader's topk_result layout for head_pick.pick.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace fhead {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t BFP4_TILE = 576;

template <uint32_t ARG>
constexpr uint32_t split_period() {
    return ARG == 1 ? 2u : (ARG >> 24) & 0x3Fu;
}

template <uint32_t ARG>
constexpr uint32_t split_mask() {
    return ARG == 1 ? 2u : ARG & 0xFFFFFFu;
}

template <uint32_t ARG>
inline uint32_t split_writer(uint32_t g) {
    if constexpr (ARG == 0) {
        return 0u;
    } else if constexpr (ARG == 1) {
        return g & 1u;
    } else {
        return (split_mask<ARG>() >> (g % split_period<ARG>())) & 1u;
    }
}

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

// Monotonic BF16 order key: -0.0 maps to +0.0, +/-NaN maps to 0xFFFF (highest), matching
// dense_reader/linear.py and head_pick.py.
inline uint32_t bf16_key(uint32_t b) {
    if (b == 0x8000u) {
        b = 0u;
    } else if ((b & 0x7F80u) == 0x7F80u && (b & 0x007Fu) != 0u) {
        b = 0x7FFFu;
    }
    return b ^ (0x8000u | (0x7FFFu & (0u - (b >> 15))));
}

// NaN-safe 2-lane SWAR row pre-filter over one row of a 32x32 BF16 tile.
// Tile face layout (16x16 faces, 512 B = 128 uint32 words per face):
//   row r in 0..31 -> left face (cols 0..15) starts at row_w0 = ((r >> 4) * 256u) + ((r & 15u) * 8u),
//                     right face (cols 16..31) starts at row_w0 + 128u.
// Returns true if any BF16 lane in the row can map to an order key > floor or is NaN.
inline bool swar_row_may_exceed(volatile tt_l1_ptr uint32_t* e, uint32_t row_w0, uint32_t floor) {
    uint32_t acc = 0;
    if (floor >= 0x8000u) {
        const uint32_t c2 = (0x7FFFu - (floor - 0x8000u)) * 0x00010001u;
#pragma GCC unroll 8
        for (uint32_t q2 = 0; q2 < 8; ++q2) {
            const uint32_t a0 = e[row_w0 + q2];
            const uint32_t a1 = e[row_w0 + 128u + q2];
            const uint32_t m0 = a0 & 0x7FFF7FFFu;
            const uint32_t m1 = a1 & 0x7FFF7FFFu;
            acc |= (((m0 + c2) & ~a0) | (m0 + 0x007F007Fu)) | (((m1 + c2) & ~a1) | (m1 + 0x007F007Fu));
        }
    } else {
        // No bf16 maps to key 0x7FFF (-0.0 maps to 0x8000, -min_subnormal to 0x7FFE),
        // so clamping floor at 0x7FFE avoids 0 + 0x8000 falsely rejecting -0.0 when
        // floor == 0x7FFF while keeping zero cross-lane carry (max sum 0xFFFE).
        const uint32_t f3 = (floor < 0x7FFFu) ? floor : 0x7FFEu;
        const uint32_t c3 = (f3 + 1u) * 0x00010001u;
#pragma GCC unroll 8
        for (uint32_t q2 = 0; q2 < 8; ++q2) {
            const uint32_t a0 = e[row_w0 + q2];
            const uint32_t a1 = e[row_w0 + 128u + q2];
            const uint32_t m0 = a0 & 0x7FFF7FFFu;
            const uint32_t m1 = a1 & 0x7FFF7FFFu;
            acc |= (~(a0 & (m0 + c3)) | (m0 + 0x007F007Fu)) | (~(a1 & (m1 + c3)) | (m1 + 0x007F007Fu));
        }
    }
    return (acc & 0x80008000u) != 0u;
}

}  // namespace fhead

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(3);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t RING = get_compile_time_arg_val(4);
    constexpr uint32_t WCH = get_compile_time_arg_val(5);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(6);
    constexpr uint32_t TOPK = get_compile_time_arg_val(7);
    constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(8);
    constexpr uint32_t ROWS = get_compile_time_arg_val(9);
    constexpr auto r_args = TensorAccessorArgs<10>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    constexpr uint32_t CH_BYTES = CH_TILES * TILE_BYTES;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t TID0 = 8;
    constexpr uint32_t RBYTES = 2 * ROWS * TOPK * 4;
    static_assert(RING >= 1 && RING <= 6 && WCH >= RING + 1, "fast_head writer: ring/WCH");
    static_assert(TOPK >= 1 && TOPK <= 16, "fast_head writer: TOPK");
    static_assert(ROWS >= 1 && ROWS <= 32, "fast_head writer: ROWS");
    static_assert(ROWS == 1 || (RBYTES & 31u) == 0u, "fast_head writer: 32-byte aligned batched RBYTES");

    constexpr uint32_t cb_w2 = 4, cb_rec = 7, cb_out = 16;

    uint32_t a = 0;
    const uint32_t r_addr = get_arg_val<uint32_t>(a++);
    const uint32_t slot = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t w_off = get_arg_val<uint32_t>(a++);
    const uint32_t n_sb = get_arg_val<uint32_t>(a++);
    const uint32_t col_tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t nvalid_tiles = get_arg_val<uint32_t>(a++);
    const uint32_t vocab_elems = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    // Single-row fast path keeps key/idx in RISC-V local RAM (identical to the ROWS == 1 kernel).
    // Multi-row path stores keys/ids directly in cb_rec (L1) in head_pick_reader's exact record
    // layout (keys[r * TOPK + q], ids[ROWS * TOPK + r * TOPK + q]) so RV32 stack stays <= 96 B.
    [[maybe_unused]] uint32_t key[TOPK], idx[TOPK];
    [[maybe_unused]] uint32_t low = 0;
    [[maybe_unused]] uint8_t low_r[ROWS];
    [[maybe_unused]] uint16_t floor_r[ROWS];
    [[maybe_unused]] uint32_t rec_ptr = 0;
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* rec_buf = nullptr;
    [[maybe_unused]] uint32_t last_record_word = 2u * ROWS * TOPK - 1u;

    if constexpr (ROWS == 1) {
        for (uint32_t q = 0; q < TOPK; ++q) {
            key[q] = 0u;
            idx[q] = 0xFFFFFFFFu;
        }
    } else {
        cb_reserve_back(cb_rec, 1);
        rec_ptr = get_write_ptr(cb_rec);
        rec_buf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rec_ptr);
        for (uint32_t i = 0; i < ROWS * TOPK; ++i) {
            rec_buf[i] = 0u;
            rec_buf[ROWS * TOPK + i] = 0xFFFFFFFFu;
        }
        for (uint32_t r = 0; r < ROWS; ++r) {
            low_r[r] = 0u;
            floor_r[r] = 0u;
        }
    }

    auto scan_subblock = [&](uint32_t sb_idx) {
        cb_wait_front(cb_out, SBW);
        invalidate_l1_cache();
        const uint32_t rd = get_read_ptr(cb_out);
        for (uint32_t j = 0; j < SBW; ++j) {
            const uint32_t col = sb_idx * SBW + j;
            if (col >= nvalid_tiles) {
                continue;
            }
            const uint32_t g0 = (col_tile0 + col) * 32u;
            const uint32_t cn = (g0 >= vocab_elems) ? 0u : ((vocab_elems - g0 < 32u) ? (vocab_elems - g0) : 32u);
            if (cn == 0u) {
                continue;
            }
            volatile tt_l1_ptr uint32_t* e = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rd + j * fhead::BF_TILE);
            if constexpr (ROWS == 1) {
                uint32_t floor = key[low];
                if (!fhead::swar_row_may_exceed(e, 0u, floor)) {
                    continue;
                }
                for (uint32_t h = 0; h < 2; ++h) {
                    const uint32_t w0 = h * 128u;
                    for (uint32_t q2 = 0; q2 < 8; ++q2) {
                        const uint32_t word = e[w0 + q2];
                        for (uint32_t half = 0; half < 2; ++half) {
                            const uint32_t c = h * 16u + q2 * 2u + half;
                            const uint32_t b = half ? (word >> 16) : (word & 0xFFFFu);
                            const uint32_t k = fhead::bf16_key(b);
                            if (k > floor && c < cn) {
                                key[low] = k;
                                idx[low] = g0 + c;
                                uint32_t lo = 0;
                                for (uint32_t q = 1; q < TOPK; ++q) {
                                    if (key[q] < key[lo]) {
                                        lo = q;
                                    }
                                }
                                low = lo;
                                floor = key[lo];
                            }
                        }
                    }
                }
            } else {
                for (uint32_t r = 0; r < ROWS; ++r) {
                    const uint32_t row_w0 = ((r >> 4) * 256u) + ((r & 15u) * 8u);
                    uint32_t floor = static_cast<uint32_t>(floor_r[r]);
                    if (!fhead::swar_row_may_exceed(e, row_w0, floor)) {
                        continue;
                    }
                    const uint32_t base = r * TOPK;
                    uint32_t low_idx = static_cast<uint32_t>(low_r[r]);
                    for (uint32_t h = 0; h < 2; ++h) {
                        const uint32_t w0 = row_w0 + h * 128u;
                        for (uint32_t q2 = 0; q2 < 8; ++q2) {
                            const uint32_t word = e[w0 + q2];
                            for (uint32_t half = 0; half < 2; ++half) {
                                const uint32_t c = h * 16u + q2 * 2u + half;
                                const uint32_t b = half ? (word >> 16) : (word & 0xFFFFu);
                                const uint32_t k = fhead::bf16_key(b);
                                if (k > floor && c < cn) {
                                    rec_buf[base + low_idx] = k;
                                    last_record_word = ROWS * TOPK + base + low_idx;
                                    rec_buf[last_record_word] = g0 + c;
                                    uint32_t lo = 0;
                                    uint32_t lo_k = rec_buf[base];
                                    for (uint32_t q = 1; q < TOPK; ++q) {
                                        const uint32_t qk = rec_buf[base + q];
                                        if (qk < lo_k) {
                                            lo = q;
                                            lo_k = qk;
                                        }
                                    }
                                    low_idx = lo;
                                    floor = lo_k;
                                }
                            }
                        }
                    }
                    low_r[r] = static_cast<uint8_t>(low_idx);
                    floor_r[r] = static_cast<uint16_t>(floor);
                }
            }
        }
        cb_pop_front(cb_out, SBW);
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
            if (!fhead::split_writer<SPLIT_ARG>(g)) {
                continue;
            }
            cb_reserve_back(cb_w2, (ring_n + 1) * CH_TILES);
            uint32_t dst = get_write_ptr(cb_w2) + ring_n * CH_BYTES;
            if (dst >= w_base + W_BYTES) {
                dst -= W_BYTES;
            }
            noc_async_read_set_trid(TID0 + ring_head);
            fhead::read_dram_chunked<MAX_REQ>(bank, w_addr + w_off + g * CH_BYTES, dst, CH_BYTES, vc);
            slot_sb[ring_head] = g / CHUNKS;
            ++ring_n;
            ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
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
                    scan_subblock(drained_sb++);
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

    while (drained_sb < n_sb) {
        scan_subblock(drained_sb++);
    }

    const auto r_acc = TensorAccessor(r_args, r_addr, RBYTES);
    if constexpr (ROWS == 1) {
        cb_reserve_back(cb_rec, 1);
        const uint32_t out_ptr = get_write_ptr(cb_rec);
        volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_ptr);
        for (uint32_t q = 0; q < TOPK; ++q) {
            rec[q] = key[q];
            rec[TOPK + q] = idx[q];
        }
        uint32_t sink = rec[2 * TOPK - 1];
        asm volatile("" : "+r"(sink));
        asm volatile("fence" ::: "memory");
        noc_async_write_page(slot, r_acc, out_ptr);
    } else {
        tk::store_done(rec_buf + last_record_word);
        noc_async_write_page(slot, r_acc, rec_ptr);
    }
    noc_async_write_barrier();
}
