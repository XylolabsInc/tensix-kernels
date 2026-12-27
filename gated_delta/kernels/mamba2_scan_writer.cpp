// SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Writer for chunked Mamba-2 SSD prefill (mamba2_scan_compute.cpp): per head writes its output
// chunks to flat [B, T, HV*P] (o_flat=1) or head-major [B*HV, T, P] (o_flat=0), then writes its
// final [N, P] state (padded to [N, 32*Vt] in TILE_LAYOUT; disjoint pages per head).
//
// When HALF_TILE=1 (P % 32 == 16, e.g. P=80) and o_flat=1, consecutive even/odd head pairs
// (2k, 2k+1) share one boundary tile per row tile. Both heads run sequentially on this core:
//   - even head 2k writes full tiles 0..Vt-2 directly and saves the left half of tile Vt-1 in
//     writer-private L1 buffer cb_wbound[rt];
//   - odd head 2k+1 merges cb_wbound[rt].LEFT with its own shifted halves into cb_wout[0..Vt-1]
//     and writes tiles (Vt-1)..(2*Vt-2) of the pair's (2*Vt-1)-tile span.
// Every output tile is written once with zero cross-core races and zero DRAM read-modify-write.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_out = 24, cb_final = 25;
constexpr uint32_t cb_wbound = 26, cb_wout = 27;

// Order scalar L1 writes ahead of NoC commands via a volatile readback of the last
// written L1 word, consumed before fence.
inline void l1_write_fence(uint32_t last_word_addr) {
    const uint32_t sink = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(last_word_addr);
    asm volatile("" :: "r"(sink) : "memory");
    asm volatile("fence" ::: "memory");
}

// Copy one 16-column half (left: faces 0,2; right: faces 1,3) between 32x32 tiles in L1.
__attribute__((noinline)) void copy_half(
    uint32_t dst_tile, uint32_t dst_right, uint32_t src_tile, uint32_t src_right, uint32_t face_words) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_tile);
    const uint32_t d0 = dst_right * face_words;
    const uint32_t s0 = src_right * face_words;
    for (uint32_t k = 0; k < face_words; k++) {
        d[d0 + k] = s[s0 + k];
    }
    const uint32_t d2 = (2 + dst_right) * face_words;
    const uint32_t s2 = (2 + src_right) * face_words;
    for (uint32_t k = 0; k < face_words; k++) {
        d[d2 + k] = s[s2 + k];
    }
}

void kernel_main() {
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Vt = get_compile_time_arg_val(2);
    constexpr uint32_t HALF_TILE = get_compile_time_arg_val(3);
    constexpr auto o_a = TensorAccessorArgs<4>();
    constexpr auto s_a = TensorAccessorArgs<o_a.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t h0 = get_arg_val<uint32_t>(i++);
    const uint32_t nh = get_arg_val<uint32_t>(i++);
    const uint32_t NC = get_arg_val<uint32_t>(i++);
    const uint32_t Tt = get_arg_val<uint32_t>(i++);
    const uint32_t HV = get_arg_val<uint32_t>(i++);
    const uint32_t o_flat = get_arg_val<uint32_t>(i++);
    const uint32_t o_addr = get_arg_val<uint32_t>(i++);
    const uint32_t s_addr = get_arg_val<uint32_t>(i++);

    constexpr uint32_t cv = Ct * Vt, kv = Kt * Vt;
    constexpr uint32_t pair_tiles = 2 * Vt - 1;
    const uint32_t to = get_tile_size(cb_out);
    const uint32_t ts = get_tile_size(cb_final);
    const uint32_t fw = to / 16;
    const auto o_acc = TensorAccessor(o_a, o_addr, to);
    const auto s_acc = TensorAccessor(s_a, s_addr, ts);

    uint32_t wbound_base = 0;
    uint32_t wout_base = 0;
    if constexpr (HALF_TILE != 0) {
        if (o_flat) {
            cb_reserve_back(cb_wbound, Tt);
            cb_reserve_back(cb_wout, Vt);
            wbound_base = get_write_ptr(cb_wbound);
            wout_base = get_write_ptr(cb_wout);
        }
    }

    for (uint32_t hh = 0; hh < nh; hh++) {
        const uint32_t bh = h0 + hh;
        const uint32_t b = bh / HV;
        const uint32_t hv = bh % HV;

        if constexpr (HALF_TILE != 0) {
            if (o_flat) {
                const uint32_t o_row = (HV >> 1) * pair_tiles;
                const uint32_t pair_idx = hv >> 1;
                if ((hv & 1u) == 0) {
                    const uint32_t o_base = b * Tt * o_row + pair_idx * pair_tiles;
                    for (uint32_t c = 0; c < NC; c++) {
                        cb_wait_front(cb_out, cv);
                        invalidate_l1_cache();
                        const uint32_t rd = get_read_ptr(cb_out);
                        for (uint32_t r = 0; r < Ct; r++) {
                            const uint32_t rt = c * Ct + r;
                            if (rt < Tt) {
                                for (uint32_t t = 0; t + 1 < Vt; t++) {
                                    noc_async_write_page(o_base + rt * o_row + t, o_acc, rd + (r * Vt + t) * to);
                                }
                                // Save left half of trailing tile Vt-1 for merging with odd head 2k+1.
                                copy_half(wbound_base + rt * to, 0, rd + (r * Vt + Vt - 1) * to, 0, fw);
                            }
                        }
                        noc_async_write_barrier();
                        cb_pop_front(cb_out, cv);
                    }
                } else {
                    const uint32_t o_base = b * Tt * o_row + pair_idx * pair_tiles + (Vt - 1);
                    for (uint32_t c = 0; c < NC; c++) {
                        cb_wait_front(cb_out, cv);
                        invalidate_l1_cache();
                        const uint32_t rd = get_read_ptr(cb_out);
                        for (uint32_t r = 0; r < Ct; r++) {
                            const uint32_t rt = c * Ct + r;
                            if (rt < Tt) {
                                const uint32_t row_src = rd + r * Vt * to;
                                // Boundary tile: even head's trailing left half + odd head's leading left half.
                                copy_half(wout_base, 0, wbound_base + rt * to, 0, fw);
                                copy_half(wout_base, 1, row_src, 0, fw);
                                for (uint32_t t = 1; t < Vt; t++) {
                                    copy_half(wout_base + t * to, 0, row_src + (t - 1) * to, 1, fw);
                                    copy_half(wout_base + t * to, 1, row_src + t * to, 0, fw);
                                }
                                l1_write_fence(wout_base + Vt * to - 4);
                                for (uint32_t t = 0; t < Vt; t++) {
                                    noc_async_write_page(o_base + rt * o_row + t, o_acc, wout_base + t * to);
                                }
                                noc_async_write_barrier();
                            }
                        }
                        cb_pop_front(cb_out, cv);
                    }
                }
            } else {
                const uint32_t o_base = bh * Tt * Vt;
                for (uint32_t c = 0; c < NC; c++) {
                    cb_wait_front(cb_out, cv);
                    const uint32_t rd = get_read_ptr(cb_out);
                    for (uint32_t r = 0; r < Ct; r++) {
                        const uint32_t rt = c * Ct + r;
                        if (rt < Tt) {
                            for (uint32_t t = 0; t < Vt; t++) {
                                noc_async_write_page(o_base + rt * Vt + t, o_acc, rd + (r * Vt + t) * to);
                            }
                        }
                    }
                    noc_async_write_barrier();
                    cb_pop_front(cb_out, cv);
                }
            }
        } else {
            const uint32_t o_row = o_flat ? HV * Vt : Vt;
            const uint32_t o_base = o_flat ? (b * Tt * HV * Vt + hv * Vt) : (bh * Tt * Vt);
            for (uint32_t c = 0; c < NC; c++) {
                cb_wait_front(cb_out, cv);
                const uint32_t rd = get_read_ptr(cb_out);
                for (uint32_t r = 0; r < Ct; r++) {
                    const uint32_t rt = c * Ct + r;
                    if (rt < Tt) {
                        for (uint32_t t = 0; t < Vt; t++) {
                            noc_async_write_page(o_base + rt * o_row + t, o_acc, rd + (r * Vt + t) * to);
                        }
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, cv);
            }
        }

        // Final state [B*HV, N, P] (padded to [N, 32*Vt] in TILE_LAYOUT; disjoint pages per head).
        cb_wait_front(cb_final, kv);
        const uint32_t rd = get_read_ptr(cb_final);
        for (uint32_t t = 0; t < kv; t++) {
            noc_async_write_page(bh * kv + t, s_acc, rd + t * ts);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_final, kv);
    }
}
