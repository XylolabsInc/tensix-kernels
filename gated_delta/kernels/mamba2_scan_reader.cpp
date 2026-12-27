// SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Reader for chunked Mamba-2 SSD prefill: reads three triangular masks and ones
// from a [4, C, C] constants tensor, then per head reads initial fp32/bf16
// state (or zeros) and per chunk reads C [Ct, Kt], B [Ct, Kt], x [Ct, Vt], dt_raw [Ct], and
// a valid-row mask [Ct].
//
// Supports both tile-aligned head dims (P % 32 == 0, HALF_TILE=0) and half-tile head dims
// (P % 32 == 16, HALF_TILE=1). For HALF_TILE=1 in flat
// layout, heads are assigned in consecutive even/odd pairs (2k, 2k+1) per core; each head's
// Vt = (P + 31) / 32 tiles are unpacked in place in cb_x by 16-column face copies with trailing
// columns P..32*Vt-1 zeroed, avoiding weight padding and extra L1 staging buffers.
//
// Rows at or past T are zeroed in C, B, x and the valid mask. The mask
// keeps the carried SSM state unchanged after the last real row.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_C = 0, cb_B = 1, cb_x = 2, cb_dt_raw = 3, cb_valid = 4;
constexpr uint32_t cb_tril = 5, cb_ones = 6, cb_S0 = 7;
constexpr uint32_t cb_strict_lower = 22, cb_strict_upper = 23;

// Order scalar L1 writes ahead of MMIO stream writes and NoC commands
// via a volatile readback of the last written L1 word, consumed before fence.
inline void l1_write_fence(uint32_t last_word_addr) {
    const uint32_t sink = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(last_word_addr);
    asm volatile("" :: "r"(sink) : "memory");
    asm volatile("fence" ::: "memory");
}

// Element (i, j) of a 32x32 tile stored as four 16x16 faces.
inline uint32_t tidx(uint32_t i, uint32_t j) {
    return ((i >> 4) << 9) + ((i & 15) << 4) + ((j >> 4) << 8) + (j & 15);
}

// Zero rows r0..31 of the tile at addr (elem: 2 for bf16, 4 for fp32).
__attribute__((noinline)) void zero_rows(uint32_t addr, uint32_t r0, uint32_t elem) {
    if (elem == 2) {
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
        for (uint32_t i = r0; i < 32; i++) {
            for (uint32_t j = 0; j < 32; j++) {
                p[tidx(i, j)] = 0;
            }
        }
    } else {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
        for (uint32_t i = r0; i < 32; i++) {
            for (uint32_t j = 0; j < 32; j++) {
                p[tidx(i, j)] = 0;
            }
        }
    }
}

__attribute__((noinline)) void zero_bytes(uint32_t addr, uint32_t bytes) {
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
    for (uint32_t i = 0; i < bytes / 4; i++) {
        p[i] = 0;
    }
}

// Copy one 16-column half (left: faces 0,2; right: faces 1,3) between 32x32 tiles in L1.
// face_words = tile_bytes / 16 (128 uint32s for bf16, 256 uint32s for fp32).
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

// Zero one 16-column half (left: faces 0,2; right: faces 1,3) of a 32x32 tile in L1.
__attribute__((noinline)) void zero_half(uint32_t dst_tile, uint32_t dst_right, uint32_t face_words) {
    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_tile);
    const uint32_t d0 = dst_right * face_words;
    for (uint32_t k = 0; k < face_words; k++) {
        d[d0 + k] = 0;
    }
    const uint32_t d2 = (2 + dst_right) * face_words;
    for (uint32_t k = 0; k < face_words; k++) {
        d[d2 + k] = 0;
    }
}

// In-place left-shift of Vt consecutive tiles by 16 columns (odd head in HALF_TILE flat layout),
// zeroing the trailing 16 columns of tile Vt - 1.
__attribute__((noinline)) void shift_half_left(uint32_t row_base, uint32_t Vt, uint32_t tile_bytes) {
    const uint32_t fw = tile_bytes / 16;
    for (uint32_t t = 0; t + 1 < Vt; t++) {
        const uint32_t cur = row_base + t * tile_bytes;
        const uint32_t nxt = row_base + (t + 1) * tile_bytes;
        copy_half(cur, 0, cur, 1, fw);  // cur.LEFT  <- cur.RIGHT
        copy_half(cur, 1, nxt, 0, fw);  // cur.RIGHT <- nxt.LEFT
    }
    const uint32_t last = row_base + (Vt - 1) * tile_bytes;
    copy_half(last, 0, last, 1, fw);  // last.LEFT  <- last.RIGHT
    zero_half(last, 1, fw);           // last.RIGHT <- 0
}

// Column `col` of each of n dt pages -> column 0 as fp32, other elements zero, rows >= T set to
// zero. A bf16 source tile sits in the first half of the fp32 page.
__attribute__((noinline)) void settle_dt(
    uint32_t addr, uint32_t n, uint32_t col, uint32_t page_bytes, uint32_t src_bytes, uint32_t T, uint32_t tok0) {
    const bool bf16 = src_bytes < page_bytes;
    for (uint32_t r = 0; r < n; r++) {
        volatile tt_l1_ptr uint32_t* w32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + r * page_bytes);
        volatile tt_l1_ptr uint16_t* w16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr + r * page_bytes);
        uint32_t v[32];
        for (uint32_t i = 0; i < 32; i++) {
            const uint32_t tok = tok0 + r * 32 + i;
            const uint32_t idx = tidx(i, col);
            v[i] = (tok < T) ? (bf16 ? (static_cast<uint32_t>(w16[idx]) << 16) : w32[idx]) : 0;
        }
        for (uint32_t e = 0; e < 1024; e++) {
            w32[e] = 0;
        }
        for (uint32_t i = 0; i < 32; i++) {
            w32[tidx(i, 0)] = v[i];
        }
    }
}

// Fill n fp32 valid-mask pages: column 0 = 1.0f for tok < T, 0.0f otherwise.
__attribute__((noinline)) void fill_valid(uint32_t addr, uint32_t n, uint32_t page_bytes, uint32_t T, uint32_t tok0) {
    constexpr uint32_t ONE_F32 = 0x3f800000u;
    for (uint32_t r = 0; r < n; r++) {
        volatile tt_l1_ptr uint32_t* w32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr + r * page_bytes);
        for (uint32_t e = 0; e < 1024; e++) {
            w32[e] = 0;
        }
        for (uint32_t i = 0; i < 32; i++) {
            w32[tidx(i, 0)] = (tok0 + r * 32 + i < T) ? ONE_F32 : 0;
        }
    }
}

void kernel_main() {
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Vt = get_compile_time_arg_val(2);
    constexpr uint32_t HALF_TILE = get_compile_time_arg_val(3);
    constexpr auto x_a = TensorAccessorArgs<4>();
    constexpr auto b_a = TensorAccessorArgs<x_a.next_compile_time_args_offset()>();
    constexpr auto c_a = TensorAccessorArgs<b_a.next_compile_time_args_offset()>();
    constexpr auto dt_a = TensorAccessorArgs<c_a.next_compile_time_args_offset()>();
    constexpr auto const_a = TensorAccessorArgs<dt_a.next_compile_time_args_offset()>();
    constexpr auto s_a = TensorAccessorArgs<const_a.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t h0 = get_arg_val<uint32_t>(i++);
    const uint32_t nh = get_arg_val<uint32_t>(i++);
    const uint32_t NC = get_arg_val<uint32_t>(i++);
    const uint32_t T = get_arg_val<uint32_t>(i++);
    const uint32_t Tt = get_arg_val<uint32_t>(i++);
    const uint32_t H = get_arg_val<uint32_t>(i++);
    const uint32_t HV = get_arg_val<uint32_t>(i++);
    const uint32_t flat = get_arg_val<uint32_t>(i++);
    const uint32_t x_pitch = get_arg_val<uint32_t>(i++);
    const uint32_t b_pitch = get_arg_val<uint32_t>(i++);
    const uint32_t c_pitch = get_arg_val<uint32_t>(i++);
    const uint32_t x_col = get_arg_val<uint32_t>(i++);
    const uint32_t b_col = get_arg_val<uint32_t>(i++);
    const uint32_t c_col = get_arg_val<uint32_t>(i++);
    const uint32_t dt_pitch = get_arg_val<uint32_t>(i++);
    const uint32_t dt_col = get_arg_val<uint32_t>(i++);
    const uint32_t dt_bytes = get_arg_val<uint32_t>(i++);
    const uint32_t x_addr = get_arg_val<uint32_t>(i++);
    const uint32_t b_addr = get_arg_val<uint32_t>(i++);
    const uint32_t c_addr = get_arg_val<uint32_t>(i++);
    const uint32_t dt_addr = get_arg_val<uint32_t>(i++);
    const uint32_t const_addr = get_arg_val<uint32_t>(i++);
    const uint32_t s_addr = get_arg_val<uint32_t>(i++);
    const uint32_t has_state = get_arg_val<uint32_t>(i++);

    constexpr uint32_t cc = Ct * Ct, ck = Ct * Kt, cv = Ct * Vt, kv = Kt * Vt;
    constexpr uint32_t pair_tiles = 2 * Vt - 1;
    const uint32_t G = HV / H;

    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t tb = get_tile_size(cb_B);
    const uint32_t tc = get_tile_size(cb_C);
    const uint32_t tf = get_tile_size(cb_tril);  // fp32 (4096 B)
    const uint32_t ts = get_tile_size(cb_S0);
    const uint32_t tdt = get_tile_size(cb_dt_raw);  // fp32 page; source may be bf16

    const auto x_acc = TensorAccessor(x_a, x_addr, tx);
    const auto b_acc = TensorAccessor(b_a, b_addr, tb);
    const auto c_acc = TensorAccessor(c_a, c_addr, tc);
    const auto dt_acc = TensorAccessor(dt_a, dt_addr, dt_bytes);
    const auto const_acc = TensorAccessor(const_a, const_addr, tf);
    const auto s_acc = TensorAccessor(s_a, s_addr, ts);

    // Constant tile blocks remain in their respective CBs for all assigned heads.
    {
        constexpr uint32_t constant_cbs[] = {cb_tril, cb_ones, cb_strict_lower, cb_strict_upper};
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t cb = constant_cbs[k];
            cb_reserve_back(cb, cc);
            const uint32_t w = get_write_ptr(cb);
            for (uint32_t t = 0; t < cc; t++) {
                noc_async_read_page(k * cc + t, const_acc, w + t * tf);
            }
        }
        noc_async_read_barrier();
        for (uint32_t cb : constant_cbs) {
            cb_push_back(cb, cc);
        }
    }

    const uint32_t tail = T % 32;  // valid rows of the last tile row (0: all 32)
    const uint32_t fw_x = tx / 16;

    for (uint32_t hh = 0; hh < nh; hh++) {
        const uint32_t bh = h0 + hh;
        const uint32_t b = bh / HV;
        const uint32_t hv = bh % HV;
        const uint32_t hk = hv / G;

        const uint32_t c_row = flat ? c_pitch : Kt;
        const uint32_t c_base = flat ? (b * Tt * c_pitch + c_col + hk * Kt) : ((b * H + hk) * Tt * Kt);
        const uint32_t b_row = flat ? b_pitch : Kt;
        const uint32_t b_base = flat ? (b * Tt * b_pitch + b_col + hk * Kt) : ((b * H + hk) * Tt * Kt);
        const uint32_t x_row = flat ? x_pitch : Vt;
        uint32_t x_base = 0;
        if (flat) {
            if constexpr (HALF_TILE != 0) {
                const uint32_t x_head_t0 = (hv >> 1) * pair_tiles + (hv & 1u) * (Vt - 1);
                x_base = b * Tt * x_pitch + x_col + x_head_t0;
            } else {
                x_base = b * Tt * x_pitch + x_col + hv * Vt;
            }
        } else {
            x_base = bh * Tt * Vt;
        }

        // Initial state for head bh.
        cb_reserve_back(cb_S0, kv);
        {
            const uint32_t w = get_write_ptr(cb_S0);
            if (has_state) {
                for (uint32_t t = 0; t < kv; t++) {
                    noc_async_read_page(bh * kv + t, s_acc, w + t * ts);
                }
                noc_async_read_barrier();
            } else {
                zero_bytes(w, kv * ts);
                l1_write_fence(w + kv * ts - 4);
            }
        }
        cb_push_back(cb_S0, kv);

        for (uint32_t c = 0; c < NC; c++) {
            cb_reserve_back(cb_C, ck);
            cb_reserve_back(cb_B, ck);
            cb_reserve_back(cb_x, cv);
            cb_reserve_back(cb_dt_raw, Ct);
            cb_reserve_back(cb_valid, Ct);
            const uint32_t wc = get_write_ptr(cb_C);
            const uint32_t wb = get_write_ptr(cb_B);
            const uint32_t wx = get_write_ptr(cb_x);
            const uint32_t wdt = get_write_ptr(cb_dt_raw);
            const uint32_t wval = get_write_ptr(cb_valid);

            for (uint32_t r = 0; r < Ct; r++) {
                const uint32_t rt = c * Ct + r;
                if (rt < Tt) {
                    for (uint32_t t = 0; t < Kt; t++) {
                        noc_async_read_page(c_base + rt * c_row + t, c_acc, wc + (r * Kt + t) * tc);
                        noc_async_read_page(b_base + rt * b_row + t, b_acc, wb + (r * Kt + t) * tb);
                    }
                    for (uint32_t t = 0; t < Vt; t++) {
                        noc_async_read_page(x_base + rt * x_row + t, x_acc, wx + (r * Vt + t) * tx);
                    }
                    noc_async_read_page((b * Tt + rt) * dt_pitch + (dt_col + hv) / 32, dt_acc, wdt + r * tdt);
                }
            }
            noc_async_read_barrier();
            invalidate_l1_cache();

            for (uint32_t r = 0; r < Ct; r++) {
                const uint32_t rt = c * Ct + r;
                if (rt >= Tt) {
                    zero_bytes(wc + r * Kt * tc, Kt * tc);
                    zero_bytes(wb + r * Kt * tb, Kt * tb);
                    zero_bytes(wx + r * Vt * tx, Vt * tx);
                } else {
                    if constexpr (HALF_TILE != 0) {
                        const uint32_t row_x = wx + r * Vt * tx;
                        if (flat && (hv & 1u)) {
                            shift_half_left(row_x, Vt, tx);
                        } else {
                            zero_half(row_x + (Vt - 1) * tx, 1, fw_x);
                        }
                    }
                    if (rt == Tt - 1 && tail != 0) {
                        for (uint32_t t = 0; t < Kt; t++) {
                            zero_rows(wc + (r * Kt + t) * tc, tail, tc / 1024);
                            zero_rows(wb + (r * Kt + t) * tb, tail, tb / 1024);
                        }
                        for (uint32_t t = 0; t < Vt; t++) {
                            zero_rows(wx + (r * Vt + t) * tx, tail, tx / 1024);
                        }
                    }
                }
            }

            settle_dt(wdt, Ct, (dt_col + hv) % 32, tdt, dt_bytes, T, c * Ct * 32);
            fill_valid(wval, Ct, tf, T, c * Ct * 32);
            l1_write_fence(wval + (Ct - 1) * tf + tidx(31, 0) * 4);

            cb_push_back(cb_C, ck);
            cb_push_back(cb_B, ck);
            cb_push_back(cb_x, cv);
            cb_push_back(cb_dt_raw, Ct);
            cb_push_back(cb_valid, Ct);
        }
    }
}
