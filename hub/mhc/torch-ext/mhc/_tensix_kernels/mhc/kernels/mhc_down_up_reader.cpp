// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader (NOC 1) for mhc_down_mid (MODE=0), mhc_up_combine (MODE=1), and fused mhc_down_up (MODE=2):
// - MODE 0/2: reads core's nj normed tiles once into cb_norm_scr, unpacks 4 stream rows into row 0 of cb_x (nk = 4*nj),
//   and streams even W_down subblocks (sb % 2 == 0) into cb_wd0.
// - MODE 1: reads act_lr (LR_T tiles) into cb_act_all and nj normed tiles into cb_norm_scr.
// - MODE 1/2: unpacks 0.25 * normed[s] (exact BF16 exponent decrement -2, zero on underflow, unchanged on Inf/NaN) into
//   cb_ns (4*nj tiles, overlapped behind Phase 1b in MODE 2) and streams even W_up hidden tiles (t % 2 == 0) into cb_wup0.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_x = 0, cb_wd0 = 1, cb_act_all = 7, cb_wup0 = 8, cb_ns = 10, cb_norm_scr = 17;
constexpr uint32_t TB_BF16 = 2048;

inline void zero_l1(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

inline uint16_t bf16_mul_quarter(uint16_t h) {
    const uint32_t exp = (h >> 7) & 0xFFu;
    if (exp == 0xFFu) {
        return h;
    }
    if (exp <= 2u) {
        return 0u;
    }
    return static_cast<uint16_t>(h - 0x0100u);
}

inline uint32_t bf16_mul_quarter_pair(uint32_t w) {
    const uint32_t lo = bf16_mul_quarter(static_cast<uint16_t>(w & 0xFFFFu));
    const uint32_t hi = bf16_mul_quarter(static_cast<uint16_t>(w >> 16));
    return lo | (hi << 16);
}

// Copy row s (0..3) of a BF16 tile at src into row 0 of a zeroed BF16 tile at dst (face 0 + face 1).
inline void unpack_row_to_row0(uint32_t src, uint32_t s, uint32_t dst, bool scale_quarter) {
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src) + s * 8;
    volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    if (scale_quarter) {
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) {
            dp[k] = bf16_mul_quarter_pair(sp[k]);
            dp[128 + k] = bf16_mul_quarter_pair(sp[128 + k]);
        }
    } else {
#pragma GCC unroll 8
        for (uint32_t k = 0; k < 8; ++k) {
            dp[k] = sp[k];
            dp[128 + k] = sp[128 + k];
        }
    }
}

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);  // 0: down_mid, 1: up_combine, 2: down_up
    constexpr uint32_t LR_T = get_compile_time_arg_val(1);
    constexpr uint32_t NS = get_compile_time_arg_val(2);
    constexpr uint32_t SBW = get_compile_time_arg_val(3);
    constexpr uint32_t DEPTH_WD0 = get_compile_time_arg_val(4);
    constexpr uint32_t DEPTH_WU0 = get_compile_time_arg_val(5);
    constexpr uint32_t TB_WD = get_compile_time_arg_val(6);
    constexpr uint32_t TB_WU = get_compile_time_arg_val(7);
    constexpr auto norm_args = TensorAccessorArgs<8>();
    constexpr auto act_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t norm_addr = get_arg_val<uint32_t>(a++);
    const uint32_t act_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wd_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j_start = get_arg_val<uint32_t>(a++);
    const uint32_t nj = get_arg_val<uint32_t>(a++);
    const uint32_t wd_tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t wu_tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    if (nj == 0) {
        return;
    }

    const uint32_t nk = 4 * nj;
    const auto norm_acc = TensorAccessor(norm_args, norm_addr, TB_BF16);
    cb_reserve_back(cb_norm_scr, nj);
    const uint32_t nscr = get_write_ptr(cb_norm_scr);

    if constexpr (MODE == 0 || MODE == 2) {
        const uint32_t sb_tiles = nk * SBW;
        const uint32_t sb_bytes = sb_tiles * TB_WD;
        const uint32_t n_even = (NS + 1) / 2;
        const uint32_t init_even = n_even < DEPTH_WD0 ? n_even : DEPTH_WD0;

        // Burst-issue normed, zeroing of cb_x, and initial even W_down subblocks at t = 0.
        for (uint32_t t = 0; t < nj; ++t) {
            noc_async_read_page(j_start + t, norm_acc, nscr + t * TB_BF16);
        }
        cb_reserve_back(cb_x, nk);
        const uint32_t lx = get_write_ptr(cb_x);
        zero_l1(lx, nk * TB_BF16);

        if (init_even > 0) {
            cb_reserve_back(cb_wd0, init_even * sb_tiles);
            const uint32_t wbase = get_write_ptr(cb_wd0);
            for (uint32_t e = 0; e < init_even; ++e) {
                const uint32_t sb = 2 * e;
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, wd_addr + (wd_tile0 + sb * sb_tiles) * TB_WD),
                    wbase + e * sb_bytes,
                    sb_bytes,
                    noc_index,
                    vc);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        for (uint32_t t = 0; t < nj; ++t) {
            for (uint32_t s = 0; s < 4; ++s) {
                unpack_row_to_row0(nscr + t * TB_BF16, s, lx + (t * 4 + s) * TB_BF16, false);
            }
        }
        asm volatile("fence" ::: "memory");
        if (nj != 0u) {
            TK_CB_STORE_DONE(lx + (4u * nj - 1u) * TB_BF16 + 540u);
        }
        cb_push_back(cb_x, nk);
        if (init_even > 0) {
            cb_push_back(cb_wd0, init_even * sb_tiles);
        }

        for (uint32_t e = init_even; e < n_even; ++e) {
            const uint32_t sb = 2 * e;
            cb_reserve_back(cb_wd0, sb_tiles);
            const uint32_t dst = get_write_ptr(cb_wd0);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, wd_addr + (wd_tile0 + sb * sb_tiles) * TB_WD),
                dst,
                sb_bytes,
                noc_index,
                vc);
            noc_async_read_barrier();
            cb_push_back(cb_wd0, sb_tiles);
        }
    } else {
        // MODE 1 (mhc_up_combine): load act_lr and normed.
        const auto act_acc = TensorAccessor(act_args, act_addr, TB_BF16);
        cb_reserve_back(cb_act_all, LR_T);
        const uint32_t la = get_write_ptr(cb_act_all);
        for (uint32_t k = 0; k < LR_T; ++k) {
            noc_async_read_page(k, act_acc, la + k * TB_BF16);
        }
        for (uint32_t t = 0; t < nj; ++t) {
            noc_async_read_page(j_start + t, norm_acc, nscr + t * TB_BF16);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_push_back(cb_act_all, LR_T);
    }

    if constexpr (MODE == 1 || MODE == 2) {
        // Unpack 0.25 * normed[s] into cb_ns and stream even W_up hidden tiles (t % 2 == 0).
        const uint32_t wu_tiles = 4 * LR_T;
        const uint32_t wu_bytes = wu_tiles * TB_WU;
        const uint32_t n_wu_even = (nj + 1) / 2;
        const uint32_t init_wu = n_wu_even < DEPTH_WU0 ? n_wu_even : DEPTH_WU0;

        cb_reserve_back(cb_ns, nk);
        const uint32_t lns = get_write_ptr(cb_ns);
        zero_l1(lns, nk * TB_BF16);
        if (init_wu > 0) {
            cb_reserve_back(cb_wup0, init_wu * wu_tiles);
            const uint32_t wubase = get_write_ptr(cb_wup0);
            for (uint32_t e = 0; e < init_wu; ++e) {
                const uint32_t t = 2 * e;
                noc_async_read(
                    get_noc_addr_from_bank_id<true>(bank, wu_addr + (wu_tile0 + t * wu_tiles) * TB_WU),
                    wubase + e * wu_bytes,
                    wu_bytes,
                    noc_index,
                    vc);
            }
        }
        noc_async_read_barrier();

        for (uint32_t t = 0; t < nj; ++t) {
            for (uint32_t s = 0; s < 4; ++s) {
                unpack_row_to_row0(nscr + t * TB_BF16, s, lns + (t * 4 + s) * TB_BF16, true);
            }
        }
        asm volatile("fence" ::: "memory");
        if (nj != 0u) {
            TK_CB_STORE_DONE(lns + (4u * nj - 1u) * TB_BF16 + 540u);
        }
        cb_push_back(cb_ns, nk);
        if (init_wu > 0) {
            cb_push_back(cb_wup0, init_wu * wu_tiles);
        }

        for (uint32_t e = init_wu; e < n_wu_even; ++e) {
            const uint32_t t = 2 * e;
            cb_reserve_back(cb_wup0, wu_tiles);
            const uint32_t dst = get_write_ptr(cb_wup0);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, wu_addr + (wu_tile0 + t * wu_tiles) * TB_WU),
                dst,
                wu_bytes,
                noc_index,
                vc);
            noc_async_read_barrier();
            cb_push_back(cb_wup0, wu_tiles);
        }
    }
}
