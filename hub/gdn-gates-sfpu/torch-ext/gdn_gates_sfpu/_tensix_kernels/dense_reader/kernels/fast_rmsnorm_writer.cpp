// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of dense_reader/fast_rmsnorm.py: when KT1 > 0, assists BRISC on NOC1 by reading the
// second half of KT row-0 slices into c_9 (and optional PRE_ADD add_in into c_13) with zero
// non-pow2 bank modulo divisions; then unpacks NOUT=1..3 normalized output groups from c_16
// into full tiles (rows 1..31 zeroed) and writes pages t0..t0+n_own-1 with zero-div bank stepping.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace frms_w {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

template <uint32_t TILE_BYTES, uint32_t FACE_BYTES, uint32_t ROW_BYTES>
FORCE_INLINE void zero_tail_rows(uint64_t z, uint32_t base, uint32_t valid_rows, uint32_t n_tiles) {
    const uint32_t rem = valid_rows & 31u;
    if (rem == 0) {
        return;
    }
    const uint32_t tb = base + (n_tiles - 1u) * TILE_BYTES;
    if (rem < 16u) {
        const uint32_t top_bytes = (16u - rem) * ROW_BYTES;
        zero_bytes(z, tb + rem * ROW_BYTES, top_bytes);
        zero_bytes(z, tb + FACE_BYTES + rem * ROW_BYTES, top_bytes);
        zero_bytes(z, tb + 2u * FACE_BYTES, 2u * FACE_BYTES);
    } else {
        const uint32_t fr = rem - 16u;
        const uint32_t bot_bytes = (16u - fr) * ROW_BYTES;
        zero_bytes(z, tb + 2u * FACE_BYTES + fr * ROW_BYTES, bot_bytes);
        zero_bytes(z, tb + 3u * FACE_BYTES + fr * ROW_BYTES, bot_bytes);
    }
}

template <bool X_DRAM, bool X_FP32>
inline uint64_t next_x_addr(uint32_t x_addr, uint32_t& bank, uint32_t& boff) {
    constexpr uint32_t X_TILE = X_FP32 ? FP32_TILE : BF_TILE;
    const uint64_t a = get_noc_addr_from_bank_id<X_DRAM>(bank, x_addr + boff);
    if constexpr (X_DRAM) {
        if (++bank == NUM_DRAM_BANKS) {
            bank = 0;
            boff += X_TILE;
        }
    } else {
        if (++bank == NUM_L1_BANKS) {
            bank = 0;
            boff += X_TILE;
        }
    }
    return a;
}

template <bool OUT_FP32, bool OUT_DRAM>
inline void unpack_write_out(
    uint32_t rd_base, uint32_t lscr_base, uint32_t t0, uint32_t n_own, uint32_t y_addr
) {
    constexpr uint32_t ty = OUT_FP32 ? FP32_TILE : BF_TILE;
    uint32_t bank = OUT_DRAM ? (t0 % NUM_DRAM_BANKS) : (t0 % NUM_L1_BANKS);
    uint32_t boff = (OUT_DRAM ? (t0 / NUM_DRAM_BANKS) : (t0 / NUM_L1_BANKS)) * ty;
    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t dt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t dst = lscr_base + i * ty;
        if constexpr (OUT_FP32) {
            const uint32_t off_l = dt * FP32_TILE + fl * 1024u + fr * 64u;
            const uint32_t off_r = dt * FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd_base + off_l);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd_base + off_r);
            volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 1024u);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 16; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        } else {
            const uint32_t off_l = dt * BF_TILE + fl * 512u + fr * 32u;
            const uint32_t off_r = dt * BF_TILE + (fl + 1u) * 512u + fr * 32u;
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd_base + off_l);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(rd_base + off_r);
            volatile tt_l1_ptr uint32_t* dl = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
            volatile tt_l1_ptr uint32_t* dr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + 512u);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 8; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        }
        tk::store_done(dst + (OUT_FP32 ? 1084u : 540u));
        const uint64_t ya = next_x_addr<OUT_DRAM, OUT_FP32>(y_addr, bank, boff);
        noc_async_write(dst, ya, ty);
    }
}

}  // namespace frms_w

void kernel_main() {
    constexpr bool OUT_FP32 = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t KT0 = get_compile_time_arg_val(1);
    constexpr uint32_t KT1 = get_compile_time_arg_val(2);
    constexpr uint32_t NP1 = get_compile_time_arg_val(3);
    constexpr bool X_DRAM = get_compile_time_arg_val(4) != 0;
    constexpr bool ONE_READ = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t NOUT = get_compile_time_arg_val(6);
    constexpr bool X_FP32 = get_compile_time_arg_val(7) != 0;
    constexpr bool PRE_ADD = get_compile_time_arg_val(8) != 0;
    constexpr bool RES_DRAM = get_compile_time_arg_val(9) != 0;
    constexpr bool OUT_DRAM = get_compile_time_arg_val(10) != 0;

    constexpr uint32_t cb_pack1 = 9, cb_wscr1 = 10, cb_add1 = 13, cb_out = 16, cb_wscr = 17;
    constexpr uint32_t STRIDE = X_FP32 ? (ONE_READ ? 1152u : 128u) : (ONE_READ ? 576u : 128u);
    constexpr uint32_t R_OFF = X_FP32 ? (ONE_READ ? 1024u : 64u) : (ONE_READ ? 512u : 64u);
    constexpr uint32_t X_CB_TILE = X_FP32 ? frms_w::FP32_TILE : frms_w::BF_TILE;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t n_own = get_arg_val<uint32_t>(2);
    const uint32_t x_addr = get_arg_val<uint32_t>(3);
    const uint32_t y1_addr = get_arg_val<uint32_t>(4);
    const uint32_t y2_addr = get_arg_val<uint32_t>(5);
    const uint32_t res_addr = PRE_ADD ? get_arg_val<uint32_t>(6) : 0u;
    const uint32_t nd = (n_own + 31u) >> 5;

    constexpr uint32_t ty = OUT_FP32 ? frms_w::FP32_TILE : frms_w::BF_TILE;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    if constexpr (KT1 > 0) {
        cb_reserve_back(cb_pack1, NP1);
        const uint32_t lp1 = get_write_ptr(cb_pack1);
        uint32_t bank = X_DRAM ? (KT0 % NUM_DRAM_BANKS) : (KT0 % NUM_L1_BANKS);
        uint32_t boff = (X_DRAM ? (KT0 / NUM_DRAM_BANKS) : (KT0 / NUM_L1_BANKS)) * X_CB_TILE;
        constexpr bool X_DIRECT = (!ONE_READ) && (!X_DRAM || X_FP32);
        constexpr bool ADD_DIRECT = (!RES_DRAM);
        constexpr uint32_t X_FACE_B = X_FP32 ? 1024u : 512u;
        constexpr uint32_t X_ROW_B = X_FP32 ? 64u : 32u;

        uint32_t lscr1 = 0u;
        if constexpr (!X_DIRECT || (PRE_ADD && !ADD_DIRECT)) {
            cb_reserve_back(cb_wscr1, 1);
            lscr1 = get_write_ptr(cb_wscr1);
        }
        const uint32_t ladd_scr1 = lscr1 + (X_DIRECT ? 0u : KT1 * STRIDE);

        if constexpr (X_DIRECT) {
            for (uint32_t j = 0; j < KT1; ++j) {
                const uint64_t xa = frms_w::next_x_addr<X_DRAM, X_FP32>(x_addr, bank, boff);
                const uint32_t pt = j >> 5;
                const uint32_t r = j & 31u;
                const uint32_t fl = (r < 16u) ? 0u : 2u;
                const uint32_t fr = r & 15u;
                const uint32_t off_l = pt * X_CB_TILE + fl * X_FACE_B + fr * X_ROW_B;
                noc_async_read(xa, lp1 + off_l, X_ROW_B);
                noc_async_read(xa + X_FACE_B, lp1 + off_l + X_FACE_B, X_ROW_B);
            }
            frms_w::zero_tail_rows<X_CB_TILE, X_FACE_B, X_ROW_B>(z, lp1, KT1, NP1);
        } else {
            for (uint32_t j = 0; j < KT1; ++j) {
                const uint64_t xa = frms_w::next_x_addr<X_DRAM, X_FP32>(x_addr, bank, boff);
                if constexpr (ONE_READ) {
                    noc_async_read(xa, lscr1 + j * STRIDE, X_FP32 ? 1088u : 544u);
                } else {
                    noc_async_read(xa, lscr1 + j * STRIDE, X_ROW_B);
                    noc_async_read(xa + X_FACE_B, lscr1 + j * STRIDE + R_OFF, X_ROW_B);
                }
            }
            frms_w::zero_tail_rows<X_CB_TILE, X_FACE_B, X_ROW_B>(z, lp1, KT1, NP1);
        }

        uint32_t ladd1 = 0u;
        if constexpr (PRE_ADD) {
            cb_reserve_back(cb_add1, NP1);
            ladd1 = get_write_ptr(cb_add1);
            uint32_t rbank = RES_DRAM ? (KT0 % NUM_DRAM_BANKS) : (KT0 % NUM_L1_BANKS);
            uint32_t rboff = (RES_DRAM ? (KT0 / NUM_DRAM_BANKS) : (KT0 / NUM_L1_BANKS)) * frms_w::BF_TILE;
            if constexpr (ADD_DIRECT) {
                for (uint32_t j = 0; j < KT1; ++j) {
                    const uint64_t ra = frms_w::next_x_addr<RES_DRAM, false>(res_addr, rbank, rboff);
                    const uint32_t pt = j >> 5;
                    const uint32_t r = j & 31u;
                    const uint32_t fl = (r < 16u) ? 0u : 2u;
                    const uint32_t fr = r & 15u;
                    const uint32_t off_l = pt * frms_w::BF_TILE + fl * 512u + fr * 32u;
                    noc_async_read(ra, ladd1 + off_l, 32u);
                    noc_async_read(ra + 512u, ladd1 + off_l + 512u, 32u);
                }
                frms_w::zero_tail_rows<frms_w::BF_TILE, 512u, 32u>(z, ladd1, KT1, NP1);
            } else {
                for (uint32_t j = 0; j < KT1; ++j) {
                    const uint64_t ra = frms_w::next_x_addr<RES_DRAM, false>(res_addr, rbank, rboff);
                    noc_async_read(ra, ladd_scr1 + j * 128u, 32u);
                    noc_async_read(ra + 512u, ladd_scr1 + j * 128u + 64u, 32u);
                }
                frms_w::zero_tail_rows<frms_w::BF_TILE, 512u, 32u>(z, ladd1, KT1, NP1);
            }
        }

        noc_async_read_barrier();
        if constexpr (!X_DIRECT || (PRE_ADD && !ADD_DIRECT)) {
            invalidate_l1_cache();
        }

        if constexpr (!X_DIRECT) {
            for (uint32_t j = 0; j < KT1; ++j) {
                const uint32_t pt = j >> 5;
                const uint32_t r = j & 31u;
                const uint32_t fl = (r < 16u) ? 0u : 2u;
                const uint32_t fr = r & 15u;
                const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr1 + j * STRIDE);
                const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr1 + j * STRIDE + R_OFF);
                if constexpr (X_FP32) {
                    const uint32_t off_l = pt * frms_w::FP32_TILE + fl * 1024u + fr * 64u;
                    const uint32_t off_r = pt * frms_w::FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
                    tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lp1 + off_l);
                    tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lp1 + off_r);
#pragma GCC unroll 8
                    for (uint32_t q = 0; q < 16; ++q) {
                        dl[q] = sl[q];
                        dr[q] = sr[q];
                    }
                } else {
                    const uint32_t off_l = pt * frms_w::BF_TILE + fl * 512u + fr * 32u;
                    const uint32_t off_r = pt * frms_w::BF_TILE + (fl + 1u) * 512u + fr * 32u;
                    tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lp1 + off_l);
                    tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lp1 + off_r);
#pragma GCC unroll 8
                    for (uint32_t q = 0; q < 8; ++q) {
                        dl[q] = sl[q];
                        dr[q] = sr[q];
                    }
                }
            }
            asm volatile("fence" ::: "memory");
            if constexpr (KT1 > 0u) {
                const uint32_t last = KT1 - 1u;
                TK_CB_STORE_DONE(lp1 + (last >> 5) * (X_FP32 ? frms_w::FP32_TILE : frms_w::BF_TILE) + ((last & 16u) ? 3u : 1u) * (X_FP32 ? 1024u : 512u)
                                 + ((last & 15u) + 1u) * (X_FP32 ? 64u : 32u) - 4u);
            }
        }
        cb_push_back(cb_pack1, NP1);

        if constexpr (PRE_ADD) {
            if constexpr (!ADD_DIRECT) {
                for (uint32_t j = 0; j < KT1; ++j) {
                    const uint32_t pt = j >> 5;
                    const uint32_t r = j & 31u;
                    const uint32_t fl = (r < 16u) ? 0u : 2u;
                    const uint32_t fr = r & 15u;
                    const uint32_t off_l = pt * frms_w::BF_TILE + fl * 512u + fr * 32u;
                    const uint32_t off_r = off_l + 512u;
                    const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(ladd_scr1 + j * 128u);
                    const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(ladd_scr1 + j * 128u + 64u);
                    tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(ladd1 + off_l);
                    tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(ladd1 + off_r);
#pragma GCC unroll 8
                    for (uint32_t q = 0; q < 8; ++q) {
                        dl[q] = sl[q];
                        dr[q] = sr[q];
                    }
                }
                asm volatile("fence" ::: "memory");
                if constexpr (KT1 > 0u) {
                    const uint32_t last = KT1 - 1u;
                    TK_CB_STORE_DONE(ladd1 + (last >> 5) * 2048u + ((last & 16u) ? 3u : 1u) * 512u
                                     + ((last & 15u) + 1u) * 32u - 4u);
                }
            }
            cb_push_back(cb_add1, NP1);
        }
    }

    // Zero staging buffer while compute finishes reduction & scaling.
    cb_reserve_back(cb_wscr, NOUT * n_own);
    const uint32_t lscr = get_write_ptr(cb_wscr);
    frms_w::zero_bytes(z, lscr, NOUT * n_own * ty);
    noc_async_read_barrier();

    cb_wait_front(cb_out, NOUT * nd);
    invalidate_l1_cache();
    const uint32_t rd = get_read_ptr(cb_out);
    frms_w::unpack_write_out<OUT_FP32, OUT_DRAM>(rd, lscr, t0, n_own, y_addr);
    if constexpr (NOUT >= 2) {
        frms_w::unpack_write_out<OUT_FP32, OUT_DRAM>(rd + nd * ty, lscr + n_own * ty, t0, n_own, y1_addr);
    }
    if constexpr (NOUT >= 3) {
        frms_w::unpack_write_out<OUT_FP32, OUT_DRAM>(rd + 2u * nd * ty, lscr + 2u * n_own * ty, t0, n_own, y2_addr);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, NOUT * nd);
}
