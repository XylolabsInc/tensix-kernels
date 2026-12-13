// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Reader of dense_reader/fast_rmsnorm.py: single-row decode RMSNorm over [1, 1, 1, K] BF16/FP32 TILE.
// Splits KT row-0 reads across BRISC (0..KT0-1, NOC0) and NCRISC (KT0..KT-1, NOC1) with zero
// non-pow2 bank modulo divisions, packs KT0 slices into c_0 (NP0 dense tiles) and this core's
// n_own slices into c_1 (optional NOUT=1..3 gamma weights in c_2, optional residual in c_8).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace frms {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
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

}  // namespace frms

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KT0 = get_compile_time_arg_val(1);
    constexpr uint32_t NP0 = get_compile_time_arg_val(2);
    constexpr bool HAS_W = get_compile_time_arg_val(3) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(4) != 0;
    constexpr bool RES_FP32 = get_compile_time_arg_val(5) != 0;
    constexpr bool X_DRAM = get_compile_time_arg_val(6) != 0;
    constexpr bool ONE_READ = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t NOUT = get_compile_time_arg_val(8);
    constexpr bool X_FP32 = get_compile_time_arg_val(9) != 0;
    constexpr auto x_args = TensorAccessorArgs<10>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto w1_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto w2_args = TensorAccessorArgs<w1_args.next_compile_time_args_offset()>();

    constexpr uint32_t cb_pack0 = 0, cb_xown = 1, cb_w = 2, cb_scr = 3, cb_one = 4, cb_res = 8;
    constexpr uint32_t STRIDE = X_FP32 ? (ONE_READ ? 1152u : 128u) : (ONE_READ ? 576u : 128u);
    constexpr uint32_t R_OFF = X_FP32 ? (ONE_READ ? 1024u : 64u) : (ONE_READ ? 512u : 64u);
    constexpr uint32_t X_CB_TILE = X_FP32 ? frms::FP32_TILE : frms::BF_TILE;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t res_addr = get_arg_val<uint32_t>(a++);
    const uint32_t t0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_own = get_arg_val<uint32_t>(a++);
    const uint32_t w1_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w2_addr = get_arg_val<uint32_t>(a++);
    const uint32_t nd = (n_own + 31u) >> 5;

    cb_reserve_back(cb_scr, 1);
    const uint32_t lscr = get_write_ptr(cb_scr);
    const uint32_t lxown_scr = lscr + KT0 * STRIDE;
    const uint32_t extra_own = (t0 + n_own > KT0) ? n_own : 0u;
    const uint32_t lwscr = lxown_scr + extra_own * STRIDE;
    const uint32_t lrscr = lwscr + (HAS_W ? NOUT * n_own * 64u : 0u);

    uint32_t bank = 0, boff = 0;
    for (uint32_t t = 0; t < KT0; ++t) {
        const uint64_t xa = frms::next_x_addr<X_DRAM, X_FP32>(x_addr, bank, boff);
        if constexpr (X_FP32 && ONE_READ) {
            noc_async_read(xa, lscr + t * STRIDE, 1088);
        } else if constexpr (X_FP32) {
            noc_async_read(xa, lscr + t * STRIDE, 64);
            noc_async_read(xa + 1024u, lscr + t * STRIDE + 64u, 64);
        } else if constexpr (ONE_READ) {
            noc_async_read(xa, lscr + t * STRIDE, 544);
        } else {
            noc_async_read(xa, lscr + t * STRIDE, 32);
            noc_async_read(xa + 512u, lscr + t * STRIDE + 64u, 32);
        }
    }
    if (extra_own > 0) {
        const auto x_acc = TensorAccessor(x_args, x_addr, X_CB_TILE);
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint32_t t = t0 + i;
            if (t >= KT0) {
                const uint64_t xa = x_acc.get_noc_addr(t);
                if constexpr (X_FP32 && ONE_READ) {
                    noc_async_read(xa, lxown_scr + i * STRIDE, 1088);
                } else if constexpr (X_FP32) {
                    noc_async_read(xa, lxown_scr + i * STRIDE, 64);
                    noc_async_read(xa + 1024u, lxown_scr + i * STRIDE + 64u, 64);
                } else if constexpr (ONE_READ) {
                    noc_async_read(xa, lxown_scr + i * STRIDE, 544);
                } else {
                    noc_async_read(xa, lxown_scr + i * STRIDE, 32);
                    noc_async_read(xa + 512u, lxown_scr + i * STRIDE + 64u, 32);
                }
            }
        }
    }
    if constexpr (HAS_W) {
        const auto w_acc = TensorAccessor(w_args, w_addr, 64);
        for (uint32_t i = 0; i < n_own; ++i) {
            noc_async_read(w_acc.get_noc_addr(t0 + i), lwscr + i * 64u, 64);
        }
        if constexpr (NOUT >= 2) {
            const auto w1_acc = TensorAccessor(w1_args, w1_addr, 64);
            const uint32_t base1 = lwscr + n_own * 64u;
            for (uint32_t i = 0; i < n_own; ++i) {
                noc_async_read(w1_acc.get_noc_addr(t0 + i), base1 + i * 64u, 64);
            }
        }
        if constexpr (NOUT >= 3) {
            const auto w2_acc = TensorAccessor(w2_args, w2_addr, 64);
            const uint32_t base2 = lwscr + 2u * n_own * 64u;
            for (uint32_t i = 0; i < n_own; ++i) {
                noc_async_read(w2_acc.get_noc_addr(t0 + i), base2 + i * 64u, 64);
            }
        }
    }
    if constexpr (HAS_RES) {
        constexpr uint32_t rt = RES_FP32 ? frms::FP32_TILE : frms::BF_TILE;
        constexpr uint32_t rf1 = RES_FP32 ? 1024u : 512u;
        constexpr uint32_t rlen = RES_FP32 ? 64u : 32u;
        const auto res_acc = TensorAccessor(res_args, res_addr, rt);
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint64_t ra = res_acc.get_noc_addr(t0 + i);
            noc_async_read(ra, lrscr + i * 128u, rlen);
            noc_async_read(ra + rf1, lrscr + i * 128u + 64u, rlen);
        }
    }

    // Build ones tile and zero compact CBs while NOC reads are in flight.
    cb_reserve_back(cb_one, 1);
    tt_l1_ptr uint32_t* op = reinterpret_cast<tt_l1_ptr uint32_t*>(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 512; ++i) {
        op[i] = 0x3F803F80u;
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(cb_one, 1);

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    cb_reserve_back(cb_pack0, NP0);
    const uint32_t lp = get_write_ptr(cb_pack0);
    frms::zero_bytes(z, lp, NP0 * X_CB_TILE);

    cb_reserve_back(cb_xown, nd);
    const uint32_t lx = get_write_ptr(cb_xown);
    frms::zero_bytes(z, lx, nd * X_CB_TILE);

    uint32_t lw = 0;
    if constexpr (HAS_W) {
        cb_reserve_back(cb_w, NOUT * nd);
        lw = get_write_ptr(cb_w);
        frms::zero_bytes(z, lw, NOUT * nd * frms::BF_TILE);
    }

    uint32_t lres = 0;
    if constexpr (HAS_RES) {
        constexpr uint32_t rtb = RES_FP32 ? frms::FP32_TILE : frms::BF_TILE;
        cb_reserve_back(cb_res, nd);
        lres = get_write_ptr(cb_res);
        frms::zero_bytes(z, lres, nd * rtb);
    }

    noc_async_read_barrier();
    invalidate_l1_cache();

    for (uint32_t t = 0; t < KT0; ++t) {
        const uint32_t pt = t >> 5;
        const uint32_t r = t & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * STRIDE);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lscr + t * STRIDE + R_OFF);
        if constexpr (X_FP32) {
            const uint32_t off_l = pt * frms::FP32_TILE + fl * 1024u + fr * 64u;
            const uint32_t off_r = pt * frms::FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
            tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_l);
            tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_r);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 16; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        } else {
            const uint32_t off_l = pt * frms::BF_TILE + fl * 512u + fr * 32u;
            const uint32_t off_r = pt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
            tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_l);
            tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lp + off_r);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 8; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(cb_pack0, NP0);

    for (uint32_t i = 0; i < n_own; ++i) {
        const uint32_t t = t0 + i;
        const uint32_t dt = i >> 5;
        const uint32_t r = i & 31u;
        const uint32_t fl = (r < 16u) ? 0u : 2u;
        const uint32_t fr = r & 15u;
        const uint32_t src_base = (t < KT0) ? (lscr + t * STRIDE) : (lxown_scr + i * STRIDE);
        const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_base);
        const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(src_base + R_OFF);
        if constexpr (X_FP32) {
            const uint32_t off_l = dt * frms::FP32_TILE + fl * 1024u + fr * 64u;
            const uint32_t off_r = dt * frms::FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
            tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lx + off_l);
            tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lx + off_r);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 16; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        } else {
            const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
            const uint32_t off_r = dt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
            tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lx + off_l);
            tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lx + off_r);
#pragma GCC unroll 8
            for (uint32_t q = 0; q < 8; ++q) {
                dl[q] = sl[q];
                dr[q] = sr[q];
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(cb_xown, nd);

    if constexpr (HAS_W) {
        for (uint32_t o = 0; o < NOUT; ++o) {
            const uint32_t lw_o = lw + o * nd * frms::BF_TILE;
            const uint32_t lws_o = lwscr + o * n_own * 64u;
            for (uint32_t i = 0; i < n_own; ++i) {
                const uint32_t dt = i >> 5;
                const uint32_t r = i & 31u;
                const uint32_t fl = (r < 16u) ? 0u : 2u;
                const uint32_t fr = r & 15u;
                const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
                const uint32_t off_r = dt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
                const tt_l1_ptr uint32_t* sw = reinterpret_cast<const tt_l1_ptr uint32_t*>(lws_o + i * 64u);
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lw_o + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lw_o + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    dl[q] = sw[q];
                    dr[q] = sw[8 + q];
                }
            }
        }
        asm volatile("fence" ::: "memory");
        cb_push_back(cb_w, NOUT * nd);
    }

    if constexpr (HAS_RES) {
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint32_t dt = i >> 5;
            const uint32_t r = i & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            if constexpr (RES_FP32) {
                const uint32_t off_l = dt * frms::FP32_TILE + fl * 1024u + fr * 64u;
                const uint32_t off_r = dt * frms::FP32_TILE + (fl + 1u) * 1024u + fr * 64u;
                const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u);
                const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u + 64u);
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lres + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lres + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 16; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            } else {
                const uint32_t off_l = dt * frms::BF_TILE + fl * 512u + fr * 32u;
                const uint32_t off_r = dt * frms::BF_TILE + (fl + 1u) * 512u + fr * 32u;
                const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u);
                const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u + 64u);
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lres + off_l);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lres + off_r);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            }
        }
        asm volatile("fence" ::: "memory");
        cb_push_back(cb_res, nd);
    }
}
