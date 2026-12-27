// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of mhc/mega.py: supports LIVE_FACE partial reads (256 B/tile h, 64 B/tile b),
// LOCAL_CONST local generation of c_const (zero Core-0 hotspot), COMPACT_GAMMA 256 B/tile
// backwards in-place unpack, EARLY_WUP overlapped W_up prefetch, DUAL_NOC_COMM parallel
// scatter/broadcast on NOC_1, and optional fused router W_router[sb=0] prefetch + scatter.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace mmega {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t F32_TILE = 4096;

inline uint32_t rd32(uint32_t addr) {
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

inline void wr32(uint32_t addr, uint32_t v) {
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr) = v;
}

inline uint16_t rd16(uint32_t addr) {
    return *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
}

template <uint32_t MAX_REQ>
inline void read_dram_chunked(uint32_t bank, uint32_t off, uint32_t dst, uint32_t bytes, uint32_t vc) {
    while (bytes > 0) {
        const uint32_t n = (MAX_REQ > 0 && bytes > MAX_REQ) ? MAX_REQ : bytes;
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, off), dst, n, noc_index, vc);
        off += n;
        dst += n;
        bytes -= n;
    }
}

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t nbytes) {
    uint32_t off = 0;
    while (off < nbytes) {
        const uint32_t chunk = (nbytes - off) >= MEM_ZEROS_SIZE ? MEM_ZEROS_SIZE : (nbytes - off);
        noc_async_read(z, dst + off, chunk);
        off += chunk;
    }
}

inline uint64_t mcast_rect_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(x0, y0, x1, y1, addr);
    }
    return get_noc_multicast_addr(x1, y1, x0, y0, addr);
}

}  // namespace mmega

void kernel_main() {
    constexpr uint32_t HAS_INJECT = get_compile_time_arg_val(0);
    constexpr uint32_t SBW0 = get_compile_time_arg_val(1);
    constexpr uint32_t DOWN_SLOT0 = get_compile_time_arg_val(2);
    constexpr uint32_t LR_T = get_compile_time_arg_val(3);
    constexpr uint32_t WT_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t SEM_RMS_G = get_compile_time_arg_val(6);
    constexpr uint32_t SEM_RMS_GO = get_compile_time_arg_val(7);
    constexpr uint32_t GAMMA_SHARDED = get_compile_time_arg_val(8);
    constexpr uint32_t HAS_ROUTER = get_compile_time_arg_val(9);
    constexpr uint32_t R_SBW0 = get_compile_time_arg_val(10);
    constexpr uint32_t R_SLOT0 = get_compile_time_arg_val(11);
    constexpr uint32_t UP_ASYM = get_compile_time_arg_val(12);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(13);
    constexpr uint32_t N_MRECTS_S3 = get_compile_time_arg_val(14);
    constexpr uint32_t EARLY_WUP = get_compile_time_arg_val(15);
    constexpr uint32_t R_BYTES = get_compile_time_arg_val(16);
    constexpr uint32_t DUAL_NOC_COMM = get_compile_time_arg_val(17);
    constexpr uint32_t PACK128 = get_compile_time_arg_val(18);
    constexpr uint32_t SEM_DONE = get_compile_time_arg_val(19);
    constexpr uint32_t SEM_ACT = get_compile_time_arg_val(20);
    constexpr uint32_t SEM_R_DONE = get_compile_time_arg_val(21);
    constexpr uint32_t COMPACT_GAMMA = get_compile_time_arg_val(22);
    constexpr uint32_t LIVE_FACE = get_compile_time_arg_val(23);
    constexpr uint32_t LOCAL_CONST = get_compile_time_arg_val(24);
    constexpr uint32_t INV_H_BITS = get_compile_time_arg_val(25);
    constexpr uint32_t BRANCH_RANKS = get_compile_time_arg_val(26);
    constexpr uint32_t BRANCH_PT = get_compile_time_arg_val(27);
    constexpr auto h_args = TensorAccessorArgs<28>();
    constexpr auto b_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto inj_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<inj_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    constexpr uint32_t c_h = 0, c_b = 1, c_inj_in = 2, c_g = 3, c_const = 4;
    constexpr uint32_t c_part_rms = 8, c_gather = 9, c_gt = 10, c_norm = 11;
    constexpr uint32_t c_x = 12, c_dw0 = 13, c_part_dn = 15, c_sumin = 16, c_act_out = 17;
    constexpr uint32_t c_uw0 = 20, c_act_g = 25, c_rw0 = 27, c_rpart = 29;
    constexpr uint32_t UP_JTILES = 4u * LR_T;
    constexpr uint32_t UP_JBYTES = UP_JTILES * WT_BYTES;
    constexpr uint32_t ACT_SPLIT = LR_T / 2u;
    constexpr uint32_t B_MULT = (BRANCH_RANKS >= 2u) ? BRANCH_RANKS : 1u;

    const uint32_t l_sumin = DUAL_NOC_COMM ? get_write_ptr(c_sumin) : 0u;
    const uint32_t l_act_g = DUAL_NOC_COMM ? get_write_ptr(c_act_g) : 0u;

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t b_addr = get_arg_val<uint32_t>(a++);
    const uint32_t inj_addr = get_arg_val<uint32_t>(a++);
    const uint32_t g_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wd_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t idx = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t j_glob0 = get_arg_val<uint32_t>(a++);
    const uint32_t j_loc0 = get_arg_val<uint32_t>(a++);
    const uint32_t nj = get_arg_val<uint32_t>(a++);
    const uint32_t n_r = get_arg_val<uint32_t>(a++);
    const uint32_t wd_core_off = get_arg_val<uint32_t>(a++);
    uint32_t px[G], py[G];
    for (uint32_t p = 0; p < G; ++p) {
        px[p] = get_arg_val<uint32_t>(a++);
        py[p] = get_arg_val<uint32_t>(a++);
    }
    const uint32_t rw_addr = HAS_ROUTER ? get_arg_val<uint32_t>(a++) : 0u;
    const uint32_t rw_core_off = HAS_ROUTER ? get_arg_val<uint32_t>(a++) : 0u;
    constexpr uint32_t R_ARR = (N_MRECTS_S3 > 0u) ? N_MRECTS_S3 : 1u;
    uint32_t rx0[R_ARR], ry0[R_ARR], rx1[R_ARR], ry1[R_ARR], rcnt[R_ARR];
    if constexpr (N_MRECTS_S3 > 0u) {
        for (uint32_t r = 0; r < N_MRECTS_S3; ++r) {
            rx0[r] = get_arg_val<uint32_t>(a++);
            ry0[r] = get_arg_val<uint32_t>(a++);
            rx1[r] = get_arg_val<uint32_t>(a++);
            ry1[r] = get_arg_val<uint32_t>(a++);
            rcnt[r] = get_arg_val<uint32_t>(a++);
        }
    } else {
        rx0[0] = ry0[0] = rx1[0] = ry1[0] = rcnt[0] = 0u;
    }

    const uint32_t nk = 4u * nj;
    const uint32_t sb0_bytes = (nk * SBW0) * WT_BYTES;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    const auto h_acc = TensorAccessor(h_args, h_addr, mmega::BF_TILE);
    const auto c_acc = TensorAccessor(c_args, c_addr, mmega::F32_TILE);

    // 1. Read h (and b + inj_in if HAS_INJECT) + zero/read c_const on trid=3
    cb_reserve_back(c_h, nj);
    cb_reserve_back(c_g, nj);
    cb_reserve_back(c_const, 2);
    cb_reserve_back(c_gather, 1);
    cb_reserve_back(c_gt, 1);
    const uint32_t lh = get_write_ptr(c_h);
    const uint32_t lg = get_write_ptr(c_g);
    const uint32_t lc = get_write_ptr(c_const);
    const uint32_t l_gather = get_write_ptr(c_gather);
    const uint32_t l_gt = get_write_ptr(c_gt);

    uint32_t lb = 0, linj = 0;
    if constexpr (HAS_INJECT) {
        cb_reserve_back(c_b, nj * B_MULT);
        cb_reserve_back(c_inj_in, 1);
        lb = get_write_ptr(c_b);
        linj = get_write_ptr(c_inj_in);
    }

    uint32_t run_t0[6], run_len[6];
    uint32_t n_runs = 0;
    noc_async_read_set_trid(3);
    if constexpr (LIVE_FACE != 0u) {
        for (uint32_t t = 0; t < nj; ++t) {
            const uint64_t ha = h_acc.get_noc_addr(j_glob0 + t, 0);
            noc_async_read(ha, lh + t * mmega::BF_TILE, 128u);
            noc_async_read(ha + 512u, lh + t * mmega::BF_TILE + 512u, 128u);
        }
    } else {
        for (uint32_t t = 0; t < nj; ++t) {
            noc_async_read(h_acc.get_noc_addr(j_glob0 + t, 0), lh + t * mmega::BF_TILE, mmega::BF_TILE);
        }
    }
    if constexpr (HAS_INJECT) {
        const auto inj_acc = TensorAccessor(inj_args, inj_addr, mmega::BF_TILE);
        const auto b_acc = TensorAccessor(b_args, b_addr, mmega::BF_TILE);
        if constexpr (BRANCH_RANKS == 1u || BRANCH_RANKS == 2u || BRANCH_RANKS == 4u) {
            uint32_t t = 0;
            while (t < nj) {
                const uint32_t g0 = j_glob0 + t;
                const uint32_t pt = g0 >> 5;
                const uint32_t r0 = g0 & 31u;
                const uint32_t half_end = (r0 < 16u) ? 16u : 32u;
                uint32_t run = 1u;
                while (t + run < nj) {
                    const uint32_t gn = j_glob0 + t + run;
                    if ((gn >> 5) != pt || (gn & 31u) >= half_end) {
                        break;
                    }
                    ++run;
                }
                run_t0[n_runs] = t;
                run_len[n_runs] = run;
                ++n_runs;
                const uint32_t fl = (r0 < 16u) ? 0u : 2u;
                const uint32_t fr0 = r0 & 15u;
                const uint32_t off0 = fl * 512u + fr0 * 32u;
                const uint32_t off1 = (fl + 1u) * 512u + fr0 * 32u;
                const uint32_t nbytes = run * 32u;
                for (uint32_t rk = 0u; rk < BRANCH_RANKS; ++rk) {
                    const uint32_t tb = lb + (rk * nj + t) * mmega::BF_TILE;
                    const uint64_t bar = b_acc.get_noc_addr(pt + rk * BRANCH_PT, 0);
                    if (run == 1u) {
                        noc_async_read(bar + off0, tb, 32u);
                        noc_async_read(bar + off1, tb + 512u, 32u);
                    } else {
                        noc_async_read(bar + off0, tb + 1024u, nbytes);
                        noc_async_read(bar + off1, tb + 1536u, nbytes);
                    }
                }
                t += run;
            }
        } else if constexpr (LIVE_FACE != 0u) {
            for (uint32_t t = 0; t < nj; ++t) {
                const uint64_t ba = b_acc.get_noc_addr(j_glob0 + t, 0);
                noc_async_read(ba, lb + t * mmega::BF_TILE, 32u);
                noc_async_read(ba + 512u, lb + t * mmega::BF_TILE + 512u, 32u);
            }
        } else {
            for (uint32_t t = 0; t < nj; ++t) {
                noc_async_read(b_acc.get_noc_addr(j_glob0 + t, 0), lb + t * mmega::BF_TILE, mmega::BF_TILE);
            }
        }
        noc_async_read(inj_acc.get_noc_addr(0, 0), linj, 128u);
    } else {
        (void)b_args;
        (void)inj_args;
        (void)b_addr;
        (void)inj_addr;
        (void)lb;
        (void)linj;
        (void)run_t0;
        (void)run_len;
        (void)n_runs;
    }
    if constexpr (LOCAL_CONST != 0u) {
        (void)c_acc;
        mmega::zero_bytes(z, lc, 2u * mmega::F32_TILE);
    } else {
        noc_async_read(c_acc.get_noc_addr(0, 0), lc, mmega::F32_TILE);
        noc_async_read(c_acc.get_noc_addr(1, 0), lc + mmega::F32_TILE, mmega::F32_TILE);
    }

    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_barrier_with_trid(3);
    if constexpr (HAS_INJECT) {
        invalidate_l1_cache();
    }

    // 2. Launch gamma (trid=2) + W_down[sb=0] (trid=1) before expanding inj/b
    noc_async_read_set_trid(2);
    if constexpr (GAMMA_SHARDED) {
        (void)g_args;
        if constexpr (COMPACT_GAMMA != 0u) {
            mmega::read_dram_chunked<MAX_REQ>(bank, g_addr + j_loc0 * 256u, lg, nj * 256u, vc);
        } else {
            mmega::read_dram_chunked<MAX_REQ>(bank, g_addr + j_loc0 * mmega::BF_TILE, lg, nj * mmega::BF_TILE, vc);
        }
    } else {
        const auto g_acc = TensorAccessor(g_args, g_addr, mmega::BF_TILE);
        for (uint32_t t = 0; t < nj; ++t) {
            noc_async_read(g_acc.get_noc_addr(j_glob0 + t, 0), lg + t * mmega::BF_TILE, mmega::BF_TILE);
        }
    }
    mmega::zero_bytes(z, l_gt, mmega::F32_TILE);

    cb_reserve_back(c_dw0, DOWN_SLOT0);
    const uint32_t ldw0 = get_write_ptr(c_dw0);
    noc_async_read_set_trid(1);
    mmega::read_dram_chunked<MAX_REQ>(bank, wd_addr + wd_core_off, ldw0, sb0_bytes, vc);

    if constexpr (HAS_INJECT) {
        for (uint32_t s = 0; s < 4; ++s) {
            const uint16_t iv = mmega::rd16(linj + s * 32);
            const uint32_t iv2 = static_cast<uint32_t>(iv) | (static_cast<uint32_t>(iv) << 16);
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 8; ++w) {
                mmega::wr32(linj + s * 32 + 4 * w, iv2);
                mmega::wr32(linj + 512 + s * 32 + 4 * w, iv2);
            }
        }
        if constexpr (BRANCH_RANKS == 1u || BRANCH_RANKS == 2u || BRANCH_RANKS == 4u) {
            for (uint32_t rk = 0u; rk < BRANCH_RANKS; ++rk) {
                for (uint32_t ri = 0u; ri < n_runs; ++ri) {
                    const uint32_t t0 = run_t0[ri];
                    const uint32_t run = run_len[ri];
                    const uint32_t base_tb = lb + (rk * nj + t0) * mmega::BF_TILE;
                    if (run == 1u) {
#pragma GCC unroll 8
                        for (uint32_t w = 0; w < 8; ++w) {
                            const uint32_t v0 = mmega::rd32(base_tb + 4 * w);
                            const uint32_t v1 = mmega::rd32(base_tb + 512 + 4 * w);
                            mmega::wr32(base_tb + 32 + 4 * w, v0);
                            mmega::wr32(base_tb + 64 + 4 * w, v0);
                            mmega::wr32(base_tb + 96 + 4 * w, v0);
                            mmega::wr32(base_tb + 512 + 32 + 4 * w, v1);
                            mmega::wr32(base_tb + 512 + 64 + 4 * w, v1);
                            mmega::wr32(base_tb + 512 + 96 + 4 * w, v1);
                        }
                    } else {
                        for (uint32_t k = 0u; k < run; ++k) {
                            const uint32_t dst_tb = lb + (rk * nj + t0 + k) * mmega::BF_TILE;
                            const uint32_t s0 = base_tb + 1024u + k * 32u;
                            const uint32_t s1 = base_tb + 1536u + k * 32u;
#pragma GCC unroll 8
                            for (uint32_t w = 0; w < 8; ++w) {
                                const uint32_t v0 = mmega::rd32(s0 + 4 * w);
                                const uint32_t v1 = mmega::rd32(s1 + 4 * w);
                                mmega::wr32(dst_tb + 4 * w, v0);
                                mmega::wr32(dst_tb + 32 + 4 * w, v0);
                                mmega::wr32(dst_tb + 64 + 4 * w, v0);
                                mmega::wr32(dst_tb + 96 + 4 * w, v0);
                                mmega::wr32(dst_tb + 512 + 4 * w, v1);
                                mmega::wr32(dst_tb + 512 + 32 + 4 * w, v1);
                                mmega::wr32(dst_tb + 512 + 64 + 4 * w, v1);
                                mmega::wr32(dst_tb + 512 + 96 + 4 * w, v1);
                            }
                        }
                    }
                }
            }
        } else {
            for (uint32_t t = 0; t < nj; ++t) {
                const uint32_t tb = lb + t * mmega::BF_TILE;
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8; ++w) {
                    const uint32_t v0 = mmega::rd32(tb + 4 * w);
                    const uint32_t v1 = mmega::rd32(tb + 512 + 4 * w);
                    mmega::wr32(tb + 32 + 4 * w, v0);
                    mmega::wr32(tb + 64 + 4 * w, v0);
                    mmega::wr32(tb + 96 + 4 * w, v0);
                    mmega::wr32(tb + 512 + 32 + 4 * w, v1);
                    mmega::wr32(tb + 512 + 64 + 4 * w, v1);
                    mmega::wr32(tb + 512 + 96 + 4 * w, v1);
                }
            }
        }
        asm volatile("fence" ::: "memory");
        uint32_t last_inject_word = linj + 512u + 3u * 32u + 28u;
        if constexpr (BRANCH_RANKS == 1u || BRANCH_RANKS == 2u || BRANCH_RANKS == 4u) {
            if (n_runs != 0u && run_len[n_runs - 1u] != 0u) {
                const uint32_t tile = (BRANCH_RANKS - 1u) * nj + run_t0[n_runs - 1u] + run_len[n_runs - 1u] - 1u;
                last_inject_word = lb + tile * mmega::BF_TILE + 512u + 96u + 28u;
            }
        } else if (nj != 0u) {
            last_inject_word = lb + (nj - 1u) * mmega::BF_TILE + 512u + 96u + 28u;
        }
        TK_CB_STORE_DONE(last_inject_word);
        cb_push_back(c_b, nj * B_MULT);
        cb_push_back(c_inj_in, 1);
    }
    cb_push_back(c_h, nj);

    if constexpr (LOCAL_CONST != 0u) {
        for (uint32_t r = 0; r < 16u; ++r) {
            mmega::wr32(lc + r * 64u, 0x3F800000u);
            mmega::wr32(lc + 2048u + r * 64u, 0x3F800000u);
        }
        const uint32_t lc1 = lc + mmega::F32_TILE;
        constexpr uint32_t R_TOP = (G < 16u) ? G : 16u;
        for (uint32_t r = 0; r < R_TOP; ++r) {
#pragma GCC unroll 8
            for (uint32_t c = 0; c < 16u; ++c) {
                mmega::wr32(lc1 + r * 64u + 4u * c, INV_H_BITS);
                mmega::wr32(lc1 + 1024u + r * 64u + 4u * c, INV_H_BITS);
            }
        }
        if constexpr (G > 16u) {
            constexpr uint32_t R_BOT = G - 16u;
            for (uint32_t r = 0; r < R_BOT; ++r) {
#pragma GCC unroll 8
                for (uint32_t c = 0; c < 16u; ++c) {
                    mmega::wr32(lc1 + 2048u + r * 64u + 4u * c, INV_H_BITS);
                    mmega::wr32(lc1 + 3072u + r * 64u + 4u * c, INV_H_BITS);
                }
            }
        }
        TK_CB_STORE_DONE(G == 0u ? lc + 2048u + 15u * 64u : lc1 + (G > 16u ? 3072u + (G - 17u) * 64u : 1024u + (G - 1u) * 64u) + 60u);
        asm volatile("fence" ::: "memory");
    } else {
        (void)INV_H_BITS;
    }
    cb_push_back(c_const, 2);

    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_barrier_with_trid(2);
    if constexpr (GAMMA_SHARDED && COMPACT_GAMMA != 0u) {
        invalidate_l1_cache();
        for (int32_t t = static_cast<int32_t>(nj) - 1; t >= 0; --t) {
            const uint32_t src = lg + static_cast<uint32_t>(t) * 256u;
            const uint32_t dst = lg + static_cast<uint32_t>(t) * mmega::BF_TILE;
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 32u; ++w) {
                mmega::wr32(dst + 512u + 4u * w, mmega::rd32(src + 128u + 4u * w));
            }
            if (t > 0) {
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 32u; ++w) {
                    mmega::wr32(dst + 4u * w, mmega::rd32(src + 4u * w));
                }
            }
        }
        if (nj != 0u) {
            TK_CB_STORE_DONE(lg + 636u);
        }
        asm volatile("fence" ::: "memory");
    }
    cb_push_back(c_g, nj);

    // 3. Gather 4-stream RMS partial sums from G cores -> Core 0 -> broadcast
    cb_wait_front(c_part_rms, 1);
    const uint32_t lp = get_read_ptr(c_part_rms);
    const uint32_t s0 = mmega::rd32(lp + 0);
    const uint32_t s1 = mmega::rd32(lp + 64);
    const uint32_t s2 = mmega::rd32(lp + 128);
    const uint32_t s3 = mmega::rd32(lp + 192);
    cb_pop_front(c_part_rms, 1);

    const uint32_t sem_g = get_semaphore(SEM_RMS_G);
    const uint32_t sem_go = get_semaphore(SEM_RMS_GO);
    if constexpr (N_MRECTS_S3 > 0u) {
        if (idx == 0u) {
            mmega::wr32(l_gather + 0, s0);
            mmega::wr32(l_gather + 4, s1);
            mmega::wr32(l_gather + 8, s2);
            mmega::wr32(l_gather + 12, s3);
            const uint32_t one_addr = l_gather + 512u;
            mmega::wr32(one_addr, 1u);
            asm volatile("fence" ::: "memory");
            volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_g);
            noc_semaphore_wait(sp, G - 1u);
            noc_semaphore_set(sp, 0);
            const uint32_t my_x = px[0], my_y = py[0];
            for (uint32_t r = 0; r < N_MRECTS_S3; ++r) {
                const bool in_r = (my_x >= rx0[r] && my_x <= rx1[r] && my_y >= ry0[r] && my_y <= ry1[r]);
                const uint32_t nd = rcnt[r] - (in_r ? 1u : 0u);
                if (nd == 0u) {
                    continue;
                }
                if (rcnt[r] == 1u) {
                    noc_async_write(l_gather, get_noc_addr(rx0[r], ry0[r], l_gather), G * 16u);
                    noc_async_write_barrier();
                    noc_async_write(one_addr, get_noc_addr(rx0[r], ry0[r], sem_go), 4u);
                } else {
                    noc_async_write_multicast(
                        l_gather,
                        mmega::mcast_rect_addr(rx0[r], ry0[r], rx1[r], ry1[r], l_gather),
                        G * 16u,
                        nd,
                        true);
                    noc_semaphore_set_multicast(
                        one_addr, mmega::mcast_rect_addr(rx0[r], ry0[r], rx1[r], ry1[r], sem_go), nd);
                }
            }
        } else {
            mmega::wr32(l_gather + 0, s0);
            mmega::wr32(l_gather + 4, s1);
            mmega::wr32(l_gather + 8, s2);
            mmega::wr32(l_gather + 12, s3);
            tk::store_done(l_gather + 12u);
            noc_async_write(l_gather, get_noc_addr(px[0], py[0], l_gather + idx * 16u), 16u);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(px[0], py[0], sem_g), 1);
            volatile tt_l1_ptr uint32_t* gp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go);
            noc_semaphore_wait(gp, 1);
            noc_semaphore_set(gp, 0);
        }
        constexpr uint32_t F0_LIM = (G < 16u) ? G : 16u;
        for (uint32_t j = 0; j < F0_LIM; ++j) {
            const uint32_t col_off = j * 4u;
            for (uint32_t s = 0; s < 4u; ++s) {
                mmega::wr32(l_gt + s * 64u + col_off, mmega::rd32(l_gather + j * 16u + s * 4u));
            }
        }
        if constexpr (G > 16u) {
            for (uint32_t j = 16u; j < G; ++j) {
                const uint32_t col_off = (j - 16u) * 4u;
                for (uint32_t s = 0; s < 4u; ++s) {
                    mmega::wr32(l_gt + 1024u + s * 64u + col_off, mmega::rd32(l_gather + j * 16u + s * 4u));
                }
            }
        }
        asm volatile("fence" ::: "memory");
        constexpr uint32_t last_col = G - 1u;
        constexpr uint32_t last_word = last_col < 16u ? 48u + last_col : 256u + 48u + last_col - 16u;
        TK_CB_STORE_DONE(l_gt + last_word * 4u);
    } else {
        (void)rx0;
        (void)ry0;
        (void)rx1;
        (void)ry1;
        (void)rcnt;
        if (idx == 0u) {
            mmega::wr32(l_gather + 0, s0);
            mmega::wr32(l_gather + 4, s1);
            mmega::wr32(l_gather + 8, s2);
            mmega::wr32(l_gather + 12, s3);
            asm volatile("fence" ::: "memory");
            volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_g);
            noc_semaphore_wait(sp, G - 1u);
            noc_semaphore_set(sp, 0);
            constexpr uint32_t F0_LIM = (G < 16u) ? G : 16u;
            for (uint32_t j = 0; j < F0_LIM; ++j) {
                const uint32_t col_off = j * 4u;
                for (uint32_t s = 0; s < 4u; ++s) {
                    mmega::wr32(l_gt + s * 64u + col_off, mmega::rd32(l_gather + j * 16u + s * 4u));
                }
            }
            if constexpr (G > 16u) {
                for (uint32_t j = 16u; j < G; ++j) {
                    const uint32_t col_off = (j - 16u) * 4u;
                    for (uint32_t s = 0; s < 4u; ++s) {
                        mmega::wr32(l_gt + 1024u + s * 64u + col_off, mmega::rd32(l_gather + j * 16u + s * 4u));
                    }
                }
            }
            if constexpr (G > 1u) {
                constexpr uint32_t last_col = G - 1u;
                constexpr uint32_t last_word = last_col < 16u ? 48u + last_col : 256u + 48u + last_col - 16u;
                tk::store_done(l_gt + last_word * 4u);
            } else {
                TK_CB_STORE_DONE(l_gt + 192u);
                asm volatile("fence" ::: "memory");
            }
            for (uint32_t p = 1; p < G; ++p) {
                noc_async_write(l_gt, get_noc_addr(px[p], py[p], l_gt), 256);
                if constexpr (G > 16u) {
                    noc_async_write(l_gt + 1024, get_noc_addr(px[p], py[p], l_gt + 1024), 256);
                }
            }
            noc_async_write_barrier();
            for (uint32_t p = 1; p < G; ++p) {
                noc_semaphore_inc(get_noc_addr(px[p], py[p], sem_go), 1);
            }
        } else {
            mmega::wr32(l_gather + 0, s0);
            mmega::wr32(l_gather + 4, s1);
            mmega::wr32(l_gather + 8, s2);
            mmega::wr32(l_gather + 12, s3);
            tk::store_done(l_gather + 12u);
            noc_async_write(l_gather, get_noc_addr(px[0], py[0], l_gather + idx * 16u), 16u);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(px[0], py[0], sem_g), 1);
            volatile tt_l1_ptr uint32_t* gp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_go);
            noc_semaphore_wait(gp, 1);
            noc_semaphore_set(gp, 0);
        }
    }
    cb_push_back(c_gt, 1);

    // 4. Local L1 unpack of c_norm -> c_x + W_down[sb=0] retire + W_up launch
    if constexpr (EARLY_WUP != 0u) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(1);
        cb_push_back(c_dw0, DOWN_SLOT0);

        if (n_r > 0u) {
            cb_reserve_back(c_uw0, n_r * UP_JTILES);
            const uint32_t luw0 = get_write_ptr(c_uw0);
            for (uint32_t e = 0; e < n_r; ++e) {
                const uint32_t tj = UP_ASYM ? e : (2u * e);
                noc_async_read_set_trid(4 + e);
                mmega::read_dram_chunked<MAX_REQ>(
                    bank, wu_addr + (j_loc0 + tj) * UP_JBYTES, luw0 + e * UP_JBYTES, UP_JBYTES, vc);
            }
        }
    }

    cb_wait_front(c_norm, nj);
    const uint32_t lnorm = get_read_ptr(c_norm);
    cb_reserve_back(c_x, nk);
    const uint32_t lx = get_write_ptr(c_x);
    for (uint32_t t = 0; t < nj; ++t) {
        const uint32_t src_t = lnorm + t * mmega::BF_TILE;
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t dst_t = lx + (4u * t + s) * mmega::BF_TILE;
#pragma GCC unroll 8
            for (uint32_t w = 0; w < 8; ++w) {
                mmega::wr32(dst_t + 4 * w, mmega::rd32(src_t + s * 32 + 4 * w));
                mmega::wr32(dst_t + 512 + 4 * w, mmega::rd32(src_t + 512 + s * 32 + 4 * w));
            }
        }
    }
    asm volatile("fence" ::: "memory");
    cb_pop_front(c_norm, nj);
    if (nj != 0u) {
        TK_CB_STORE_DONE(lx + (4u * nj - 1u) * mmega::BF_TILE + 540u);
    }
    cb_push_back(c_x, nk);

    if constexpr (EARLY_WUP == 0u) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(1);
        cb_push_back(c_dw0, DOWN_SLOT0);

        if (n_r > 0u) {
            cb_reserve_back(c_uw0, n_r * UP_JTILES);
            const uint32_t luw0 = get_write_ptr(c_uw0);
            for (uint32_t e = 0; e < n_r; ++e) {
                const uint32_t tj = UP_ASYM ? e : (2u * e);
                noc_async_read_set_trid(4 + e);
                mmega::read_dram_chunked<MAX_REQ>(
                    bank, wu_addr + (j_loc0 + tj) * UP_JBYTES, luw0 + e * UP_JBYTES, UP_JBYTES, vc);
            }
        }
    }
    for (uint32_t e = 0; e < n_r; ++e) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(4 + e);
        cb_push_back(c_uw0, UP_JTILES);
    }

    // 5b. DUAL_NOC_COMM: Reader scatters W_down[sb=0] and broadcasts act_lr[0..ACT_SPLIT-1]
    if constexpr (DUAL_NOC_COMM != 0u) {
        cb_wait_front(c_part_dn, SBW0);
        const uint32_t lp_dn = get_read_ptr(c_part_dn);
        const uint32_t dst_slot = l_sumin + idx * mmega::F32_TILE;
        if constexpr (PACK128 && SBW0 > 0u) {
            for (uint32_t k = 0; k < SBW0; ++k) {
                const uint32_t src = lp_dn + k * mmega::F32_TILE;
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 16u; ++w) {
                    mmega::wr32(src + 64u + 4u * w, mmega::rd32(src + 1024u + 4u * w));
                }
            }
            tk::store_done(lp_dn + (SBW0 - 1u) * mmega::F32_TILE + 124u);
        }
        for (uint32_t k = 0; k < SBW0; ++k) {
            const uint32_t src = lp_dn + k * mmega::F32_TILE;
            if constexpr (PACK128) {
                noc_async_write(src, get_noc_addr(px[k], py[k], dst_slot), 128u);
            } else {
                noc_async_write(src, get_noc_addr(px[k], py[k], dst_slot), 64u);
                noc_async_write(src + 1024u, get_noc_addr(px[k], py[k], dst_slot + 1024u), 64u);
            }
        }
        noc_async_write_barrier();
        const uint32_t sem_d = get_semaphore(SEM_DONE);
        for (uint32_t k = 0; k < SBW0; ++k) {
            noc_semaphore_inc(get_noc_addr(px[k], py[k], sem_d), 1);
        }

        if (idx < ACT_SPLIT) {
            cb_wait_front(c_act_out, 1);
            const uint32_t la = get_read_ptr(c_act_out);
            const uint32_t my_g = l_act_g + idx * 64u;
            if constexpr (PACK128) {
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 16u; ++w) {
                    mmega::wr32(my_g + 4u * w, mmega::rd32(la + 4u * w));
                }
            } else {
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 8u; ++w) {
                    mmega::wr32(my_g + 4u * w, mmega::rd32(la + 4u * w));
                    mmega::wr32(my_g + 32u + 4u * w, mmega::rd32(la + 512u + 4u * w));
                }
            }
            tk::store_done(my_g + 60u);
            for (uint32_t p = 0; p < G; ++p) {
                if (p != idx) {
                    noc_async_write(my_g, get_noc_addr(px[p], py[p], my_g), 64u);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(c_act_out, 1);
            const uint32_t sem_a = get_semaphore(SEM_ACT);
            for (uint32_t p = 0; p < G; ++p) {
                noc_semaphore_inc(get_noc_addr(px[p], py[p], sem_a), 1);
            }
        }
    } else {
        (void)c_part_dn;
        (void)c_sumin;
        (void)c_act_out;
        (void)c_act_g;
        (void)l_sumin;
        (void)l_act_g;
        (void)PACK128;
        (void)SEM_DONE;
        (void)SEM_ACT;
    }

    // 6. Optional HAS_ROUTER: prefetch W_router[sb=0] and scatter R_SBW0 when DUAL_NOC_COMM
    if constexpr (HAS_ROUTER) {
        cb_reserve_back(c_rw0, R_SLOT0);
        const uint32_t lrw0 = get_write_ptr(c_rw0);
        const uint32_t r_sb0_bytes = (nj * R_SBW0) * R_BYTES;
        noc_async_read_set_trid(1);
        mmega::read_dram_chunked<MAX_REQ>(bank, rw_addr + rw_core_off, lrw0, r_sb0_bytes, vc);
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(1);
        cb_push_back(c_rw0, R_SLOT0);

        if constexpr (DUAL_NOC_COMM != 0u) {
            cb_wait_front(c_rpart, R_SBW0);
            const uint32_t lp_r = get_read_ptr(c_rpart);
            const uint32_t r_dst_slot = l_sumin + idx * mmega::F32_TILE;
            if constexpr (PACK128 && R_SBW0 > 0u) {
                for (uint32_t k = 0; k < R_SBW0; ++k) {
                    const uint32_t src = lp_r + k * mmega::F32_TILE;
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 16u; ++w) {
                        mmega::wr32(src + 64u + 4u * w, mmega::rd32(src + 1024u + 4u * w));
                    }
                }
                tk::store_done(lp_r + (R_SBW0 - 1u) * mmega::F32_TILE + 124u);
            }
            for (uint32_t k = 0; k < R_SBW0; ++k) {
                const uint32_t src = lp_r + k * mmega::F32_TILE;
                if constexpr (PACK128) {
                    noc_async_write(src, get_noc_addr(px[k], py[k], r_dst_slot), 128u);
                } else {
                    noc_async_write(src, get_noc_addr(px[k], py[k], r_dst_slot), 64u);
                    noc_async_write(src + 1024u, get_noc_addr(px[k], py[k], r_dst_slot + 1024u), 64u);
                }
            }
            noc_async_write_barrier();
            const uint32_t sem_rd = get_semaphore(SEM_R_DONE);
            for (uint32_t k = 0; k < R_SBW0; ++k) {
                noc_semaphore_inc(get_noc_addr(px[k], py[k], sem_rd), 1);
            }
        } else {
            (void)c_rpart;
            (void)SEM_R_DONE;
        }
    } else {
        (void)c_rw0;
        (void)c_rpart;
        (void)SEM_R_DONE;
        (void)R_SBW0;
        (void)R_SLOT0;
        (void)rw_addr;
        (void)rw_core_off;
    }

    noc_async_read_set_trid(0);
    noc_async_write_barrier();
    noc_async_read_barrier();
    noc_async_atomic_barrier();
}
