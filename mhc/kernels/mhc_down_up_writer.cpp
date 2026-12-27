// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer (NOC 0) for mhc_down_mid (MODE=0), mhc_up_combine (MODE=1), and fused mhc_down_up (MODE=2):
// - MODE 0/2 Phase 1a: burst-loads odd W_down subblocks (sb % 2 == 1) into cb_wd1 and scatters FP32 row-0 128 B
//   partials from cb_part to reduction cores 0..NT-1 into cb_recv[cid].
// - MODE 0/2 Phase 1b (cores 0..NT-1): waits for all G partials, pushes cb_recv to compute; cores 0..LR_T-1 either
//   write act_lr (MODE 0) or broadcast 64 B row-0 BF16 packets to all G cores' cb_act_all (MODE 2); core LR_T (if
//   USE_COMBINE) transposes row-0 cols 0..3 into col-0 rows 0..3 and writes inject_col.
// - MODE 1/2 Phase 2: streams odd W_up hidden tiles (t % 2 == 1) into cb_wup1 interleaved with writing mixed tiles
//   from cb_out.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

constexpr uint32_t cb_wd1 = 2, cb_part = 3, cb_recv = 4, cb_act_local = 5, cb_inj_local = 6;
constexpr uint32_t cb_act_all = 7, cb_wup1 = 9, cb_out = 16, cb_wr_scr = 18;
constexpr uint32_t TB_BF16 = 2048;
constexpr uint32_t FB = 4096;

inline void zero_l1(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = bytes - off < MEM_ZEROS_SIZE ? bytes - off : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

// Copy row 0 (32 B face 0 + 32 B face 1) from src tile into a zeroed dst tile so rows 1..31 are exact +0.
inline void clean_row0_tile(uint32_t src, uint32_t dst) {
    volatile tt_l1_ptr uint32_t* sp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
    volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 8
    for (uint32_t k = 0; k < 8; ++k) {
        dp[k] = sp[k];
        dp[128 + k] = sp[128 + k];
    }
}

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);  // 0: down_mid, 1: up_combine, 2: down_up
    constexpr uint32_t LR_T = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t NS = get_compile_time_arg_val(3);
    constexpr uint32_t SBW = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr bool USE_COMBINE = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t DEPTH_WD1 = get_compile_time_arg_val(7);
    constexpr uint32_t DEPTH_WU1 = get_compile_time_arg_val(8);
    constexpr uint32_t TB_WD = get_compile_time_arg_val(9);
    constexpr uint32_t TB_WU = get_compile_time_arg_val(10);
    constexpr auto out_args = TensorAccessorArgs<11>();
    constexpr auto inj_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t cid = get_arg_val<uint32_t>(a++);
    const uint32_t wd_addr = get_arg_val<uint32_t>(a++);
    const uint32_t wu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t j_start = get_arg_val<uint32_t>(a++);
    const uint32_t nj = get_arg_val<uint32_t>(a++);
    const uint32_t wd_tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t wu_tile0 = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t inj_addr = get_arg_val<uint32_t>(a++);
    uint32_t all_x[G], all_y[G];
    for (uint32_t c = 0; c < G; ++c) {
        all_x[c] = get_arg_val<uint32_t>(a++);
        all_y[c] = get_arg_val<uint32_t>(a++);
    }

    const uint32_t sem_part_addr = get_semaphore(0);
    const uint32_t sem_act_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_part = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_part_addr);
    volatile tt_l1_ptr uint32_t* sem_act = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_act_addr);

    if constexpr (MODE == 0 || MODE == 2) {
        cb_reserve_back(cb_recv, G);
        const uint32_t recv_base = get_write_ptr(cb_recv);

        uint32_t act_base = 0;
        if constexpr (MODE == 2) {
            // Zero cb_act_all before any Phase 1a semaphore signal so reduction cores can write row 0 directly.
            cb_reserve_back(cb_act_all, LR_T);
            act_base = get_write_ptr(cb_act_all);
            zero_l1(act_base, LR_T * TB_BF16);
        }

        if (nj == 0) {
            if constexpr (MODE == 2) {
                noc_async_read_barrier();
            }
            const uint32_t zsrc = MEM_ZEROS_BASE;
            for (uint32_t n = 0; n < NT; ++n) {
                noc_async_write(zsrc, get_noc_addr(all_x[n], all_y[n], recv_base + cid * FB), 64);
                noc_async_write(zsrc, get_noc_addr(all_x[n], all_y[n], recv_base + cid * FB + 1024), 64);
            }
            noc_async_write_barrier();
            for (uint32_t n = 0; n < NT; ++n) {
                noc_semaphore_inc(get_noc_addr(all_x[n], all_y[n], sem_part_addr), 1);
            }
        } else {
            const uint32_t nk = 4 * nj;
            const uint32_t sb_tiles = nk * SBW;
            const uint32_t sb_bytes = sb_tiles * TB_WD;
            const uint32_t n_odd = NS / 2;
            const uint32_t init_odd = n_odd < DEPTH_WD1 ? n_odd : DEPTH_WD1;

            if (init_odd > 0) {
                cb_reserve_back(cb_wd1, init_odd * sb_tiles);
                const uint32_t wbase = get_write_ptr(cb_wd1);
                for (uint32_t o = 0; o < init_odd; ++o) {
                    const uint32_t sb = 2 * o + 1;
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank, wd_addr + (wd_tile0 + sb * sb_tiles) * TB_WD),
                        wbase + o * sb_bytes,
                        sb_bytes,
                        noc_index,
                        vc);
                }
            }
            // Wait for BOTH cb_act_all zeroing (MODE 2) and initial odd W_down reads before pushing / scattering.
            noc_async_read_barrier();
            if (init_odd > 0) {
                cb_push_back(cb_wd1, init_odd * sb_tiles);
            }

            uint32_t next_odd = init_odd;
            for (uint32_t sb = 0; sb < NS; ++sb) {
                cb_wait_front(cb_part, SBW);
                const uint32_t rd = get_read_ptr(cb_part);
                for (uint32_t j = 0; j < SBW; ++j) {
                    const uint32_t n = sb * SBW + j;
                    const uint32_t tile_l1 = rd + j * FB;
                    noc_async_write(tile_l1, get_noc_addr(all_x[n], all_y[n], recv_base + cid * FB), 64);
                    noc_async_write(
                        tile_l1 + 1024, get_noc_addr(all_x[n], all_y[n], recv_base + cid * FB + 1024), 64);
                }
                noc_async_write_barrier();
                for (uint32_t j = 0; j < SBW; ++j) {
                    const uint32_t n = sb * SBW + j;
                    noc_semaphore_inc(get_noc_addr(all_x[n], all_y[n], sem_part_addr), 1);
                }
                cb_pop_front(cb_part, SBW);

                if ((sb & 1u) != 0u && next_odd < n_odd) {
                    const uint32_t nsb = 2 * next_odd + 1;
                    cb_reserve_back(cb_wd1, sb_tiles);
                    const uint32_t dst = get_write_ptr(cb_wd1);
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank, wd_addr + (wd_tile0 + nsb * sb_tiles) * TB_WD),
                        dst,
                        sb_bytes,
                        noc_index,
                        vc);
                    noc_async_read_barrier();
                    cb_push_back(cb_wd1, sb_tiles);
                    ++next_odd;
                }
            }
        }

        // Phase 1b: reduction cores 0..NT-1
        if (cid < NT) {
            noc_semaphore_wait(sem_part, G);
            noc_semaphore_set(sem_part, 0);
            cb_push_back(cb_recv, G);

            if (cid < LR_T) {
                cb_wait_front(cb_act_local, 1);
                const uint32_t lsrc = get_read_ptr(cb_act_local);
                if constexpr (MODE == 0) {
                    // mhc_down_mid: write cleaned row-0 tile to act_lr page cid.
                    cb_reserve_back(cb_wr_scr, 1);
                    const uint32_t scr = get_write_ptr(cb_wr_scr);
                    zero_l1(scr, TB_BF16);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    clean_row0_tile(lsrc, scr);
                    tk::store_done(scr + 512u + 28u);
                    const auto act_out_acc = TensorAccessor(out_args, out_addr, TB_BF16);
                    noc_async_write_page(cid, act_out_acc, scr);
                    noc_async_write_barrier();
                } else {
                    // MODE 2 (mhc_down_up): broadcast 64 B row 0 (32 B face 0 + 32 B face 1) to all G cores.
                    for (uint32_t d = 0; d < G; ++d) {
                        const uint32_t dst_tile = act_base + cid * TB_BF16;
                        noc_async_write(lsrc, get_noc_addr(all_x[d], all_y[d], dst_tile), 32);
                        noc_async_write(lsrc + 512, get_noc_addr(all_x[d], all_y[d], dst_tile + 512), 32);
                    }
                    noc_async_write_barrier();
                    for (uint32_t d = 0; d < G; ++d) {
                        noc_semaphore_inc(get_noc_addr(all_x[d], all_y[d], sem_act_addr), 1);
                    }
                }
                cb_pop_front(cb_act_local, 1);
            } else if constexpr (USE_COMBINE) {
                if (cid == LR_T) {
                    cb_wait_front(cb_inj_local, 1);
                    cb_reserve_back(cb_wr_scr, 1);
                    const uint32_t scr = get_write_ptr(cb_wr_scr);
                    zero_l1(scr, TB_BF16);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    // Transpose 4 stream values from row 0 cols 0..3 -> col 0 rows 0..3 (face 0 strides of 16 bf16).
                    volatile tt_l1_ptr uint16_t* sp =
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_read_ptr(cb_inj_local));
                    volatile tt_l1_ptr uint16_t* dp = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr);
                    for (uint32_t s = 0; s < 4; ++s) {
                        dp[s * 16] = sp[s];
                    }
                    tk::store_done(dp + 48u);
                    const auto inj_acc = TensorAccessor(inj_args, inj_addr, TB_BF16);
                    noc_async_write_page(0, inj_acc, scr);
                    noc_async_write_barrier();
                    cb_pop_front(cb_inj_local, 1);
                }
            }
        }

        if constexpr (MODE == 2) {
            noc_semaphore_wait(sem_act, LR_T);
            noc_semaphore_set(sem_act, 0);
            if (nj > 0) {
                cb_push_back(cb_act_all, LR_T);
            }
        }
    }

    // Phase 2: odd W_up loading + writing mixed output tiles (MODE 1 and MODE 2).
    if constexpr (MODE == 1 || MODE == 2) {
        if (nj > 0) {
            const uint32_t wu_tiles = 4 * LR_T;
            const uint32_t wu_bytes = wu_tiles * TB_WU;
            const uint32_t n_wu_odd = nj / 2;
            const uint32_t init_wu = n_wu_odd < DEPTH_WU1 ? n_wu_odd : DEPTH_WU1;

            if (init_wu > 0) {
                cb_reserve_back(cb_wup1, init_wu * wu_tiles);
                const uint32_t wubase = get_write_ptr(cb_wup1);
                for (uint32_t o = 0; o < init_wu; ++o) {
                    const uint32_t t = 2 * o + 1;
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank, wu_addr + (wu_tile0 + t * wu_tiles) * TB_WU),
                        wubase + o * wu_bytes,
                        wu_bytes,
                        noc_index,
                        vc);
                }
                noc_async_read_barrier();
                cb_push_back(cb_wup1, init_wu * wu_tiles);
            }

            const auto out_acc = TensorAccessor(out_args, out_addr, TB_BF16);
            uint32_t next_odd = init_wu;
            for (uint32_t t = 0; t < nj; ++t) {
                cb_wait_front(cb_out, 1);
                noc_async_write_page(j_start + t, out_acc, get_read_ptr(cb_out));
                noc_async_write_barrier();
                cb_pop_front(cb_out, 1);

                if ((t & 1u) != 0u && next_odd < n_wu_odd) {
                    const uint32_t nt_idx = 2 * next_odd + 1;
                    cb_reserve_back(cb_wup1, wu_tiles);
                    const uint32_t dst = get_write_ptr(cb_wup1);
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank, wu_addr + (wu_tile0 + nt_idx * wu_tiles) * TB_WU),
                        dst,
                        wu_bytes,
                        noc_index,
                        vc);
                    noc_async_read_barrier();
                    cb_push_back(cb_wup1, wu_tiles);
                    ++next_odd;
                }
            }
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
