// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of mhc/mega.py: prefetches W_down[sb=1], W_up writer tiles, and optional W_router[sb=1],
// streams h_out and mixed (with optional LIVE_OUT partial writes), participates in PACK128 /
// DUAL_NOC_COMM all-reduce, executes parallel local Top-K + Core-0 merge and fixed-point softmax
// (FAST_TOPK=0/1/2), and writes deferred Core-1 inject_col.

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

inline void wr16(uint32_t addr, uint16_t v) {
    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr) = v;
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

inline uint32_t order_key_bl(uint32_t b) {
    return b ^ (static_cast<uint32_t>(static_cast<int32_t>(b) >> 31) | 0x80000000u);
}

template <uint32_t K>
inline void pick_insert(uint32_t kk, uint32_t e, uint32_t* ti, uint32_t* tk, uint32_t& thr) {
    if (kk <= thr) {
        return;
    }
    uint32_t j = K - 1;
    while (j > 0 && kk > tk[j - 1]) {
        tk[j] = tk[j - 1];
        ti[j] = ti[j - 1];
        --j;
    }
    tk[j] = kk;
    ti[j] = e;
    thr = tk[K - 1];
}

inline int64_t to_q32(uint32_t b) {
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xFF);
    if (e == 0) {
        return 0;
    }
    const int64_t m = static_cast<int64_t>((b & 0x7FFFFFu) | 0x800000u);
    const int32_t sh = e - 118;
    int64_t v;
    if (sh >= 39) {
        v = INT64_MAX;
    } else if (sh >= 0) {
        v = m << sh;
    } else if (sh > -64) {
        v = m >> (-sh);
    } else {
        v = 0;
    }
    return (b & 0x80000000u) ? -v : v;
}

inline uint64_t exp_q30(int64_t d) {
    if (d < -(static_cast<int64_t>(64) << 32)) {
        return 0;
    }
    const int32_t d24 = static_cast<int32_t>(d >> 8);
    constexpr int32_t LOG2E = 1549082005;
    const int32_t t = static_cast<int32_t>((static_cast<int64_t>(d24) * LOG2E) >> 30);
    const int32_t n = t >> 24;
    const uint32_t f = static_cast<uint32_t>(t - (n << 24)) << 6;
    constexpr uint32_t C[10] = {1073741824, 744261118, 257941248, 59597083, 10327387,
                                1431680,    165394,    16377,     1419,     109};
    uint32_t p = C[9];
    for (int j = 8; j >= 0; --j) {
        p = C[j] + static_cast<uint32_t>((static_cast<uint64_t>(p) * f) >> 30);
    }
    const int32_t sh = -n;
    return sh >= 32 ? 0 : static_cast<uint64_t>(p) >> sh;
}

inline uint64_t udiv64(uint64_t n, uint64_t d) {
    if (n == 0) {
        return 0;
    }
    uint64_t q = 0, r = 0;
    for (int b = 63 - __builtin_clzll(n); b >= 0; --b) {
        r = (r << 1) | ((n >> b) & 1);
        if (r >= d) {
            r -= d;
            q |= static_cast<uint64_t>(1) << b;
        }
    }
    return q;
}

inline uint64_t recip_q30(uint64_t y) {
    constexpr uint32_t A = 1515870810;
    constexpr uint32_t B = 505290270;
    const uint32_t y32 = static_cast<uint32_t>(y);
    uint32_t r = A - static_cast<uint32_t>((static_cast<uint64_t>(B) * y32) >> 30);
    for (int i = 0; i < 3; ++i) {
        const uint32_t e = (1u << 31) - static_cast<uint32_t>((static_cast<uint64_t>(y32) * r) >> 30);
        r = static_cast<uint32_t>((static_cast<uint64_t>(r) * e) >> 30);
    }
    return r;
}

inline uint64_t sigmoid_q30(int64_t x) {
    const uint64_t u = exp_q30(x >= 0 ? -x : x);
    const uint64_t r = recip_q30((static_cast<uint64_t>(1) << 30) + u);
    return x >= 0 ? r : (u * r) >> 30;
}

inline uint16_t q30_to_bf16(uint64_t w) {
    if (w == 0) {
        return 0;
    }
    const int32_t p = 63 - __builtin_clzll(w);
    uint32_t ex = static_cast<uint32_t>(p + 97);
    uint32_t mant;
    if (p >= 7) {
        const int32_t s = p - 7;
        mant = static_cast<uint32_t>(w >> s) & 0x7F;
        const uint64_t rem = w & ((static_cast<uint64_t>(1) << s) - 1);
        const uint64_t half = s > 0 ? static_cast<uint64_t>(1) << (s - 1) : 0;
        if (s > 0 && (rem > half || (rem == half && (mant & 1)))) {
            if (++mant == 0x80) {
                mant = 0;
                ++ex;
            }
        }
    } else {
        mant = static_cast<uint32_t>(w << (7 - p)) & 0x7F;
    }
    return static_cast<uint16_t>((ex << 7) | mant);
}

}  // namespace mmega

void kernel_main() {
    constexpr uint32_t HAS_INJECT = get_compile_time_arg_val(0);
    constexpr uint32_t USE_COMBINE = get_compile_time_arg_val(1);
    constexpr uint32_t NT = get_compile_time_arg_val(2);
    constexpr uint32_t SBW0 = get_compile_time_arg_val(3);
    constexpr uint32_t SBW1 = get_compile_time_arg_val(4);
    constexpr uint32_t DOWN_SLOT1 = get_compile_time_arg_val(5);
    constexpr uint32_t LR_T = get_compile_time_arg_val(6);
    constexpr uint32_t WT_BYTES = get_compile_time_arg_val(7);
    constexpr uint32_t G = get_compile_time_arg_val(8);
    constexpr uint32_t SEM_DONE = get_compile_time_arg_val(9);
    constexpr uint32_t SEM_ACT = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_INJ = get_compile_time_arg_val(11);
    constexpr uint32_t HAS_ROUTER = get_compile_time_arg_val(12);
    constexpr uint32_t R_NT = get_compile_time_arg_val(13);
    constexpr uint32_t R_SBW0 = get_compile_time_arg_val(14);
    constexpr uint32_t R_SBW1 = get_compile_time_arg_val(15);
    constexpr uint32_t R_SLOT1 = get_compile_time_arg_val(16);
    constexpr uint32_t R_EXPERTS = get_compile_time_arg_val(17);
    constexpr uint32_t R_K = get_compile_time_arg_val(18);
    constexpr uint32_t R_SLOT_ID = get_compile_time_arg_val(19);
    constexpr uint32_t SEM_R_DONE = get_compile_time_arg_val(20);
    constexpr uint32_t SEM_R_FIN = get_compile_time_arg_val(21);
    constexpr uint32_t UP_ASYM = get_compile_time_arg_val(22);
    constexpr uint32_t PACK128 = get_compile_time_arg_val(23);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(24);
    constexpr uint32_t R_BYTES = get_compile_time_arg_val(25);
    constexpr uint32_t EARLY_WUP = get_compile_time_arg_val(26);
    constexpr uint32_t EARLY_ROUTER = get_compile_time_arg_val(27);
    constexpr uint32_t DUAL_NOC_COMM = get_compile_time_arg_val(28);
    constexpr uint32_t FAST_TOPK = get_compile_time_arg_val(29);
    constexpr uint32_t LIVE_OUT = get_compile_time_arg_val(30);
    constexpr auto ho_args = TensorAccessorArgs<31>();
    constexpr auto inj_args = TensorAccessorArgs<ho_args.next_compile_time_args_offset()>();
    constexpr auto o_args = TensorAccessorArgs<inj_args.next_compile_time_args_offset()>();
    constexpr auto ri_args = TensorAccessorArgs<o_args.next_compile_time_args_offset()>();
    constexpr auto rw_args = TensorAccessorArgs<ri_args.next_compile_time_args_offset()>();

    constexpr uint32_t c_hdram = 6, c_dw1 = 14, c_part_dn = 15, c_sumin = 16;
    constexpr uint32_t c_act_out = 17, c_inj_out = 18, c_act_all = 19, c_uw1 = 21;
    constexpr uint32_t c_sumin_inj = 22, c_out = 23, c_wscr = 24, c_act_g = 25;
    constexpr uint32_t c_rw1 = 28, c_rpart = 29, c_rred = 30, c_rscr = 31;
    constexpr uint32_t UP_JTILES = 4u * LR_T;
    constexpr uint32_t UP_JBYTES = UP_JTILES * WT_BYTES;
    constexpr uint32_t ACT_SPLIT = LR_T / 2u;
    constexpr uint32_t R_E_TILES = R_EXPERTS / 32u;
    constexpr uint32_t CAND_BYTES = 8u * R_K;
    constexpr uint32_t SG_OFF = R_E_TILES * CAND_BYTES;

    uint32_t a = 0;
    const uint32_t ho_addr = get_arg_val<uint32_t>(a++);
    const uint32_t inj_out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t o_addr = get_arg_val<uint32_t>(a++);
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
    const uint32_t ri_addr = HAS_ROUTER ? get_arg_val<uint32_t>(a++) : 0u;
    const uint32_t rwout_addr = HAS_ROUTER ? get_arg_val<uint32_t>(a++) : 0u;

    const uint32_t nk = 4u * nj;
    const uint32_t sb0_bytes = (nk * SBW0) * WT_BYTES;
    const uint32_t sb1_bytes = (nk * SBW1) * WT_BYTES;
    const uint32_t n_w = nj - n_r;
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    const uint32_t sem_d = get_semaphore(SEM_DONE);
    const uint32_t sem_a = get_semaphore(SEM_ACT);
    const uint32_t sem_inj = get_semaphore(SEM_INJ);

    // 1. Reserve uniform L1 peer CBs up front so addresses match on all G cores
    cb_reserve_back(c_sumin, G);
    const uint32_t l_sumin = get_write_ptr(c_sumin);
    uint32_t l_sumin_inj = 0;
    if constexpr (USE_COMBINE) {
        cb_reserve_back(c_sumin_inj, G);
        l_sumin_inj = get_write_ptr(c_sumin_inj);
    } else {
        (void)c_sumin_inj;
        (void)sem_inj;
    }
    cb_reserve_back(c_act_all, LR_T);
    const uint32_t l_act_all = get_write_ptr(c_act_all);
    cb_reserve_back(c_act_g, 1);
    const uint32_t l_act_g = get_write_ptr(c_act_g);
    uint32_t l_logits = 0, li = 0, lwo = 0;
    if constexpr (HAS_ROUTER) {
        cb_reserve_back(c_rscr, 3);
        l_logits = get_write_ptr(c_rscr);
        li = l_logits + mmega::BF_TILE;
        lwo = li + mmega::BF_TILE;
    }

    // 2. Prefetch W_down[sb=1] immediately at t=0 on trid=1
    cb_reserve_back(c_dw1, DOWN_SLOT1);
    const uint32_t ldw1 = get_write_ptr(c_dw1);
    noc_async_read_set_trid(1);
    mmega::read_dram_chunked<MAX_REQ>(bank, wd_addr + wd_core_off + sb0_bytes, ldw1, sb1_bytes, vc);

    // 3. Zero c_act_all & Core-1 c_wscr on trid=6
    noc_async_read_set_trid(6);
    mmega::zero_bytes(z, l_act_all, LR_T * mmega::BF_TILE);
    uint32_t l_wscr = 0;
    if constexpr (USE_COMBINE) {
        if (idx == 1u || (HAS_ROUTER && idx < R_NT && !PACK128)) {
            cb_reserve_back(c_wscr, 1);
            l_wscr = get_write_ptr(c_wscr);
            if (idx == 1u) {
                mmega::zero_bytes(z, l_wscr, mmega::BF_TILE);
            }
        }
    } else if constexpr (HAS_ROUTER && !PACK128) {
        if (idx < R_NT) {
            cb_reserve_back(c_wscr, 1);
            l_wscr = get_write_ptr(c_wscr);
        }
    }

    // 4. Push W_down[sb=1] and retire local zeroing
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_barrier_with_trid(1);
    cb_push_back(c_dw1, DOWN_SLOT1);
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
    }
    noc_async_read_barrier_with_trid(6);

    if constexpr (EARLY_WUP != 0u) {
        if (n_w > 0u) {
            cb_reserve_back(c_uw1, n_w * UP_JTILES);
            const uint32_t luw1 = get_write_ptr(c_uw1);
            for (uint32_t o = 0; o < n_w; ++o) {
                const uint32_t tj = UP_ASYM ? (n_r + o) : (2u * o + 1u);
                noc_async_read_set_trid(2 + o);
                mmega::read_dram_chunked<MAX_REQ>(
                    bank, wu_addr + (j_loc0 + tj) * UP_JBYTES, luw1 + o * UP_JBYTES, UP_JBYTES, vc);
            }
        }
    }

    // 5. Write h_out if HAS_INJECT
    if constexpr (HAS_INJECT) {
        const auto ho_acc = TensorAccessor(ho_args, ho_addr, mmega::BF_TILE);
        cb_wait_front(c_hdram, nj);
        const uint32_t lhd = get_read_ptr(c_hdram);
        if constexpr (LIVE_OUT != 0u) {
            for (uint32_t t = 0; t < nj; ++t) {
                const uint64_t hoa = ho_acc.get_noc_addr(j_glob0 + t, 0);
                noc_async_write(lhd + t * mmega::BF_TILE, hoa, 128u);
                noc_async_write(lhd + t * mmega::BF_TILE + 512u, hoa + 512u, 128u);
            }
        } else {
            for (uint32_t t = 0; t < nj; ++t) {
                noc_async_write(lhd + t * mmega::BF_TILE, ho_acc.get_noc_addr(j_glob0 + t, 0), mmega::BF_TILE);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(c_hdram, nj);
    } else {
        (void)ho_args;
        (void)ho_addr;
        (void)c_hdram;
    }

    if constexpr (EARLY_WUP == 0u) {
        if (n_w > 0u) {
            cb_reserve_back(c_uw1, n_w * UP_JTILES);
            const uint32_t luw1 = get_write_ptr(c_uw1);
            for (uint32_t o = 0; o < n_w; ++o) {
                const uint32_t tj = UP_ASYM ? (n_r + o) : (2u * o + 1u);
                noc_async_read_set_trid(2 + o);
                mmega::read_dram_chunked<MAX_REQ>(
                    bank, wu_addr + (j_loc0 + tj) * UP_JBYTES, luw1 + o * UP_JBYTES, UP_JBYTES, vc);
            }
        }
    }

    // 6. Scatter W_down c_part_dn
    if constexpr (DUAL_NOC_COMM != 0u) {
        cb_wait_front(c_part_dn, NT);
        const uint32_t lp = get_read_ptr(c_part_dn) + SBW0 * mmega::F32_TILE;
        const uint32_t dst_slot = l_sumin + idx * mmega::F32_TILE;
        if constexpr (PACK128) {
            for (uint32_t k = 0; k < SBW1; ++k) {
                const uint32_t n = SBW0 + k;
                const uint32_t src = lp + k * mmega::F32_TILE;
                if (n < LR_T) {
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 16u; ++w) {
                        mmega::wr32(src + 64u + 4u * w, mmega::rd32(src + 1024u + 4u * w));
                    }
                }
            }
            if constexpr (SBW1 > 0u && LR_T > SBW0) {
                constexpr uint32_t packed = SBW1 < LR_T - SBW0 ? SBW1 : LR_T - SBW0;
                tk::store_done(lp + (packed - 1u) * mmega::F32_TILE + 124u);
            }
        }
        for (uint32_t k = 0; k < SBW1; ++k) {
            const uint32_t n = SBW0 + k;
            const uint32_t src = lp + k * mmega::F32_TILE;
            if (n < LR_T) {
                if constexpr (PACK128) {
                    noc_async_write(src, get_noc_addr(px[n], py[n], dst_slot), 128u);
                } else {
                    noc_async_write(src, get_noc_addr(px[n], py[n], dst_slot), 64u);
                    noc_async_write(src + 1024u, get_noc_addr(px[n], py[n], dst_slot + 1024u), 64u);
                }
            } else if constexpr (USE_COMBINE) {
                const uint32_t inj_slot = l_sumin_inj + idx * mmega::F32_TILE;
                noc_async_write(src, get_noc_addr(px[1], py[1], inj_slot), 64u);
                if constexpr (!PACK128) {
                    noc_async_write(src + 1024u, get_noc_addr(px[1], py[1], inj_slot + 1024u), 64u);
                }
            }
        }
        noc_async_write_barrier();
        for (uint32_t k = 0; k < SBW1; ++k) {
            const uint32_t n = SBW0 + k;
            if (n < LR_T) {
                noc_semaphore_inc(get_noc_addr(px[n], py[n], sem_d), 1);
            } else if constexpr (USE_COMBINE) {
                noc_semaphore_inc(get_noc_addr(px[1], py[1], sem_inj), 1);
            }
        }
    } else {
        auto scatter_sb = [&](uint32_t n0, uint32_t sbw) {
            cb_wait_front(c_part_dn, sbw);
            const uint32_t lp = get_read_ptr(c_part_dn);
            const uint32_t dst_slot = l_sumin + idx * mmega::F32_TILE;
            if constexpr (PACK128) {
                for (uint32_t k = 0; k < sbw; ++k) {
                    const uint32_t n = n0 + k;
                    const uint32_t src = lp + k * mmega::F32_TILE;
                    if (n < LR_T) {
#pragma GCC unroll 8
                        for (uint32_t w = 0; w < 16u; ++w) {
                            mmega::wr32(src + 64u + 4u * w, mmega::rd32(src + 1024u + 4u * w));
                        }
                    }
                }
                if (sbw != 0u && n0 < LR_T) {
                    const uint32_t packed = sbw < LR_T - n0 ? sbw : LR_T - n0;
                    tk::store_done(lp + (packed - 1u) * mmega::F32_TILE + 124u);
                }
            }
            for (uint32_t k = 0; k < sbw; ++k) {
                const uint32_t n = n0 + k;
                const uint32_t src = lp + k * mmega::F32_TILE;
                if (n < LR_T) {
                    if constexpr (PACK128) {
                        noc_async_write(src, get_noc_addr(px[n], py[n], dst_slot), 128u);
                    } else {
                        noc_async_write(src, get_noc_addr(px[n], py[n], dst_slot), 64u);
                        noc_async_write(src + 1024u, get_noc_addr(px[n], py[n], dst_slot + 1024u), 64u);
                    }
                } else if constexpr (USE_COMBINE) {
                    const uint32_t inj_slot = l_sumin_inj + idx * mmega::F32_TILE;
                    noc_async_write(src, get_noc_addr(px[1], py[1], inj_slot), 64u);
                    if constexpr (!PACK128) {
                        noc_async_write(src + 1024u, get_noc_addr(px[1], py[1], inj_slot + 1024u), 64u);
                    }
                }
            }
            noc_async_write_barrier();
            cb_pop_front(c_part_dn, sbw);
            for (uint32_t k = 0; k < sbw; ++k) {
                const uint32_t n = n0 + k;
                if (n < LR_T) {
                    noc_semaphore_inc(get_noc_addr(px[n], py[n], sem_d), 1);
                } else if constexpr (USE_COMBINE) {
                    noc_semaphore_inc(get_noc_addr(px[1], py[1], sem_inj), 1);
                }
            }
        };
        scatter_sb(0, SBW0);
        scatter_sb(SBW0, SBW1);
    }

    if constexpr (EARLY_ROUTER != 0u) {
        for (uint32_t o = 0; o < n_w; ++o) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(2 + o);
            cb_push_back(c_uw1, UP_JTILES);
        }
        if constexpr (HAS_ROUTER) {
            cb_reserve_back(c_rw1, R_SLOT1);
            const uint32_t lrw1 = get_write_ptr(c_rw1);
            const uint32_t r_sb0_bytes = (nj * R_SBW0) * R_BYTES;
            const uint32_t r_sb1_bytes = (nj * R_SBW1) * R_BYTES;
            noc_async_read_set_trid(1);
            mmega::read_dram_chunked<MAX_REQ>(bank, rw_addr + rw_core_off + r_sb0_bytes, lrw1, r_sb1_bytes, vc);
            if (idx == 0u) {
                noc_async_read_set_trid(6);
                mmega::zero_bytes(z, li, mmega::BF_TILE);
                mmega::zero_bytes(z, lwo, mmega::BF_TILE);
            }
        }
    }

    // 7. Phase 1b reduce & act_lr broadcast (idx < LR_T)
    if (idx < LR_T) {
        volatile tt_l1_ptr uint32_t* dp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_d);
        noc_semaphore_wait(dp, G);
        noc_semaphore_set(dp, 0);
        cb_push_back(c_sumin, G);

        if (!(DUAL_NOC_COMM != 0u && idx < ACT_SPLIT)) {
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
            for (uint32_t p = 0; p < G; ++p) {
                if (p != idx) {
                    noc_semaphore_inc(get_noc_addr(px[p], py[p], sem_a), 1);
                }
            }
        }
    }

    // 8. All G cores unpack act_lr -> c_act_all
    const uint32_t want_act =
        (DUAL_NOC_COMM != 0u) ? ((idx >= ACT_SPLIT && idx < LR_T) ? (LR_T - 1u) : LR_T)
                              : ((idx < LR_T) ? (LR_T - 1u) : LR_T);
    volatile tt_l1_ptr uint32_t* ap = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_a);
    noc_semaphore_wait(ap, want_act);
    noc_semaphore_set(ap, 0);
    if constexpr (DUAL_NOC_COMM != 0u) {
        cb_pop_front(c_part_dn, NT);
    }
    if constexpr (HAS_ROUTER) {
        if (idx < LR_T && idx < R_NT) {
            cb_reserve_back(c_sumin, G);
        }
    }
    for (uint32_t k = 0; k < LR_T; ++k) {
        const uint32_t src_g = l_act_g + k * 64u;
        const uint32_t dst_act = l_act_all + k * mmega::BF_TILE;
#pragma GCC unroll 8
        for (uint32_t w = 0; w < 8u; ++w) {
            mmega::wr32(dst_act + 4u * w, mmega::rd32(src_g + 4u * w));
            mmega::wr32(dst_act + 512u + 4u * w, mmega::rd32(src_g + 32u + 4u * w));
        }
    }
    asm volatile("fence" ::: "memory");
    if constexpr (LR_T > 0u) {
        TK_CB_STORE_DONE(l_act_all + (LR_T - 1u) * mmega::BF_TILE + 540u);
    }
    cb_push_back(c_act_all, LR_T);

    // 9. Retire Writer W_up tiles & launch/retire W_router[sb=1]
    if constexpr (EARLY_ROUTER == 0u) {
        for (uint32_t o = 0; o < n_w; ++o) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(2 + o);
            cb_push_back(c_uw1, UP_JTILES);
        }
        if constexpr (HAS_ROUTER) {
            cb_reserve_back(c_rw1, R_SLOT1);
            const uint32_t lrw1 = get_write_ptr(c_rw1);
            const uint32_t r_sb0_bytes = (nj * R_SBW0) * R_BYTES;
            const uint32_t r_sb1_bytes = (nj * R_SBW1) * R_BYTES;
            noc_async_read_set_trid(1);
            mmega::read_dram_chunked<MAX_REQ>(bank, rw_addr + rw_core_off + r_sb0_bytes, lrw1, r_sb1_bytes, vc);
            if (idx == 0u) {
                noc_async_read_set_trid(6);
                mmega::zero_bytes(z, li, mmega::BF_TILE);
                mmega::zero_bytes(z, lwo, mmega::BF_TILE);
            }
        }
    } else if constexpr (HAS_ROUTER) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(1);
        cb_push_back(c_rw1, R_SLOT1);
        if (idx == 0u) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(6);
        }
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
    }

    // 10. Stream nj mixed output tiles
    const auto o_acc = TensorAccessor(o_args, o_addr, mmega::BF_TILE);
    cb_wait_front(c_out, 1);
    const uint32_t lo_base = get_read_ptr(c_out);
    if constexpr (LIVE_OUT != 0u) {
        const uint64_t oa0 = o_acc.get_noc_addr(j_glob0, 0);
        noc_async_write(lo_base, oa0, 32u);
        noc_async_write(lo_base + 512u, oa0 + 512u, 32u);
        for (uint32_t t = 1; t < nj; ++t) {
            cb_wait_front(c_out, t + 1u);
            const uint64_t oat = o_acc.get_noc_addr(j_glob0 + t, 0);
            noc_async_write(lo_base + t * mmega::BF_TILE, oat, 32u);
            noc_async_write(lo_base + t * mmega::BF_TILE + 512u, oat + 512u, 32u);
        }
    } else {
        noc_async_write(lo_base, o_acc.get_noc_addr(j_glob0, 0), mmega::BF_TILE);
        for (uint32_t t = 1; t < nj; ++t) {
            cb_wait_front(c_out, t + 1u);
            noc_async_write(lo_base + t * mmega::BF_TILE, o_acc.get_noc_addr(j_glob0 + t, 0), mmega::BF_TILE);
        }
    }
    if constexpr (HAS_ROUTER && EARLY_ROUTER == 0u) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(1);
        cb_push_back(c_rw1, R_SLOT1);
        if (idx == 0u) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(6);
        }
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
    }
    noc_async_write_barrier();
    cb_pop_front(c_out, nj);

    // 11. Optional HAS_ROUTER: scatter c_rpart -> Cores 0..R_NT-1 -> Core 0 Top-K + softmax
    if constexpr (HAS_ROUTER) {
        const uint32_t sem_rd = get_semaphore(SEM_R_DONE);
        const uint32_t sem_rf = get_semaphore(SEM_R_FIN);
        const uint32_t r_dst_slot = l_sumin + idx * mmega::F32_TILE;

        if constexpr (DUAL_NOC_COMM != 0u) {
            cb_wait_front(c_rpart, R_NT);
            const uint32_t lp = get_read_ptr(c_rpart) + R_SBW0 * mmega::F32_TILE;
            if constexpr (PACK128 && R_SBW1 > 0u) {
                for (uint32_t k = 0; k < R_SBW1; ++k) {
                    const uint32_t src = lp + k * mmega::F32_TILE;
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 16u; ++w) {
                        mmega::wr32(src + 64u + 4u * w, mmega::rd32(src + 1024u + 4u * w));
                    }
                }
                tk::store_done(lp + (R_SBW1 - 1u) * mmega::F32_TILE + 124u);
            }
            for (uint32_t k = 0; k < R_SBW1; ++k) {
                const uint32_t n = R_SBW0 + k;
                const uint32_t src = lp + k * mmega::F32_TILE;
                if constexpr (PACK128) {
                    noc_async_write(src, get_noc_addr(px[n], py[n], r_dst_slot), 128u);
                } else {
                    noc_async_write(src, get_noc_addr(px[n], py[n], r_dst_slot), 64u);
                    noc_async_write(src + 1024u, get_noc_addr(px[n], py[n], r_dst_slot + 1024u), 64u);
                }
            }
            noc_async_write_barrier();
            for (uint32_t k = 0; k < R_SBW1; ++k) {
                const uint32_t n = R_SBW0 + k;
                noc_semaphore_inc(get_noc_addr(px[n], py[n], sem_rd), 1);
            }
        } else {
            auto scatter_r_sb = [&](uint32_t n0, uint32_t sbw) {
                cb_wait_front(c_rpart, sbw);
                const uint32_t lp = get_read_ptr(c_rpart);
                if constexpr (PACK128) {
                    for (uint32_t k = 0; k < sbw; ++k) {
                        const uint32_t src = lp + k * mmega::F32_TILE;
#pragma GCC unroll 8
                        for (uint32_t w = 0; w < 16u; ++w) {
                            mmega::wr32(src + 64u + 4u * w, mmega::rd32(src + 1024u + 4u * w));
                        }
                    }
                    if (sbw != 0u) {
                        tk::store_done(lp + (sbw - 1u) * mmega::F32_TILE + 124u);
                    }
                }
                for (uint32_t k = 0; k < sbw; ++k) {
                    const uint32_t n = n0 + k;
                    const uint32_t src = lp + k * mmega::F32_TILE;
                    if constexpr (PACK128) {
                        noc_async_write(src, get_noc_addr(px[n], py[n], r_dst_slot), 128u);
                    } else {
                        noc_async_write(src, get_noc_addr(px[n], py[n], r_dst_slot), 64u);
                        noc_async_write(src + 1024u, get_noc_addr(px[n], py[n], r_dst_slot + 1024u), 64u);
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(c_rpart, sbw);
                for (uint32_t k = 0; k < sbw; ++k) {
                    const uint32_t n = n0 + k;
                    noc_semaphore_inc(get_noc_addr(px[n], py[n], sem_rd), 1);
                }
            };
            scatter_r_sb(0, R_SBW0);
            scatter_r_sb(R_SBW0, R_SBW1);
        }

        if (idx < R_NT) {
            volatile tt_l1_ptr uint32_t* rdp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rd);
            noc_semaphore_wait(rdp, G);
            noc_semaphore_set(rdp, 0);
            cb_push_back(c_sumin, G);

            cb_wait_front(c_rred, 1);
            const uint32_t lrr = get_read_ptr(c_rred);
            if constexpr (FAST_TOPK == 1u || FAST_TOPK == 2u) {
                if (idx < R_E_TILES) {
                    uint32_t lti[R_K], ltk[R_K];
                    for (uint32_t j = 0; j < R_K; ++j) {
                        ltk[j] = 0;
                        lti[j] = R_EXPERTS;
                    }
                    uint32_t lthr = 0;
                    const uint32_t base_e = idx * 32u;
                    for (uint32_t e = 0; e < 32u; ++e) {
                        const uint32_t off = PACK128 ? (4u * e) : ((e < 16u) ? (4u * e) : (1024u + 4u * (e - 16u)));
                        const uint32_t bits = mmega::rd32(lrr + off);
                        const uint32_t kk = mmega::order_key_bl(bits);
                        if (kk > lthr) {
                            mmega::pick_insert<R_K>(kk, base_e + e, lti, ltk, lthr);
                        }
                    }
                    for (uint32_t j = 0; j < R_K; ++j) {
                        const uint32_t loc_e = lti[j] - base_e;
                        const uint32_t off =
                            PACK128 ? (4u * loc_e) : ((loc_e < 16u) ? (4u * loc_e) : (1024u + 4u * (loc_e - 16u)));
                        mmega::wr32(l_logits + 8u * j, lti[j]);
                        mmega::wr32(l_logits + 8u * j + 4u, mmega::rd32(lrr + off));
                    }
                    if (idx != 0u) {
                        if constexpr (R_K > 0u) {
                            tk::store_done(l_logits + 8u * (R_K - 1u) + 4u);
                        }
                        noc_async_write(l_logits, get_noc_addr(px[0], py[0], l_logits + idx * CAND_BYTES), CAND_BYTES);
                        noc_async_write_barrier();
                        noc_semaphore_inc(get_noc_addr(px[0], py[0], sem_rf), 1);
                    } else {
                        asm volatile("fence" ::: "memory");
                    }
                } else {
                    noc_async_write(lrr, get_noc_addr(px[0], py[0], l_logits + SG_OFF), 4u);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(px[0], py[0], sem_rf), 1);
                }
            } else if constexpr (PACK128) {
                if (idx == 0u) {
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 32u; ++w) {
                        mmega::wr32(l_logits + 4u * w, mmega::rd32(lrr + 4u * w));
                    }
                } else {
                    noc_async_write(lrr, get_noc_addr(px[0], py[0], l_logits + idx * 128u), 128u);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(px[0], py[0], sem_rf), 1);
                }
            } else {
                const uint32_t dst_loc = (idx == 0u) ? l_logits : l_wscr;
#pragma GCC unroll 8
                for (uint32_t w = 0; w < 16u; ++w) {
                    mmega::wr32(dst_loc + 4u * w, mmega::rd32(lrr + 4u * w));
                    mmega::wr32(dst_loc + 64u + 4u * w, mmega::rd32(lrr + 1024u + 4u * w));
                }
                if (idx != 0u) {
                    tk::store_done(dst_loc + 124u);
                    noc_async_write(l_wscr, get_noc_addr(px[0], py[0], l_logits + idx * 128u), 128u);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(px[0], py[0], sem_rf), 1);
                } else {
                    asm volatile("fence" ::: "memory");
                }
            }
            cb_pop_front(c_rred, 1);
        }

        if (idx == 0u) {
            volatile tt_l1_ptr uint32_t* rfp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_rf);
            noc_semaphore_wait(rfp, R_NT - 1u);
            noc_semaphore_set(rfp, 0);

            uint32_t ti[R_K], tk[R_K], tb[R_K];
            for (uint32_t j = 0; j < R_K; ++j) {
                tk[j] = 0;
                ti[j] = R_EXPERTS;
                tb[j] = 0;
            }
            uint32_t thr = 0;
            uint32_t sg_bits = 0;
            if constexpr (FAST_TOPK == 1u || FAST_TOPK == 2u) {
                const uint32_t* cand = reinterpret_cast<const uint32_t*>(l_logits);
                for (uint32_t c = 0; c < R_E_TILES * R_K; ++c) {
                    const uint32_t e = cand[2u * c];
                    const uint32_t bits = cand[2u * c + 1u];
                    const uint32_t kk = mmega::order_key_bl(bits);
                    if (kk <= thr) {
                        continue;
                    }
                    uint32_t j = R_K - 1u;
                    while (j > 0u && (kk > tk[j - 1u] || (kk == tk[j - 1u] && e < ti[j - 1u]))) {
                        tk[j] = tk[j - 1u];
                        ti[j] = ti[j - 1u];
                        tb[j] = tb[j - 1u];
                        --j;
                    }
                    tk[j] = kk;
                    ti[j] = e;
                    tb[j] = bits;
                    thr = tk[R_K - 1u];
                }
                sg_bits = mmega::rd32(l_logits + SG_OFF);
            } else {
                const uint32_t* row = reinterpret_cast<const uint32_t*>(l_logits);
                for (uint32_t e = 0; e < R_EXPERTS; e += 4) {
                    const uint32_t k0 = mmega::order_key_bl(row[e]);
                    const uint32_t k1 = mmega::order_key_bl(row[e + 1]);
                    const uint32_t k2 = mmega::order_key_bl(row[e + 2]);
                    const uint32_t k3 = mmega::order_key_bl(row[e + 3]);
                    const uint32_t m01 = k0 > k1 ? k0 : k1;
                    const uint32_t m23 = k2 > k3 ? k2 : k3;
                    if ((m01 > m23 ? m01 : m23) <= thr) {
                        continue;
                    }
                    mmega::pick_insert<R_K>(k0, e, ti, tk, thr);
                    mmega::pick_insert<R_K>(k1, e + 1, ti, tk, thr);
                    mmega::pick_insert<R_K>(k2, e + 2, ti, tk, thr);
                    mmega::pick_insert<R_K>(k3, e + 3, ti, tk, thr);
                }
                for (uint32_t j = 0; j < R_K; ++j) {
                    tb[j] = row[ti[j]];
                }
                sg_bits = row[R_EXPERTS];
            }

            const int64_t lmax = mmega::to_q32(tb[0]);
            uint64_t sc[R_K];
            uint64_t sum = 0;
            for (uint32_t j = 0; j < R_K; ++j) {
                sc[j] = mmega::exp_q30(mmega::to_q32(tb[j]) - lmax);
                sum += sc[j];
            }
            if constexpr (FAST_TOPK >= 2u) {
                const int32_t p = sum ? (63 - __builtin_clzll(sum)) : 30;
                const uint32_t sh = (p > 30) ? static_cast<uint32_t>(p - 30) : 0u;
                const uint64_t inv = sum ? mmega::recip_q30(sum >> sh) : 0;
                for (uint32_t j = 0; j < R_K; ++j) {
                    const uint64_t q = (sc[j] * inv) >> (30u + sh);
                    mmega::wr16(lwo + 2u * j, mmega::q30_to_bf16(q));
                    mmega::wr16(li + 2u * j, static_cast<uint16_t>(ti[j]));
                }
            } else {
                const uint64_t inv = sum ? mmega::udiv64(static_cast<uint64_t>(1u << 30) << 30, sum) : 0;
                for (uint32_t j = 0; j < R_K; ++j) {
                    const uint64_t q = (sc[j] * inv) >> 30;
                    mmega::wr16(lwo + 2u * j, mmega::q30_to_bf16(q));
                    mmega::wr16(li + 2u * j, static_cast<uint16_t>(ti[j]));
                }
            }
            mmega::wr16(li + 2u * R_K, static_cast<uint16_t>(R_SLOT_ID));
            mmega::wr16(lwo + 2u * R_K, mmega::q30_to_bf16(mmega::sigmoid_q30(mmega::to_q32(sg_bits))));
            tk::store_done(lwo + ((2u * R_K) & ~3u));

            const auto ri_acc = TensorAccessor(ri_args, ri_addr, mmega::BF_TILE);
            const auto rw_acc = TensorAccessor(rw_args, rwout_addr, mmega::BF_TILE);
            noc_async_write(li, ri_acc.get_noc_addr(0, 0), mmega::BF_TILE);
            noc_async_write(lwo, rw_acc.get_noc_addr(0, 0), mmega::BF_TILE);
            noc_async_write_barrier();
        }
        if constexpr (DUAL_NOC_COMM != 0u) {
            cb_pop_front(c_rpart, R_NT);
        }
    } else {
        (void)c_rw1;
        (void)c_rpart;
        (void)c_rred;
        (void)c_rscr;
        (void)R_NT;
        (void)R_SBW0;
        (void)R_SBW1;
        (void)R_SLOT1;
        (void)R_EXPERTS;
        (void)R_K;
        (void)R_SLOT_ID;
        (void)SEM_R_DONE;
        (void)SEM_R_FIN;
        (void)ri_args;
        (void)rw_args;
        (void)rw_addr;
        (void)rw_core_off;
        (void)ri_addr;
        (void)rwout_addr;
        (void)l_logits;
        (void)li;
        (void)lwo;
    }

    // 12. Deferred Core-1 inject_col write
    if constexpr (USE_COMBINE) {
        if (idx == 1u) {
            volatile tt_l1_ptr uint32_t* ip = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_inj);
            noc_semaphore_wait(ip, G);
            noc_semaphore_set(ip, 0);
            cb_push_back(c_sumin_inj, G);

            cb_wait_front(c_inj_out, 1);
            const uint32_t li_out = get_read_ptr(c_inj_out);
            for (uint32_t s = 0; s < 4u; ++s) {
                mmega::wr16(l_wscr + s * 32u, mmega::rd16(li_out + s * 2u));
            }
            tk::store_done(l_wscr + 96u);
            const auto inj_acc = TensorAccessor(inj_args, inj_out_addr, mmega::BF_TILE);
            noc_async_write(l_wscr, inj_acc.get_noc_addr(0, 0), mmega::BF_TILE);
            noc_async_write_barrier();
            cb_pop_front(c_inj_out, 1);
        }
    } else {
        (void)inj_args;
        (void)inj_out_addr;
        (void)c_inj_out;
        (void)c_sumin_inj;
        (void)sem_inj;
        (void)l_sumin_inj;
        (void)l_wscr;
    }

    (void)NT;
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
    noc_async_read_barrier();
    noc_async_atomic_barrier();
}
