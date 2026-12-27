// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of moe/moe_fast.py down_fast kernel: streams h activations (with optional XROWS=1
// row-0 reads via zero-division bank stepping into a pre-zeroed ring buffer) overlapped with a
// continuous TRID-ring stream of moe8.pack() down weights across all k chosen experts. Issues
// DRAM weight reads ahead of L1 activation reads to hide DRAM startup latency. Optional
// HAS_BIAS packs the k expert scores into ET sparse BF16 row-0 tiles (cb_bscale).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"
#include "split.h"

namespace mfast {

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

inline void zero_bytes(uint64_t z, uint32_t dst, uint32_t bytes) {
    for (uint32_t off = 0; off < bytes; off += MEM_ZEROS_SIZE) {
        const uint32_t n = (bytes - off < MEM_ZEROS_SIZE) ? (bytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, n);
    }
}

template <uint32_t H_MODE, typename Acc>
FORCE_INLINE uint64_t next_h_addr(uint32_t page, uint32_t h_addr, uint32_t& hb, uint32_t& hoff, const Acc& acc) {
    if constexpr (H_MODE == 1) {
        const uint64_t a = get_noc_addr_from_bank_id<false>(hb, h_addr + hoff);
        if (++hb == NUM_L1_BANKS) {
            hb = 0;
            hoff += BF_TILE;
        }
        return a;
    } else if constexpr (H_MODE == 2) {
        const uint64_t a = get_noc_addr_from_bank_id<true>(hb, h_addr + hoff);
        if (++hb == NUM_DRAM_BANKS) {
            hb = 0;
            hoff += BF_TILE;
        }
        return a;
    } else {
        return acc.get_noc_addr(page);
    }
}

}  // namespace mfast

void kernel_main() {
    constexpr uint32_t K = get_compile_time_arg_val(0);
    constexpr uint32_t IT = get_compile_time_arg_val(1);
    constexpr uint32_t KW = get_compile_time_arg_val(2);
    constexpr uint32_t NC = get_compile_time_arg_val(3);
    constexpr bool IDS32 = get_compile_time_arg_val(4) != 0;
    constexpr bool CONTIG = get_compile_time_arg_val(5) != 0;
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(6);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t RING = get_compile_time_arg_val(7);
    constexpr uint32_t WCH = get_compile_time_arg_val(8);
    constexpr uint32_t X_PAGES = get_compile_time_arg_val(9);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(10);
    constexpr uint32_t XROWS = get_compile_time_arg_val(11);
    constexpr uint32_t TB = get_compile_time_arg_val(12);
    constexpr bool HAS_BIAS = get_compile_time_arg_val(13) != 0;
    constexpr uint32_t ET = get_compile_time_arg_val(14);
    constexpr uint32_t H_MODE = get_compile_time_arg_val(15);
    constexpr bool DYN = get_compile_time_arg_val(16) != 0;
    constexpr auto h_args = TensorAccessorArgs<17>();
    constexpr auto i_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();

    constexpr uint32_t CH_PER_E = (IT + KW - 1u) / KW;
    constexpr uint32_t TAIL_K = IT % KW;
    constexpr uint32_t G_TOT = K * CH_PER_E;
    constexpr uint32_t CH_TILES = KW * NC;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t X_BYTES = X_PAGES * mfast::BF_TILE;
    constexpr uint32_t TID0 = 1;
    static_assert(KW >= 1 && KW <= IT && K <= 16 && RING >= 1 && RING <= 4 && WCH >= RING + 1, "moe_fast_dn reader");

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_meta = 3, cb_bscale = 6, cb_scr = 9;

    uint32_t a = 0;
    const uint32_t h_addr = get_arg_val<uint32_t>(a++);
    const uint32_t dn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t coff = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t estride = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t scores_addr = HAS_BIAS ? get_arg_val<uint32_t>(a++) : 0;

    [[maybe_unused]] const auto h_acc = TensorAccessor(h_args, h_addr, mfast::BF_TILE);
    const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    noc_async_read(i_acc.get_noc_addr(0), scr, 64);
    uint32_t lbsc = 0;
    if constexpr (HAS_BIAS) {
        const auto s_acc = TensorAccessor(s_args, scores_addr, 64);
        noc_async_read(s_acc.get_noc_addr(0), scr + 64, 64);
        cb_reserve_back(cb_bscale, ET);
        lbsc = get_write_ptr(cb_bscale);
        mfast::zero_bytes(z, lbsc, ET * mfast::BF_TILE);
    }
    const uint32_t x_base = get_write_ptr(cb_x);
    if constexpr (XROWS == 1) {
        mfast::zero_bytes(z, x_base, X_BYTES);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();

    volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr);
    volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);

    uint32_t act_s[16], act_e[16];
    uint32_t n_act = 0;
    if constexpr (DYN) {
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = IDS32 ? ids32[s] : ids16[s];
            if (e != 0xFFFFu) {
                act_s[n_act] = s;
                act_e[n_act] = e;
                ++n_act;
            }
        }
        cb_reserve_back(cb_meta, 1);
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_meta))[0] = n_act * CH_PER_E;
        asm volatile("fence" ::: "memory");
        TK_CB_STORE_DONE(get_write_ptr(cb_meta));
        cb_push_back(cb_meta, 1);
    }

    if constexpr (HAS_BIAS) {
        uint32_t last_scale_word = 0;
        volatile tt_l1_ptr uint16_t* sc16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr + 64);
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = IDS32 ? ids32[s] : ids16[s];
            if constexpr (DYN) {
                if (e == 0xFFFFu) continue;
            }
            const uint32_t et = e >> 5;
            const uint32_t col = e & 31u;
            const uint32_t off = ((col >= 16u) ? 512u : 0u) + (col & 15u) * 2u;
            *reinterpret_cast<tt_l1_ptr uint16_t*>(lbsc + et * mfast::BF_TILE + off) = sc16[s];
            last_scale_word = lbsc + et * mfast::BF_TILE + (off & ~3u);
        }
        asm volatile("fence" ::: "memory");
        if (last_scale_word != 0u) {
            TK_CB_STORE_DONE(last_scale_word);
        }
        cb_push_back(cb_bscale, ET);
    }

    const uint32_t w_base = get_write_ptr(cb_w);
    uint32_t ring_n = 0;
    uint32_t ring_head = 0;
    uint32_t x_inflight = 0;
    uint32_t slot_units[RING];
    uint32_t mine = 0;
    uint32_t s_cur = 0;
    uint32_t c_cur = 0;
    uint32_t hb = 0;
    uint32_t hoff = 0;

    const uint32_t g_tot = DYN ? (n_act * CH_PER_E) : G_TOT;
    for (uint32_t g = 0; g < g_tot;) {
        const uint32_t n = (SPLIT && g + 1 < g_tot && tk::split_writer<SPLIT_ARG>(g + 1)) ? 2u : 1u;

        cb_reserve_back(cb_x, (x_inflight + n) * KW);
        cb_reserve_back(cb_w, (ring_n + 1) * CH_TILES);

        const uint32_t x_wp = get_write_ptr(cb_x);
        uint32_t w_dst = get_write_ptr(cb_w) + ring_n * CH_BYTES;
        if (w_dst >= w_base + W_BYTES) {
            w_dst -= W_BYTES;
        }

        noc_async_read_set_trid(TID0 + ring_head);
        const uint32_t e = DYN ? act_e[s_cur] : (IDS32 ? ids32[s_cur] : ids16[s_cur]);
        const uint32_t ck = (TAIL_K != 0u && c_cur + 1u == CH_PER_E) ? TAIL_K : KW;
        const uint32_t src = dn_addr + e * estride + coff + c_cur * KW * ncols * TB;
        if (CONTIG && ncols == NC) {
            mfast::read_dram_chunked<MAX_REQ>(bank, src, w_dst, ck * NC * TB, vc);
        } else {
            for (uint32_t k = 0; k < ck; ++k) {
                if (ncols > 0) {
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(bank, src + k * ncols * TB),
                        w_dst + k * NC * TB,
                        ncols * TB,
                        noc_index,
                        vc);
                }
            }
            if (ncols < NC && mine < WCH) {
                for (uint32_t k = 0; k < KW; ++k) {
                    mfast::zero_bytes(z, w_dst + (k * NC + ncols) * TB, (NC - ncols) * TB);
                }
            }
        }
        ++mine;

        uint32_t sq = s_cur;
        uint32_t cq = c_cur;
        for (uint32_t q = 0; q < n; ++q) {
            uint32_t lq = x_wp + (x_inflight + q) * KW * mfast::BF_TILE;
            if (lq >= x_base + X_BYTES) {
                lq -= X_BYTES;
            }
            const uint32_t ck_q = (TAIL_K != 0u && cq + 1u == CH_PER_E) ? TAIL_K : KW;
            const uint32_t slot_q = DYN ? act_s[sq] : sq;
            const uint32_t h_page0 = slot_q * IT + cq * KW;
            for (uint32_t k = 0; k < ck_q; ++k) {
                const uint64_t ha = mfast::next_h_addr<H_MODE>(h_page0 + k, h_addr, hb, hoff, h_acc);
                const uint32_t dst = lq + k * mfast::BF_TILE;
                if constexpr (XROWS > 0) {
                    noc_async_read(ha, dst, 32);
                    noc_async_read(ha + 512, dst + 512, 32);
                } else {
                    noc_async_read(ha, dst, mfast::BF_TILE);
                }
            }
            if (++cq == CH_PER_E) {
                cq = 0;
                ++sq;
            }
        }

        slot_units[ring_head] = n;
        x_inflight += n;
        ++ring_n;
        ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;

        if (ring_n == RING) {
            const uint32_t tail = (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(TID0 + tail);
            cb_push_back(cb_w, CH_TILES);
            const uint32_t un = slot_units[tail];
            for (uint32_t q = 0; q < un; ++q) {
                cb_push_back(cb_x, KW);
            }
            x_inflight -= un;
            --ring_n;
        }
        g += n;
        s_cur = sq;
        c_cur = cq;
    }

    noc_async_read_barrier();
    while (ring_n > 0) {
        const uint32_t tail = (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
        cb_push_back(cb_w, CH_TILES);
        const uint32_t un = slot_units[tail];
        for (uint32_t q = 0; q < un; ++q) {
            cb_push_back(cb_x, KW);
        }
        x_inflight -= un;
        --ring_n;
    }
    noc_async_read_set_trid(0);
}
