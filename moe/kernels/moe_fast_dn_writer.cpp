// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer of moe/moe_fast.py's TRID-ring down_fast kernel: optionally preloads residual (c_8)
// and expert down_bias tiles (c_7), streams the writer's share of down weight chunks through
// a TRID ring into c_4, then writes this core's output tile columns to y.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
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

}  // namespace mfast

void kernel_main() {
    constexpr uint32_t NC = get_compile_time_arg_val(0);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(1);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t K = get_compile_time_arg_val(2);
    constexpr uint32_t IT = get_compile_time_arg_val(3);
    constexpr uint32_t KW = get_compile_time_arg_val(4);
    constexpr bool CONTIG = get_compile_time_arg_val(5) != 0;
    constexpr bool IDS32 = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t RING = get_compile_time_arg_val(7);
    constexpr uint32_t WCH = get_compile_time_arg_val(8);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(9);
    constexpr uint32_t TB = get_compile_time_arg_val(10);
    constexpr bool HAS_RES = get_compile_time_arg_val(11) != 0;
    constexpr bool HAS_BIAS = get_compile_time_arg_val(12) != 0;
    constexpr uint32_t ET = get_compile_time_arg_val(13);
    constexpr uint32_t NT = get_compile_time_arg_val(14);
    constexpr bool DENSE_OUT = get_compile_time_arg_val(15) != 0;
    constexpr bool DYN = get_compile_time_arg_val(16) != 0;
    [[maybe_unused]] constexpr auto y_args = TensorAccessorArgs<17>();
    constexpr auto i_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<i_args.next_compile_time_args_offset()>();
    constexpr auto db_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();

    constexpr uint32_t CH_PER_E = (IT + KW - 1u) / KW;
    constexpr uint32_t TAIL_K = IT % KW;
    constexpr uint32_t CH_TILES = KW * NC;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t TID0 = 8;
    static_assert(KW >= 1 && KW <= IT && RING >= 1 && RING <= 4 && WCH >= RING + 1, "moe_fast_dn writer");

    constexpr uint32_t cb_w2 = 4, cb_dbias = 7, cb_res = 8, cb_scr = 10, cb_out = 16;

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t dn_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t coff = get_arg_val<uint32_t>(a++);
    const uint32_t estride = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t res_addr = HAS_RES ? get_arg_val<uint32_t>(a++) : 0;
    const uint32_t db_addr = HAS_BIAS ? get_arg_val<uint32_t>(a++) : 0;

    if constexpr (HAS_RES) {
        const auto res_acc = TensorAccessor(res_args, res_addr, mfast::BF_TILE);
        cb_reserve_back(cb_res, NC);
        const uint32_t rb = get_write_ptr(cb_res);
        noc_async_read_set_trid(7);
        for (uint32_t c = 0; c < ncols; ++c) {
            noc_async_read_page(col0 + c, res_acc, rb + c * mfast::BF_TILE);
        }
    }
    if constexpr (HAS_BIAS) {
        const auto db_acc = TensorAccessor(db_args, db_addr, mfast::BF_TILE);
        cb_reserve_back(cb_dbias, ET * NC);
        const uint32_t ldb = get_write_ptr(cb_dbias);
        noc_async_read_set_trid(6);
        for (uint32_t et = 0; et < ET; ++et) {
            for (uint32_t c = 0; c < ncols; ++c) {
                noc_async_read_page(et * NT + col0 + c, db_acc, ldb + (et * NC + c) * mfast::BF_TILE);
            }
        }
    }

    bool res_pushed = !HAS_RES;
    bool db_pushed = !HAS_BIAS;
    auto push_res = [&]() {
        if constexpr (HAS_RES) {
            if (!res_pushed) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(7);
                cb_push_back(cb_res, NC);
                res_pushed = true;
            }
        }
    };
    auto push_db = [&]() {
        if constexpr (HAS_BIAS) {
            if (!db_pushed) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(6);
                cb_push_back(cb_dbias, ET * NC);
                db_pushed = true;
            }
        }
    };

    if constexpr (SPLIT) {
        const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
        const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
        cb_reserve_back(cb_scr, 1);
        const uint32_t scr = get_write_ptr(cb_scr);
        noc_async_read_set_trid(5);
        noc_async_read(i_acc.get_noc_addr(0), scr, 64);
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(5);
        invalidate_l1_cache();
        volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr);
        volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);

        const uint32_t w_base = get_write_ptr(cb_w2);
        uint32_t ring_n = 0;
        uint32_t ring_head = 0;
        uint32_t g = 0, mine = 0;
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = IDS32 ? ids32[s] : ids16[s];
            if constexpr (DYN) {
                if (e == 0xFFFFu) continue;
            }
            const uint32_t base = dn_addr + e * estride + coff;
            for (uint32_t c = 0; c < CH_PER_E; ++c, ++g) {
                if (!tk::split_writer<SPLIT_ARG>(g)) {
                    continue;
                }
                cb_reserve_back(cb_w2, (ring_n + 1) * CH_TILES);
                uint32_t dst = get_write_ptr(cb_w2) + ring_n * CH_BYTES;
                if (dst >= w_base + W_BYTES) {
                    dst -= W_BYTES;
                }
                noc_async_read_set_trid(TID0 + ring_head);
                const uint32_t ck = (TAIL_K != 0u && c + 1u == CH_PER_E) ? TAIL_K : KW;
                const uint32_t src = base + c * KW * ncols * TB;
                if (CONTIG && ncols == NC) {
                    mfast::read_dram_chunked<MAX_REQ>(bank, src, dst, ck * NC * TB, vc);
                } else {
                    for (uint32_t k = 0; k < ck; ++k) {
                        if (ncols > 0) {
                            noc_async_read(
                                get_noc_addr_from_bank_id<true>(bank, src + k * ncols * TB),
                                dst + k * NC * TB,
                                ncols * TB,
                                noc_index,
                                vc);
                        }
                    }
                    if (ncols < NC && mine < WCH) {
                        for (uint32_t k = 0; k < KW; ++k) {
                            mfast::zero_bytes(z, dst + (k * NC + ncols) * TB, (NC - ncols) * TB);
                        }
                    }
                }
                ++mine;
                ++ring_n;
                ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
                push_res();
                if (ring_n == RING) {
                    const uint32_t tail = (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
                    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
                    }
                    noc_async_read_barrier_with_trid(TID0 + tail);
                    cb_push_back(cb_w2, CH_TILES);
                    --ring_n;
                }
            }
        }
        push_res();
        push_db();
        noc_async_read_barrier();
        while (ring_n > 0) {
            cb_push_back(cb_w2, CH_TILES);
            --ring_n;
        }
        noc_async_read_set_trid(0);
    } else {
        push_res();
        push_db();
        noc_async_read_set_trid(0);
    }

    [[maybe_unused]] const auto y_acc = TensorAccessor(y_args, y_addr, mfast::BF_TILE);
    cb_wait_front(cb_out, NC);
    const uint32_t rd = get_read_ptr(cb_out);
    if constexpr (DENSE_OUT) {
        for (uint32_t c = 0; c < ncols; ++c) {
            const uint32_t t = col0 + c;
            const uint32_t pt = t >> 5;
            const uint32_t r = t & 31u;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const uint64_t da = get_noc_addr_from_bank_id<false>(
                pt % NUM_L1_BANKS, y_addr + (pt / NUM_L1_BANKS) * mfast::BF_TILE);
            const uint32_t src = rd + c * mfast::BF_TILE;
            noc_async_write(src, da + fl * 512u + fr * 32u, 32u);
            noc_async_write(src + 512u, da + (fl + 1u) * 512u + fr * 32u, 32u);
        }
    } else {
        for (uint32_t c = 0; c < ncols; ++c) {
            noc_async_write_page(col0 + c, y_acc, rd + c * mfast::BF_TILE);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, NC);
}
