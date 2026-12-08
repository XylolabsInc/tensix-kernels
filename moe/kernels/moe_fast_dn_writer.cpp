// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Xylolabs
//
// Writer of moe/moe_fast.py's TRID-ring down_fast kernel: streams the writer's share of
// BFP4_b down weight chunks through a TRID ring into c_4, then writes this core's output
// tile columns to y.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "split.h"

namespace mfast {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t TB = 576;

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
    constexpr auto y_args = TensorAccessorArgs<10>();
    constexpr auto i_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();

    constexpr uint32_t CH_PER_E = IT / KW;
    constexpr uint32_t CH_TILES = KW * NC;
    constexpr uint32_t CH_BYTES = CH_TILES * mfast::TB;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t TID0 = 8;
    static_assert(RING >= 1 && RING <= 4 && WCH >= RING + 1, "moe_fast_dn writer");

    constexpr uint32_t cb_w2 = 4, cb_scr = 10, cb_out = 16;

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

    if constexpr (SPLIT) {
        const auto i_acc = TensorAccessor(i_args, ids_addr, 64);
        const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
        cb_reserve_back(cb_scr, 1);
        const uint32_t scr = get_write_ptr(cb_scr);
        noc_async_read(i_acc.get_noc_addr(0), scr, 64);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* ids16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scr);
        volatile tt_l1_ptr uint32_t* ids32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);

        const uint32_t w_base = get_write_ptr(cb_w2);
        uint32_t ring_n = 0;
        uint32_t ring_head = 0;
        uint32_t g = 0, mine = 0;
        for (uint32_t s = 0; s < K; ++s) {
            const uint32_t e = IDS32 ? ids32[s] : ids16[s];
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
                const uint32_t src = base + c * KW * ncols * mfast::TB;
                noc_async_read_set_trid(TID0 + ring_head);
                if (CONTIG && ncols == NC) {
                    mfast::read_dram_chunked<MAX_REQ>(bank, src, dst, CH_BYTES, vc);
                } else {
                    for (uint32_t k = 0; k < KW; ++k) {
                        if (ncols > 0) {
                            noc_async_read(
                                get_noc_addr_from_bank_id<true>(bank, src + k * ncols * mfast::TB),
                                dst + k * NC * mfast::TB,
                                ncols * mfast::TB,
                                noc_index,
                                vc);
                        }
                        if (ncols < NC && mine < WCH) {
                            mfast::zero_bytes(z, dst + (k * NC + ncols) * mfast::TB, (NC - ncols) * mfast::TB);
                        }
                    }
                }
                ++mine;
                ++ring_n;
                ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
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
        noc_async_read_barrier();
        while (ring_n > 0) {
            cb_push_back(cb_w2, CH_TILES);
            --ring_n;
        }
        noc_async_read_set_trid(0);
    }

    const auto y_acc = TensorAccessor(y_args, y_addr, mfast::BF_TILE);
    cb_wait_front(cb_out, NC);
    const uint32_t rd = get_read_ptr(cb_out);
    for (uint32_t c = 0; c < ncols; ++c) {
        noc_async_write_page(col0 + c, y_acc, rd + c * mfast::BF_TILE);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, NC);
}
