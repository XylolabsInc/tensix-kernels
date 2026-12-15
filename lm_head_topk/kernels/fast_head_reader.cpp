// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader of lm_head_topk's single-dispatch fast decode head (fast_head.py): loads the
// single-token activation x [1, 1, 1, dim] once into c_0 (optionally row-0 only when XROWS > 0)
// overlapped with a continuous TRID-ring stream of contiguous subblock-major BFP4_b weights from
// the core's assigned DRAM bank into c_1.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace fhead {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t BFP4_TILE = 576;

template <uint32_t ARG>
constexpr uint32_t split_period() {
    return ARG == 1 ? 2u : (ARG >> 24) & 0x3Fu;
}

template <uint32_t ARG>
constexpr uint32_t split_mask() {
    return ARG == 1 ? 2u : ARG & 0xFFFFFFu;
}

template <uint32_t ARG>
inline uint32_t split_writer(uint32_t g) {
    if constexpr (ARG == 0) {
        return 0u;
    } else if constexpr (ARG == 1) {
        return g & 1u;
    } else {
        return (split_mask<ARG>() >> (g % split_period<ARG>())) & 1u;
    }
}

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

}  // namespace fhead

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(3);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t RING = get_compile_time_arg_val(4);
    constexpr uint32_t WCH = get_compile_time_arg_val(5);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(6);
    constexpr uint32_t XROWS = get_compile_time_arg_val(7);
    constexpr uint32_t TILE_BYTES = get_compile_time_arg_val(8);
    constexpr auto x_args = TensorAccessorArgs<9>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    constexpr uint32_t CH_BYTES = CH_TILES * TILE_BYTES;
    constexpr uint32_t W_BYTES = WCH * CH_BYTES;
    constexpr uint32_t TID0 = 1;
    static_assert(RING >= 1 && RING <= 6 && WCH >= RING + 1, "fast_head reader: ring/WCH");

    constexpr uint32_t cb_x = 0, cb_w = 1;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t w_off = get_arg_val<uint32_t>(a++);
    const uint32_t n_sb = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);

    const auto x_acc = TensorAccessor(x_args, x_addr, fhead::BF_TILE);

    cb_reserve_back(cb_x, KT);
    const uint32_t lx = get_write_ptr(cb_x);
    noc_async_read_set_trid(7);
    if constexpr (XROWS > 0) {
        if constexpr (XROWS == 1) {
            fhead::zero_bytes(get_noc_addr(MEM_ZEROS_BASE), lx, KT * fhead::BF_TILE);
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(7);
        }
        for (uint32_t k = 0; k < KT; ++k) {
            const uint64_t xa = x_acc.get_noc_addr(k);
            noc_async_read(xa, lx + k * fhead::BF_TILE, 32);
            noc_async_read(xa + 512, lx + k * fhead::BF_TILE + 512, 32);
        }
    } else {
        for (uint32_t k = 0; k < KT; ++k) {
            noc_async_read_page(k, x_acc, lx + k * fhead::BF_TILE);
        }
    }

    const uint32_t w_base = get_write_ptr(cb_w);
    uint32_t ring_n = 0;
    uint32_t ring_head = 0;
    bool x_pushed = false;

    const uint32_t total_g = n_sb * CHUNKS;
    for (uint32_t g = 0; g < total_g; ++g) {
        if (SPLIT && fhead::split_writer<SPLIT_ARG>(g)) {
            continue;
        }
        cb_reserve_back(cb_w, (ring_n + 1) * CH_TILES);
        uint32_t dst = get_write_ptr(cb_w) + ring_n * CH_BYTES;
        if (dst >= w_base + W_BYTES) {
            dst -= W_BYTES;
        }
        noc_async_read_set_trid(TID0 + ring_head);
        fhead::read_dram_chunked<MAX_REQ>(bank, w_addr + w_off + g * CH_BYTES, dst, CH_BYTES, vc);
        ++ring_n;
        ring_head = (ring_head + 1 == RING) ? 0 : ring_head + 1;
        if (!x_pushed) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(7);
            cb_push_back(cb_x, KT);
            x_pushed = true;
        }
        if (ring_n == RING) {
            const uint32_t tail = (ring_head >= ring_n) ? (ring_head - ring_n) : (ring_head + RING - ring_n);
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_barrier_with_trid(TID0 + tail);
            cb_push_back(cb_w, CH_TILES);
            --ring_n;
        }
    }
    if (!x_pushed) {
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_barrier_with_trid(7);
        cb_push_back(cb_x, KT);
    }
    noc_async_read_barrier();
    while (ring_n > 0) {
        cb_push_back(cb_w, CH_TILES);
        --ring_n;
    }
    noc_async_read_set_trid(0);
}
