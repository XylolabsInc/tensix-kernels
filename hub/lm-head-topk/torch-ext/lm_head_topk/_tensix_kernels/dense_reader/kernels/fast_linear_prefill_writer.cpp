// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Writer for K-chunked M-blocked prefill of fast_linear (v2: L1-acc compatible):
// Phase 0 (HAS_RES): streams residual tiles into c_8 before K-loop.
// Phase 1: streams S_GRP contiguous weight subblocks from DRAM bank into c_1 on NOC1.
// Phase 2: drains final output tiles from c_16 into interleaved Y.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace flin_pf {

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

}  // namespace flin_pf

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t MT_SUB = get_compile_time_arg_val(3);
    constexpr uint32_t M_SUBS = get_compile_time_arg_val(4);
    constexpr uint32_t S_GRP = get_compile_time_arg_val(5);
    constexpr uint32_t TB = get_compile_time_arg_val(6);
    constexpr uint32_t MAX_REQ = get_compile_time_arg_val(7);
    constexpr bool GLU = get_compile_time_arg_val(8) != 0;
    constexpr bool HAS_RES = get_compile_time_arg_val(9) != 0;
    constexpr auto y_args = TensorAccessorArgs<10>();
    constexpr auto res_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    constexpr uint32_t CH_BYTES = CH_TILES * TB;
    constexpr uint32_t SB_BYTES = KT * SBW * TB;
    constexpr uint32_t W_PUSH = S_GRP * CH_TILES;
    constexpr uint32_t OUT_SBW = GLU ? (SBW / 2) : SBW;
    constexpr uint32_t B_RES = MT_SUB * SBW;
    constexpr uint32_t B_OUT = MT_SUB * OUT_SBW;

    constexpr uint32_t cb_w = 1, cb_res = 8, cb_out = 16;

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t nt_out = get_arg_val<uint32_t>(a++);
    const uint32_t out_col0 = get_arg_val<uint32_t>(a++);
    const uint32_t nv_out = get_arg_val<uint32_t>(a++);
    const uint32_t mt0 = get_arg_val<uint32_t>(a++);
    const uint32_t mt_valid = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t bank = get_arg_val<uint32_t>(a++);
    const uint32_t w_off = get_arg_val<uint32_t>(a++);
    const uint32_t n_sb = get_arg_val<uint32_t>(a++);
    const uint32_t vc = get_arg_val<uint32_t>(a++);
    const uint32_t res_addr = get_arg_val<uint32_t>(a++);

    const uint32_t ty = get_tile_size(cb_out);
    const auto y_acc = TensorAccessor(y_args, y_addr, ty);
    const uint32_t tr = HAS_RES ? get_tile_size(cb_res) : 0;
    const auto res_acc = TensorAccessor(res_args, res_addr, tr);

    for (uint32_t sb_base = 0; sb_base < n_sb; sb_base += S_GRP) {
        const uint32_t sg_cur = (n_sb - sb_base < S_GRP) ? (n_sb - sb_base) : S_GRP;

        // Phase 0: feed residual tiles into c_8 so compute seeds c_2 before K-loop
        if constexpr (HAS_RES) {
            for (uint32_t sg = 0; sg < sg_cur; ++sg) {
                const uint32_t sb_col0 = (sb_base + sg) * SBW;
                for (uint32_t ms = 0; ms < M_SUBS; ++ms) {
                    cb_reserve_back(cb_res, B_RES);
                    const uint32_t rb = get_write_ptr(cb_res);
                    for (uint32_t m = 0; m < MT_SUB; ++m) {
                        const uint32_t m_loc = ms * MT_SUB + m;
                        if (m_loc < mt_valid) {
                            for (uint32_t j = 0; j < SBW; ++j) {
                                const uint32_t col = sb_col0 + j;
                                if (col < nv_out) {
                                    noc_async_read_page(
                                        (mt0 + m_loc) * nt_out + out_col0 + col,
                                        res_acc,
                                        rb + (m * SBW + j) * tr);
                                }
                            }
                        }
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_res, B_RES);
                }
            }
        }

        // Phase 1: stream weight K-chunks into c_1
        for (uint32_t c = 0; c < CHUNKS; ++c) {
            cb_reserve_back(cb_w, W_PUSH);
            uint32_t dst = get_write_ptr(cb_w);
            for (uint32_t sg = 0; sg < sg_cur; ++sg) {
                const uint32_t src_off = w_addr + w_off + (sb_base + sg) * SB_BYTES + c * CH_BYTES;
                flin_pf::read_dram_chunked<MAX_REQ>(bank, src_off, dst + sg * CH_BYTES, CH_BYTES, vc);
            }
            noc_async_read_barrier();
            cb_push_back(cb_w, W_PUSH);
        }

        // Phase 2: drain final outputs from c_16
        for (uint32_t sg = 0; sg < sg_cur; ++sg) {
            const uint32_t sb_out0 = (sb_base + sg) * OUT_SBW;
            for (uint32_t ms = 0; ms < M_SUBS; ++ms) {
                cb_wait_front(cb_out, B_OUT);
                const uint32_t rd = get_read_ptr(cb_out);
                for (uint32_t m = 0; m < MT_SUB; ++m) {
                    const uint32_t m_loc = ms * MT_SUB + m;
                    if (m_loc < mt_valid) {
                        for (uint32_t j = 0; j < OUT_SBW; ++j) {
                            const uint32_t col = sb_out0 + j;
                            if (col < nv_out) {
                                noc_async_write_page(
                                    (mt0 + m_loc) * nt_out + out_col0 + col,
                                    y_acc,
                                    rd + (m * OUT_SBW + j) * ty);
                            }
                        }
                    }
                }
                noc_async_write_barrier();
                cb_pop_front(cb_out, B_OUT);
            }
        }
    }
    noc_async_write_barrier();
}
