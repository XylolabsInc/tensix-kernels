// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Compute of lm_head_topk's single-dispatch fast decode head (fast_head.py): K-innermost
// matmul_block accumulation directly in FP32 Dst registers across subblocks of SBW (4 or 8)
// output columns, avoiding intermediate L1 accumulator traffic.
//
// CBs: c_0 x (KT bf16 tiles), c_1 reader weights (BFP4_b), c_4 writer weights (BFP4_b, SPLIT),
//      c_16 subblock logits (SBW bf16 tiles per subblock, scanned in place by the writer).

#pragma GCC optimize("O2")

#include "dense_ops.h"

namespace fhead {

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

}  // namespace fhead

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t SBW = get_compile_time_arg_val(2);
    constexpr uint32_t SPLIT_ARG = get_compile_time_arg_val(3);
    constexpr bool SPLIT = SPLIT_ARG != 0;
    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t CH_TILES = KW * SBW;
    static_assert(KT % KW == 0 && (SBW == 4 || SBW == 8), "fast_head: KT % KW == 0 and SBW in {4, 8}");

    const uint32_t n_sb = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x = 0, cb_w = 1, cb_w2 = 4, cb_out = 16;

    tk::mm_init(cb_x, cb_w, cb_out, SBW, 1, KT);
    cb_wait_front(cb_x, KT);

    uint32_t g = 0;
    for (uint32_t s = 0; s < n_sb; ++s) {
        tile_regs_acquire();
        for (uint32_t c = 0; c < CHUNKS; ++c, ++g) {
            const uint32_t cw = (SPLIT && fhead::split_writer<SPLIT_ARG>(g)) ? cb_w2 : cb_w;
            cb_wait_front(cw, CH_TILES);
            for (uint32_t k = 0; k < KW; ++k) {
                matmul_block(cb_x, cw, c * KW + k, k * SBW, 0, 0, SBW, 1, KT);
            }
            cb_pop_front(cw, CH_TILES);
        }
        tile_regs_commit();
        tile_regs_wait();
        cb_reserve_back(cb_out, SBW);
        for (uint32_t j = 0; j < SBW; ++j) {
            pack_tile(j, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, SBW);
    }
    cb_pop_front(cb_x, KT);
}
