// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader (NOC0) of dense_reader/fast_rmsnorm.py::reduce2_rmsnorm (post-norm + optional
// BF16 or FP32 residual add). Streams rank-0 dense-packed y0 into NP dense tiles, and
// optionally reads this core's owned n_own rows of residual directly into cb_res.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace r2p_r {

constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t FP32_TILE = 4096;

template <uint32_t KT, uint32_t NP>
inline void zero_tail(uint64_t z, uint32_t base_dst) {
    constexpr uint32_t rem = KT & 31u;
    if constexpr (rem == 0u) return;
    const uint32_t last = base_dst + (NP - 1u) * BF_TILE;
    if constexpr (rem <= 16u) {
        if constexpr (rem < 16u) {
            noc_async_read(z, last + rem * 32u, (16u - rem) * 32u);
            noc_async_read(z, last + 512u + rem * 32u, (16u - rem) * 32u);
        }
        noc_async_read(z, last + 1024u, 1024u);
    } else {
        constexpr uint32_t rem2 = rem - 16u;
        noc_async_read(z, last + 1024u + rem2 * 32u, (16u - rem2) * 32u);
        noc_async_read(z, last + 1536u + rem2 * 32u, (16u - rem2) * 32u);
    }
}

template <uint32_t KT, uint32_t NP, uint32_t TILE0>
inline void read_dense_direct(uint32_t base_addr, uint32_t dst_base, uint64_t z, uint32_t p_start) {
    constexpr uint32_t rem = KT & 31u;
    for (uint32_t i = 0; i < NP; ++i) {
        const uint32_t p = (p_start + i < NP) ? (p_start + i) : (p_start + i - NP);
        const uint32_t g = TILE0 + p;
        const uint64_t a = get_noc_addr_from_bank_id<false>(g % NUM_L1_BANKS, base_addr + (g / NUM_L1_BANKS) * BF_TILE);
        const uint32_t dst = dst_base + p * BF_TILE;
        if (rem == 0u || p + 1u < NP) {
            noc_async_read(a, dst, BF_TILE);
        } else if constexpr (rem <= 16u) {
            noc_async_read(a, dst, rem * 32u);
            noc_async_read(a + 512u, dst + 512u, rem * 32u);
        } else {
            constexpr uint32_t rem2 = rem - 16u;
            noc_async_read(a, dst, 1024u);
            noc_async_read(a + 1024u, dst + 1024u, rem2 * 32u);
            noc_async_read(a + 1536u, dst + 1536u, rem2 * 32u);
        }
    }
    zero_tail<KT, NP>(z, dst_base);
}

}  // namespace r2p_r

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t NP = get_compile_time_arg_val(1);
    constexpr bool HAS_RES = get_compile_time_arg_val(2) != 0;
    constexpr bool RES_FP32 = get_compile_time_arg_val(3) != 0;
    constexpr bool DENSE_RES_IN = get_compile_time_arg_val(4) != 0;
    [[maybe_unused]] constexpr auto res_args = TensorAccessorArgs<5>();

    constexpr uint32_t cb_y0 = 0, cb_res = 1, cb_rscr = 10;

    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t r_addr = get_arg_val<uint32_t>(1);
    const uint32_t t0     = get_arg_val<uint32_t>(2);
    const uint32_t n_own  = get_arg_val<uint32_t>(3);
    const uint32_t r0     = t0 & 31u;
    const uint32_t p0     = (t0 >> 5) % NP;

    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);

    cb_reserve_back(cb_y0, NP);
    r2p_r::read_dense_direct<KT, NP, 0u>(y_addr, get_write_ptr(cb_y0), z, p0);

    if constexpr (HAS_RES && DENSE_RES_IN) {
        const uint32_t my_pt = t0 >> 5;
        cb_reserve_back(cb_res, 1);
        const uint64_t ra = get_noc_addr_from_bank_id<false>(
            my_pt % NUM_L1_BANKS, r_addr + (my_pt / NUM_L1_BANKS) * r2p_r::BF_TILE);
        noc_async_read(ra, get_write_ptr(cb_res), r2p_r::BF_TILE);
        noc_async_read_barrier();
        cb_push_back(cb_y0, NP);
        cb_push_back(cb_res, 1);
    } else if constexpr (HAS_RES) {
        constexpr uint32_t RT = RES_FP32 ? r2p_r::FP32_TILE : r2p_r::BF_TILE;
        const auto res_acc = TensorAccessor(res_args, r_addr, RT);
        cb_reserve_back(cb_rscr, 1);
        const uint32_t lrscr = get_write_ptr(cb_rscr);
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint64_t ra = res_acc.get_noc_addr(t0 + i);
            if constexpr (RES_FP32) {
                noc_async_read(ra, lrscr + i * 128u, 64u);
                noc_async_read(ra + 1024u, lrscr + i * 128u + 64u, 64u);
            } else {
                noc_async_read(ra, lrscr + i * 128u, 64u);
                noc_async_read(ra + 512u, lrscr + i * 128u + 64u, 64u);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_y0, NP);

        // Pack n_own residual rows into 1 dense tile cb_res while compute runs steps 1-3!
        cb_reserve_back(cb_res, 1);
        const uint32_t lr = get_write_ptr(cb_res);
        noc_async_read(z, lr, RT);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < n_own; ++i) {
            const uint32_t r = r0 + i;
            const uint32_t fl = (r < 16u) ? 0u : 2u;
            const uint32_t fr = r & 15u;
            const tt_l1_ptr uint32_t* sl = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u);
            const tt_l1_ptr uint32_t* sr = reinterpret_cast<const tt_l1_ptr uint32_t*>(lrscr + i * 128u + 64u);
            if constexpr (RES_FP32) {
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lr + fl * 1024u + fr * 64u);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lr + (fl + 1u) * 1024u + fr * 64u);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 16; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            } else {
                tt_l1_ptr uint32_t* dl = reinterpret_cast<tt_l1_ptr uint32_t*>(lr + fl * 512u + fr * 32u);
                tt_l1_ptr uint32_t* dr = reinterpret_cast<tt_l1_ptr uint32_t*>(lr + (fl + 1u) * 512u + fr * 32u);
#pragma GCC unroll 8
                for (uint32_t q = 0; q < 8; ++q) {
                    dl[q] = sl[q];
                    dr[q] = sr[q];
                }
            }
        }
        asm volatile("fence" ::: "memory");
        if (n_own != 0u) {
            const uint32_t last = r0 + n_own - 1u;
            TK_CB_STORE_DONE(lr + ((last & 16u) ? 3u : 1u) * (RES_FP32 ? 1024u : 512u)
                             + ((last & 15u) + 1u) * (RES_FP32 ? 64u : 32u) - 4u);
        }
        cb_push_back(cb_res, 1);
    } else {
        noc_async_read_barrier();
        cb_push_back(cb_y0, NP);
    }
}
