// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Reader for K-chunked M-blocked prefill of fast_linear: streams X[mt0..mt0+M_BLK-1, c*KW..(c+1)*KW-1]
// into c_0 on NOC0 with per-core (m, k) bank staggering to avoid lockstep DRAM bank contention.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(0);
    constexpr uint32_t KW = get_compile_time_arg_val(1);
    constexpr uint32_t S_GRP = get_compile_time_arg_val(2);
    constexpr uint32_t M_BLK = get_compile_time_arg_val(3);
    constexpr auto x_args = TensorAccessorArgs<4>();

    constexpr uint32_t CHUNKS = KT / KW;
    constexpr uint32_t X_CHUNK = M_BLK * KW;
    constexpr uint32_t cb_x = 0;

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t n_sb = get_arg_val<uint32_t>(a++);
    const uint32_t mt0 = get_arg_val<uint32_t>(a++);
    const uint32_t mt_valid = get_arg_val<uint32_t>(a++);
    const uint32_t phase = get_arg_val<uint32_t>(a++);

    const uint32_t tx = get_tile_size(cb_x);
    const auto x_acc = TensorAccessor(x_args, x_addr, tx);
    const uint32_t n_groups = (n_sb + S_GRP - 1) / S_GRP;
    const uint32_t m_off = phase % M_BLK;
    const uint32_t k_off = phase % KW;

    for (uint32_t g = 0; g < n_groups; ++g) {
        for (uint32_t c = 0; c < CHUNKS; ++c) {
            cb_reserve_back(cb_x, X_CHUNK);
            const uint32_t dst_base = get_write_ptr(cb_x);
            const uint32_t k0 = c * KW;
            for (uint32_t mi = 0; mi < M_BLK; ++mi) {
                uint32_t m = mi + m_off;
                if (m >= M_BLK) m -= M_BLK;
                const uint32_t row_t = mt0 + (m < mt_valid ? m : (mt_valid - 1));
                const uint32_t base = row_t * KT + k0;
                const uint32_t row_dst = dst_base + m * KW * tx;
                for (uint32_t ki = 0; ki < KW; ++ki) {
                    uint32_t k = ki + k_off;
                    if (k >= KW) k -= KW;
                    noc_async_read_page(base + k, x_acc, row_dst + k * tx);
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, X_CHUNK);
        }
    }
}
