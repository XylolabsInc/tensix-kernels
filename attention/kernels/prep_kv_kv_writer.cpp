// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// KV writer of attention/prep_kv.py: patches row (pos % 32) mantissas and shared exponent byte
// from BFP8 cb_b8 into the fetched cache tiles in cb_cache, then writes the patched tiles back
// to cache_k or cache_v.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

void kernel_main() {
    constexpr uint32_t cb_cache = 13, cb_meta = 14, cb_b8 = 17;
    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr auto c_args = TensorAccessorArgs<1>();

    uint32_t i = 0;
    const uint32_t cache_addr = get_arg_val<uint32_t>(i++);
    const uint32_t h = get_arg_val<uint32_t>(i++);
    const uint32_t cbytes = get_tile_size(cb_cache);
    const auto ca = TensorAccessor(c_args, cache_addr, cbytes);

    cb_wait_front(cb_meta, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_meta));
    const uint32_t skip = meta[0];
    const uint32_t r = meta[1];
    const uint32_t page = meta[2];
    cb_wait_front(cb_cache, DT);
    cb_wait_front(cb_b8, DT);
    if (skip == 0) {
        const uint32_t lc = get_read_ptr(cb_cache);
        const uint32_t lb = get_read_ptr(cb_b8);
        const uint32_t fs = (h >> 4) << 1, hs = h & 15;
        const uint32_t fd = (r >> 4) << 1, rd = r & 15;
        for (uint32_t t = 0; t < DT; ++t) {
            const uint32_t src = lb + t * cbytes, dst = lc + t * cbytes;
            for (uint32_t c = 0; c < 2; ++c) {
                noc_async_read(
                    get_noc_addr(src + 64 + (fs + c) * 256 + hs * 16),
                    dst + 64 + (fd + c) * 256 + rd * 16,
                    16);
                const uint32_t sb = (fs + c) * 16 + hs, db = (fd + c) * 16 + rd;
                volatile tt_l1_ptr uint32_t* sw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src + (sb & ~3u));
                volatile tt_l1_ptr uint32_t* dw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst + (db & ~3u));
                const uint32_t e = (sw[0] >> ((sb & 3) * 8)) & 0xFFu;
                const uint32_t sh = (db & 3) * 8;
                dw[0] = (dw[0] & ~(0xFFu << sh)) | (e << sh);
            }
        }
        noc_async_read_barrier();
        if constexpr (DT > 0) {
            const uint32_t last_exp = ((fd + 1u) * 16u + rd) & ~3u;
            tk::store_done(lc + (DT - 1u) * cbytes + last_exp);
        }
        for (uint32_t t = 0; t < DT; ++t) {
            noc_async_write(lc + t * cbytes, ca.get_noc_addr(page + t), cbytes);
        }
        noc_async_write_barrier();
    }
    cb_pop_front(cb_b8, DT);
    cb_pop_front(cb_cache, DT);
    cb_pop_front(cb_meta, 1);
}
