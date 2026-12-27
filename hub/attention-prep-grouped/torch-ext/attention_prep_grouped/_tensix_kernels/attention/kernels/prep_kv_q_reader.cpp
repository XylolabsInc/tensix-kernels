// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// Q reader of attention/prep_kv.py: gathers HEADS query heads from fused qkv_raw (or qg) into
// rows 0..HEADS-1 of cb_x (DT bf16 tiles) alongside q_norm weight, cos, sin, and a ones tile.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace apkv {

constexpr uint32_t cb_x = 0, cb_one = 1, cb_w = 2, cb_cos = 3, cb_sin = 4;

inline void noc_zero(uint32_t dst, uint32_t nbytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < nbytes; off += MEM_ZEROS_SIZE) {
        const uint32_t len = (nbytes - off < MEM_ZEROS_SIZE) ? (nbytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, len);
    }
}

}  // namespace apkv

void kernel_main() {
    constexpr uint32_t Q_PER = get_compile_time_arg_val(0);
    constexpr uint32_t Q_SRC0 = get_compile_time_arg_val(1);
    constexpr uint32_t DT = get_compile_time_arg_val(2);
    constexpr uint32_t RT = get_compile_time_arg_val(3);
    constexpr uint32_t HEADS = get_compile_time_arg_val(4);
    constexpr auto s_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto n_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t s_addr = get_arg_val<uint32_t>(i++);
    const uint32_t w_addr = get_arg_val<uint32_t>(i++);
    const uint32_t cos_addr = get_arg_val<uint32_t>(i++);
    const uint32_t sin_addr = get_arg_val<uint32_t>(i++);

    const uint32_t tb = get_tile_size(apkv::cb_x);
    const auto sa = TensorAccessor(s_args, s_addr, tb);
    const auto wa = TensorAccessor(w_args, w_addr, tb);
    const auto ca = TensorAccessor(c_args, cos_addr, tb);
    const auto na = TensorAccessor(n_args, sin_addr, tb);

    cb_reserve_back(apkv::cb_w, DT);
    cb_reserve_back(apkv::cb_cos, RT);
    cb_reserve_back(apkv::cb_sin, RT);
    cb_reserve_back(apkv::cb_x, DT);

    const uint32_t lw = get_write_ptr(apkv::cb_w);
    const uint32_t lc = get_write_ptr(apkv::cb_cos);
    const uint32_t ln = get_write_ptr(apkv::cb_sin);
    const uint32_t lx = get_write_ptr(apkv::cb_x);

    apkv::noc_zero(lx, DT * tb);

    cb_reserve_back(apkv::cb_one, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(apkv::cb_one));
        for (uint32_t q = 0; q < tb / 4; ++q) {
            p[q] = 0x3F803F80u;
        }
    }
    TK_CB_STORE_DONE(get_write_ptr(apkv::cb_one) + tb - 4u);
    cb_push_back(apkv::cb_one, 1);
    noc_async_read_barrier();

    auto read_row0 = [&](uint32_t page, const auto& acc, uint32_t dst) {
        noc_async_read(acc.get_noc_addr(page, 0), dst, 64);
        noc_async_read(acc.get_noc_addr(page, 512), dst + 512, 64);
    };
    for (uint32_t t = 0; t < DT; ++t) {
        read_row0(t, wa, lw + t * tb);
    }
    for (uint32_t t = 0; t < RT; ++t) {
        read_row0(t, ca, lc + t * tb);
        read_row0(t, na, ln + t * tb);
    }
    for (uint32_t h = 0; h < HEADS; ++h) {
        const uint32_t dst_off = ((h >> 4) << 1) * 512 + (h & 15) * 32;
        for (uint32_t t = 0; t < DT; ++t) {
            const uint32_t page = Q_SRC0 + h * Q_PER + t;
            noc_async_read(sa.get_noc_addr(page, 0), lx + t * tb + dst_off, 32);
            noc_async_read(sa.get_noc_addr(page, 512), lx + t * tb + dst_off + 512, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(apkv::cb_w, DT);
    cb_push_back(apkv::cb_cos, RT);
    cb_push_back(apkv::cb_sin, RT);
    cb_push_back(apkv::cb_x, DT);
}
