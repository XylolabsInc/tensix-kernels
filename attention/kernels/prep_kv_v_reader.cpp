// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// V reader of attention/prep_kv.py: gathers one value head into row h of cb_x, pushes to
// BFP8 pack compute immediately, then fetches page_table and target BFP8 paged-cache tiles.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace apkv {

constexpr uint32_t cb_x = 0, cb_pos = 11, cb_pt = 12, cb_cache = 13, cb_meta = 14;

inline void noc_zero(uint32_t dst, uint32_t nbytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < nbytes; off += MEM_ZEROS_SIZE) {
        const uint32_t len = (nbytes - off < MEM_ZEROS_SIZE) ? (nbytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, len);
    }
}

}  // namespace apkv

void kernel_main() {
    constexpr uint32_t V_SRC0 = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr uint32_t BS = get_compile_time_arg_val(2);
    constexpr uint32_t NH = get_compile_time_arg_val(3);
    constexpr auto s_args = TensorAccessorArgs<4>();
    constexpr auto ca_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<ca_args.next_compile_time_args_offset()>();
    constexpr auto t_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    uint32_t i = 0;
    const uint32_t s_addr = get_arg_val<uint32_t>(i++);
    const uint32_t cache_addr = get_arg_val<uint32_t>(i++);
    const uint32_t pos_addr = get_arg_val<uint32_t>(i++);
    const uint32_t pt_addr = get_arg_val<uint32_t>(i++);
    const uint32_t pt_bytes = get_arg_val<uint32_t>(i++);
    const uint32_t h = get_arg_val<uint32_t>(i++);
    const uint32_t blocks = get_arg_val<uint32_t>(i++);

    const uint32_t tb = get_tile_size(apkv::cb_x);
    const uint32_t cbytes = get_tile_size(apkv::cb_cache);
    const auto sa = TensorAccessor(s_args, s_addr, tb);
    const auto cache_a = TensorAccessor(ca_args, cache_addr, cbytes);
    const auto pa = TensorAccessor(p_args, pos_addr, 64);

    cb_reserve_back(apkv::cb_x, DT);
    const uint32_t lx = get_write_ptr(apkv::cb_x);
    apkv::noc_zero(lx, DT * tb);
    const uint32_t pl = get_write_ptr(apkv::cb_pos);
    noc_async_read_page(0, pa, pl);
    noc_async_read_barrier();

    const uint32_t dst_off = ((h >> 4) << 1) * 512 + (h & 15) * 32;
    for (uint32_t t = 0; t < DT; ++t) {
        const uint32_t page = V_SRC0 + h * DT + t;
        noc_async_read(sa.get_noc_addr(page, 0), lx + t * tb + dst_off, 32);
        noc_async_read(sa.get_noc_addr(page, 512), lx + t * tb + dst_off + 512, 32);
    }
    noc_async_read_barrier();
    cb_push_back(apkv::cb_x, DT);

    const uint32_t pos = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pl);
    cb_reserve_back(apkv::cb_meta, 1);
    volatile tt_l1_ptr uint32_t* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(apkv::cb_meta));
    cb_reserve_back(apkv::cb_cache, DT);
    uint32_t block = blocks;
    if ((pos & 0x80000000u) == 0 && pos / BS < pt_bytes / sizeof(uint32_t)) {
        const auto ta = TensorAccessor(t_args, pt_addr, pt_bytes);
        const uint32_t tl = get_write_ptr(apkv::cb_pt);
        noc_async_read_page(0, ta, tl);
        noc_async_read_barrier();
        block = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tl)[pos / BS];
    }
    if (block >= blocks) {
        meta[0] = 1;
        meta[1] = 0;
        meta[2] = 0;
    } else {
        const uint32_t inpos = pos % BS;
        const uint32_t page = ((block * NH + h) * (BS / 32) + (inpos >> 5)) * DT;
        const uint32_t lca = get_write_ptr(apkv::cb_cache);
        for (uint32_t t = 0; t < DT; ++t) {
            noc_async_read_page(page + t, cache_a, lca + t * cbytes);
        }
        noc_async_read_barrier();
        meta[0] = 0;
        meta[1] = inpos & 31;
        meta[2] = page;
    }
    cb_push_back(apkv::cb_cache, DT);
    TK_CB_STORE_DONE(meta + 2u);
    cb_push_back(apkv::cb_meta, 1);
}
