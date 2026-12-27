// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// flung_mod_split6_reader.cpp: direct ROW_MAJOR modulation LUT -> 6x [1, 1, 1, D] bfloat16 TILE unpacker.
//
// Reads a uint32 step index from step_idx[0], fetches assigned contiguous 64-byte tile slices from rows
// step_idx * 6 + vec_idx of mod_lut_rm [S * 6, D] (bfloat16 ROW_MAJOR), packs each 32-element slice into
// Face 0 row 0 (bytes [0..31]) and Face 1 row 0 (bytes [512..543]) of zeroed 32x32 bfloat16 tiles, and
// writes directly to the 6 pre-allocated output tensors in place.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace flmod {
constexpr uint32_t cb_step = 0;
constexpr uint32_t cb_row = 1;
constexpr uint32_t cb_tile = 2;
constexpr uint32_t BF_TILE = 2048;
constexpr uint32_t NBUF = 4;

inline void noc_zero(uint32_t dst, uint32_t nbytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t off = 0; off < nbytes; off += MEM_ZEROS_SIZE) {
        const uint32_t len = (nbytes - off < MEM_ZEROS_SIZE) ? (nbytes - off) : MEM_ZEROS_SIZE;
        noc_async_read(z, dst + off, len);
    }
}
}  // namespace flmod

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t ROW_BYTES = NT * 64u;
    constexpr auto step_args = TensorAccessorArgs<1>();
    constexpr auto lut_args = TensorAccessorArgs<step_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<lut_args.next_compile_time_args_offset()>();

    const uint32_t step_addr = get_arg_val<uint32_t>(0);
    const uint32_t lut_addr = get_arg_val<uint32_t>(1);
    const uint32_t v_start = get_arg_val<uint32_t>(8);
    const uint32_t v_count = get_arg_val<uint32_t>(9);
    const uint32_t t_start = get_arg_val<uint32_t>(10);
    const uint32_t t_count = get_arg_val<uint32_t>(11);

    const auto step_a = TensorAccessor(step_args, step_addr, 4);
    const auto lut_a = TensorAccessor(lut_args, lut_addr, ROW_BYTES);

    const uint32_t l_step = get_write_ptr(flmod::cb_step);
    const uint32_t l_row = get_write_ptr(flmod::cb_row);
    const uint32_t l_tiles = get_write_ptr(flmod::cb_tile);

    noc_async_read(step_a.get_noc_addr(0), l_step, 4);
    flmod::noc_zero(l_tiles, flmod::NBUF * flmod::BF_TILE);
    noc_async_read_barrier();

    const uint32_t step_idx = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l_step);
    const uint32_t byte_off = t_start * 64u;
    const uint32_t byte_len = t_count * 64u;
    const volatile tt_l1_ptr uint32_t* src32 = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(l_row);

    for (uint32_t dv = 0; dv < v_count; ++dv) {
        const uint32_t vec_idx = v_start + dv;
        const uint32_t out_addr = get_arg_val<uint32_t>(2 + vec_idx);
        const auto out_a = TensorAccessor(out_args, out_addr, flmod::BF_TILE);
        const uint32_t lut_page = step_idx * 6u + vec_idx;

        noc_async_read(lut_a.get_noc_addr(lut_page, byte_off), l_row, byte_len);
        noc_async_read_barrier();

        for (uint32_t k = 0; k < t_count; ++k) {
            const uint32_t slot = k & (flmod::NBUF - 1u);
            if (k >= flmod::NBUF && slot == 0) {
                noc_async_write_barrier();
            }
            const uint32_t dst_base = l_tiles + slot * flmod::BF_TILE;
            volatile tt_l1_ptr uint32_t* f0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base);
            volatile tt_l1_ptr uint32_t* f1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_base + 512u);
            const uint32_t s0 = k * 16u;
            for (uint32_t w = 0; w < 8u; ++w) {
                f0[w] = src32[s0 + w];
                f1[w] = src32[s0 + 8u + w];
            }
            tk::store_done(f1 + 7);
            noc_async_write(dst_base, out_a.get_noc_addr(t_start + k), flmod::BF_TILE);
        }
        noc_async_write_barrier();
    }
}
