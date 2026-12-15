// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// flung_kv_write_writer.cpp: writes active-block [B, H, sq, D] bfloat16 TILE K and V tiles into rows
// [past_len : past_len + sq] of persistent [B, H, sk, D] buffers without modifying committed prefix rows.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace fkv {
constexpr uint32_t cb_kv = 0;
constexpr uint32_t CHUNK = 4;
}  // namespace fkv

void kernel_main() {
    constexpr uint32_t QT = get_compile_time_arg_val(0);
    constexpr uint32_t DT = get_compile_time_arg_val(1);
    constexpr uint32_t KT = get_compile_time_arg_val(2);
    constexpr auto kw_args = TensorAccessorArgs<3>();
    constexpr auto vw_args = TensorAccessorArgs<kw_args.next_compile_time_args_offset()>();

    const uint32_t kw_addr = get_arg_val<uint32_t>(0);
    const uint32_t vw_addr = get_arg_val<uint32_t>(1);
    const uint32_t t_start = get_arg_val<uint32_t>(2);
    const uint32_t t_count = get_arg_val<uint32_t>(3);
    const uint32_t past_tiles = get_arg_val<uint32_t>(4);

    const uint32_t tb = get_tile_size(fkv::cb_kv);
    const auto kwa = TensorAccessor(kw_args, kw_addr, tb);
    const auto vwa = TensorAccessor(vw_args, vw_addr, tb);
    constexpr uint32_t SRC_PER_HEAD = QT * DT;
    constexpr uint32_t DST_PER_HEAD = KT * DT;

    auto map_dst = [&](uint32_t src_idx) -> uint32_t {
        const uint32_t h = src_idx / SRC_PER_HEAD;
        const uint32_t rem = src_idx - h * SRC_PER_HEAD;
        const uint32_t tr = rem / DT;
        const uint32_t tc = rem - tr * DT;
        return h * DST_PER_HEAD + (past_tiles + tr) * DT + tc;
    };

    for (uint32_t done = 0; done < t_count;) {
        const uint32_t n = (t_count - done < fkv::CHUNK) ? (t_count - done) : fkv::CHUNK;
        cb_wait_front(fkv::cb_kv, n);
        uint32_t l1 = get_read_ptr(fkv::cb_kv);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write(l1, kwa.get_noc_addr(map_dst(t_start + done + k)), tb);
            l1 += tb;
        }
        noc_async_write_barrier();
        cb_pop_front(fkv::cb_kv, n);
        done += n;
    }

    for (uint32_t done = 0; done < t_count;) {
        const uint32_t n = (t_count - done < fkv::CHUNK) ? (t_count - done) : fkv::CHUNK;
        cb_wait_front(fkv::cb_kv, n);
        uint32_t l1 = get_read_ptr(fkv::cb_kv);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_write(l1, vwa.get_noc_addr(map_dst(t_start + done + k)), tb);
            l1 += tb;
        }
        noc_async_write_barrier();
        cb_pop_front(fkv::cb_kv, n);
        done += n;
    }
}
