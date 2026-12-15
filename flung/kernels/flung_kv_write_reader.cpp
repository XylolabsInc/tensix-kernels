// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// flung_kv_write_reader.cpp: streams active-block [B, H, sq, D] bfloat16 TILE K and V tiles into CB 0.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace fkv {
constexpr uint32_t cb_kv = 0;
constexpr uint32_t CHUNK = 4;
}  // namespace fkv

void kernel_main() {
    constexpr auto kr_args = TensorAccessorArgs<0>();
    constexpr auto v_args = TensorAccessorArgs<kr_args.next_compile_time_args_offset()>();

    const uint32_t kr_addr = get_arg_val<uint32_t>(0);
    const uint32_t v_addr = get_arg_val<uint32_t>(1);
    const uint32_t t_start = get_arg_val<uint32_t>(2);
    const uint32_t t_count = get_arg_val<uint32_t>(3);

    const uint32_t tb = get_tile_size(fkv::cb_kv);
    const auto kra = TensorAccessor(kr_args, kr_addr, tb);
    const auto va = TensorAccessor(v_args, v_addr, tb);

    for (uint32_t done = 0; done < t_count;) {
        const uint32_t n = (t_count - done < fkv::CHUNK) ? (t_count - done) : fkv::CHUNK;
        cb_reserve_back(fkv::cb_kv, n);
        uint32_t l1 = get_write_ptr(fkv::cb_kv);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read(kra.get_noc_addr(t_start + done + k), l1, tb);
            l1 += tb;
        }
        noc_async_read_barrier();
        cb_push_back(fkv::cb_kv, n);
        done += n;
    }

    for (uint32_t done = 0; done < t_count;) {
        const uint32_t n = (t_count - done < fkv::CHUNK) ? (t_count - done) : fkv::CHUNK;
        cb_reserve_back(fkv::cb_kv, n);
        uint32_t l1 = get_write_ptr(fkv::cb_kv);
        for (uint32_t k = 0; k < n; ++k) {
            noc_async_read(va.get_noc_addr(t_start + done + k), l1, tb);
            l1 += tb;
        }
        noc_async_read_barrier();
        cb_push_back(fkv::cb_kv, n);
        done += n;
    }
}
