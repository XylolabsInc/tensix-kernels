// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "api/dataflow/dataflow_api.h"

#include "batch_prep_buffers.h"

constexpr uint32_t face_bytes = 512, face_row_bytes = 32;
constexpr uint32_t nt = get_compile_time_arg_val(0);
constexpr uint32_t users = get_compile_time_arg_val(1);
constexpr uint32_t heads = get_compile_time_arg_val(2);
constexpr uint32_t kv_heads = get_compile_time_arg_val(3);
constexpr uint32_t stride = get_compile_time_arg_val(4);
constexpr uint32_t blocks = get_compile_time_arg_val(5);
constexpr uint32_t total_blocks = get_compile_time_arg_val(6);

FORCE_INLINE uint32_t row_offset(uint32_t row) {
    return (row / 16) * 2 * face_bytes + (row % 16) * face_row_bytes;
}

template <typename Acc>
FORCE_INLINE void write_row(const Acc& dst, uint32_t page, uint32_t from, uint32_t off) {
    noc_async_write(from, dst.get_noc_addr(page, off), face_row_bytes);
    noc_async_write(from + face_bytes, dst.get_noc_addr(page, off + face_bytes), face_row_bytes);
}

template <typename Pos, typename Table>
void read_pages(const Pos& pos, const Table& table, uint32_t scratch, uint32_t* page, uint32_t* offset) {
    const uint64_t pos_src = pos.get_noc_addr(0);
    const uint32_t pos_dst = scratch + ((static_cast<uint32_t>(pos_src) - scratch) & 63);
    noc_async_read(pos_src, pos_dst, users * sizeof(int32_t));
    noc_async_read_barrier();
    invalidate_l1_cache();

    uint32_t entry[users] = {};
    auto* p = reinterpret_cast<volatile tt_l1_ptr int32_t*>(pos_dst);
    for (uint32_t u = 0; u < users; ++u) {
        const int32_t current = p[u];
        const uint32_t block = static_cast<uint32_t>(current) / 32;
        offset[u] = row_offset(static_cast<uint32_t>(current) % 32);
        if (current >= 0 && block < blocks) {
            const uint64_t src = table.get_noc_addr(u, block * sizeof(int32_t));
            // Positions use up to 128 bytes plus their alignment offset.
            const uint32_t band = scratch + 192 + u * 64;
            entry[u] = band + ((static_cast<uint32_t>(src) - band) & 63);
            noc_async_read(src, entry[u], sizeof(int32_t));
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t u = 0; u < users; ++u) {
        page[u] = entry[u] ? *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(entry[u]) : total_blocks;
    }
}

template <typename Acc>
void write_cache(const Acc& dst, uint32_t cb, uint32_t head, const uint32_t* page, const uint32_t* offset) {
    cb_wait_front(cb, nt);
    const uint32_t base = get_read_ptr(cb);
    for (uint32_t u = 0; u < users; ++u) {
        if (page[u] < total_blocks) {
            const uint32_t first_tile = (page[u] * kv_heads + head) * nt;
            for (uint32_t t = 0; t < nt; ++t) {
                write_row(dst, first_tile + t, base + t * tile_bytes + row_offset(u), offset[u]);
            }
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb, nt);
}

template <typename Acc>
void write_query(const Acc& q, uint32_t head, uint32_t scratch) {
    constexpr uint32_t head_tiles = (heads + 31) / 32;
    constexpr uint32_t tail = heads % 32;
    if (tail && head == heads - 1) {
        // Only write padding here. The other head workers own disjoint active rows.
        for (uint32_t b = 0; b < tile_bytes; b += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), scratch + b, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        for (uint32_t h = tail; h < 32; h = h < 16 ? 16 : 32) {
            const uint32_t end = h < 16 ? 16 : 32;
            const uint32_t len = (end - h) * face_row_bytes;
            const uint32_t off = row_offset(h);
            for (uint32_t u = 0; u < users; ++u) {
                const uint32_t base = (u * head_tiles + heads / 32) * nt;
                for (uint32_t t = 0; t < nt; ++t) {
                    noc_async_write(scratch, q.get_noc_addr(base + t, off), len);
                    noc_async_write(scratch, q.get_noc_addr(base + t, off + face_bytes), len);
                }
            }
        }
    }
    cb_wait_front(cb_out, nt);
    const uint32_t output = get_read_ptr(cb_out);
    for (uint32_t u = 0; u < users; ++u) {
        const uint32_t base = (u * head_tiles + head / 32) * nt;
        for (uint32_t t = 0; t < nt; ++t) {
            write_row(q, base + t, output + t * tile_bytes + row_offset(u), row_offset(head % 32));
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, nt);
}

void kernel_main() {
    constexpr auto q_args = TensorAccessorArgs<7>();
    constexpr auto k_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();
    constexpr auto v_args = TensorAccessorArgs<k_args.next_compile_time_args_offset()>();
    constexpr auto p_args = TensorAccessorArgs<v_args.next_compile_time_args_offset()>();
    constexpr auto pt_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    const auto k = TensorAccessor(k_args, get_common_arg_val<uint32_t>(1), tile_bytes);
    const auto v = TensorAccessor(v_args, get_common_arg_val<uint32_t>(2), tile_bytes);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);
    const uint32_t scratch = get_write_ptr(cb_scratch);

    uint32_t page[users], offset[users];
    if (first + (count - 1) * stride >= heads) {
        const auto pos = TensorAccessor(p_args, get_common_arg_val<uint32_t>(3));
        const auto table = TensorAccessor(pt_args, get_common_arg_val<uint32_t>(4));
        read_pages(pos, table, scratch, page, offset);
    }
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t head = first + i * stride;
        if (head < heads) {
            write_query(q, head, scratch);
        } else {
            write_cache(v, cb_v, head - heads, page, offset);
            write_cache(k, cb_out, head - heads, page, offset);
        }
    }
}
