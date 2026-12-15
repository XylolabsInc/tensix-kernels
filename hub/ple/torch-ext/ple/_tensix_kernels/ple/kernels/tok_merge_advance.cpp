// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// tok_merge_advance.cpp: single-core multi-shard pick merge and optional token-ring advance on CoreCoord(0, 0).
// Reads gathered pick row 0 ([1, 1, 32, 32 * N_SHARDS] uint32 RM DRAM) where shard r holds
// [tok, best_cand, valid_count, order_key] at uint32 offsets 32*r + {0, 1, 2, 3}.
// Selects the global winner matching head_pick.merge_shard_picks (highest order_key, lowest global id on ties),
// writes [win_tok, win_cand, total_cnt, win_key] to out row 0, and when ADVANCE != 0 and 0 <= pos[0] < limit,
// writes win_tok to tok[0] and hist[(p + 1) % ROWS] and writes p + 1 to pos[0] and pos_u[0].

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t ROWS = get_compile_time_arg_val(0);
    constexpr uint32_t N_SHARDS = get_compile_time_arg_val(1);
    constexpr uint32_t SHARD_VOCAB = get_compile_time_arg_val(2);
    constexpr bool ADVANCE = get_compile_time_arg_val(3) != 0;
    constexpr auto pos_args = TensorAccessorArgs<4>();
    constexpr auto posu_args = TensorAccessorArgs<pos_args.next_compile_time_args_offset()>();
    constexpr auto tok_args = TensorAccessorArgs<posu_args.next_compile_time_args_offset()>();
    constexpr auto hist_args = TensorAccessorArgs<tok_args.next_compile_time_args_offset()>();
    constexpr auto pick_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<pick_args.next_compile_time_args_offset()>();

    constexpr uint32_t HIST_LOGICAL_BYTES = 32u;
    constexpr uint32_t HIST_ALIGNED_PAGE =
        ((HIST_LOGICAL_BYTES + DRAM_ALIGNMENT - 1u) / DRAM_ALIGNMENT) * DRAM_ALIGNMENT;
    constexpr uint32_t PICK_ROW_BYTES = 128u * N_SHARDS;

    uint32_t a = 0;
    const uint32_t pos_addr = get_arg_val<uint32_t>(a++);
    const uint32_t posu_addr = get_arg_val<uint32_t>(a++);
    const uint32_t tok_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hist_addr = get_arg_val<uint32_t>(a++);
    const uint32_t pick_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t limit = get_arg_val<uint32_t>(a++);

    const auto pos_acc = TensorAccessor(pos_args, pos_addr, 32u);
    const auto posu_acc = TensorAccessor(posu_args, posu_addr, 32u);
    const auto tok_acc = TensorAccessor(tok_args, tok_addr, 32u);
    const auto hist_acc = TensorAccessor(hist_args, hist_addr, HIST_ALIGNED_PAGE);
    const auto pick_acc = TensorAccessor(pick_args, pick_addr, PICK_ROW_BYTES);
    const auto out_acc = TensorAccessor(out_args, out_addr, 128u);

    constexpr uint32_t cb_pos = 0, cb_pick = 1, cb_out = 2;
    cb_reserve_back(cb_pos, 1);
    cb_reserve_back(cb_pick, 1);
    cb_reserve_back(cb_out, 3);
    const uint32_t pos_l1 = get_write_ptr(cb_pos);
    const uint32_t pick_l1 = get_write_ptr(cb_pick);
    const uint32_t out_p_l1 = get_write_ptr(cb_out);
    const uint32_t out_t_l1 = out_p_l1 + 64u;
    const uint32_t out_r_l1 = out_p_l1 + 128u;

    if constexpr (ADVANCE) {
        noc_async_read(pos_acc.get_noc_addr(0), pos_l1, 32u);
    }
    noc_async_read(pick_acc.get_noc_addr(0), pick_l1, PICK_ROW_BYTES);
    noc_async_read_barrier();
    invalidate_l1_cache();

    const volatile tt_l1_ptr uint32_t* pk = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pick_l1);
    uint32_t best_key = 0u;
    uint32_t best_gid = 0u;
    uint32_t best_cand = 0xFFFFFFFFu;
    uint32_t total_cnt = 0u;
    bool any_valid = false;
    for (uint32_t r = 0; r < N_SHARDS; ++r) {
        const uint32_t base = r * 32u;
        const uint32_t tok_s = pk[base + 0u];
        const uint32_t cand_s = pk[base + 1u];
        const uint32_t cnt_s = pk[base + 2u];
        const uint32_t key_s = pk[base + 3u];
        total_cnt += cnt_s;
        if (cnt_s == 0u) {
            continue;
        }
        const uint32_t gid = r * SHARD_VOCAB + tok_s;
        const uint32_t cid = r * SHARD_VOCAB + cand_s;
        if (!any_valid || key_s > best_key || (key_s == best_key && gid < best_gid)) {
            best_key = key_s;
            best_gid = gid;
            best_cand = cid;
            any_valid = true;
        }
    }
    const uint32_t win_tok = any_valid ? best_gid : 0u;
    const uint32_t win_cand = any_valid ? best_cand : 0xFFFFFFFFu;
    const uint32_t win_key = any_valid ? best_key : 0u;

    volatile tt_l1_ptr uint32_t* or_ = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_r_l1);
    for (uint32_t w = 0; w < 8; ++w) {
        or_[w] = 0u;
    }
    or_[0] = win_tok;
    or_[1] = win_cand;
    or_[2] = total_cnt;
    or_[3] = win_key;

    if constexpr (ADVANCE) {
        const uint32_t p = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pos_l1)[0];
        if ((p & 0x80000000u) == 0u && p < limit) {
            const uint32_t next_p = p + 1u;
            const uint32_t slot = next_p % ROWS;
            volatile tt_l1_ptr uint32_t* op = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_p_l1);
            volatile tt_l1_ptr uint32_t* ot = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_t_l1);
            for (uint32_t w = 0; w < 8; ++w) {
                op[w] = 0u;
                ot[w] = 0u;
            }
            op[0] = next_p;
            ot[0] = win_tok;
            asm volatile("fence" ::: "memory");
            noc_async_write(out_r_l1, out_acc.get_noc_addr(0), 32u);
            noc_async_write(out_t_l1, tok_acc.get_noc_addr(0), 32u);
            noc_async_write(out_t_l1, hist_acc.get_noc_addr(slot), HIST_LOGICAL_BYTES);
            noc_async_write(out_p_l1, pos_acc.get_noc_addr(0), 32u);
            noc_async_write(out_p_l1, posu_acc.get_noc_addr(0), 32u);
            noc_async_write_barrier();
            return;
        }
    }
    asm volatile("fence" ::: "memory");
    noc_async_write(out_r_l1, out_acc.get_noc_addr(0), 32u);
    noc_async_write_barrier();
}
