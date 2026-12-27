// SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The prompt's causal conv1d (size 4) and SiLU over fused conv channels.
//
// Default mode (PCONV_FP32_ACC=0, PCONV_BIAS=0): matches upstream's _causal_conv1d_fir
// (tenstorrent/tt-metal v0.81.1, models/experimental/gated_attention_gated_deltanet/tt/
// ttnn_gated_deltanet.py, Apache-2.0) bit for bit in 16-bit Dst mode (no bias):
//   out = silu(addcmul(addcmul(addcmul(x(t-3)*w0, x(t-2), w1), x(t-1), w2), x(t), w3))
//
// FP32 accumulation mode (PCONV_FP32_ACC=1, optional PCONV_BIAS=1, for Mamba-2): matches
// gdn_conv_compute.cpp and gdn_verify_compute.cpp's fold_conv in fp32 Dst mode:
//   out = silu(((w3 * x(t) + w0 * x(t-3)) + w1 * x(t-2)) + w2 * x(t-1) [+ bias])
// Shifted copies x(t-3), x(t-2), x(t-1) come from exact 0/1 FPU matmuls
// L_s @ X(rt) + C_s @ X(rt-1) (or P_s @ state for rt=0), staged with x(t) into 4-tile bf16 cb_sh
// before the fp32 tap products and SFPU adds.
//
// Then the new conv state: rows 0..2 = x(T-3 .. T-1), by the selection matrices NS (host-made per T).
// Compile-time args: RT (row tiles), NS_PREV, NS_STATE (the new state needs tile RT - 2, the old
// state). Runtime args: the channel tiles on this core.

#ifndef PCONV_FP32_ACC
#define PCONV_FP32_ACC 0
#endif
#ifndef PCONV_BIAS
#define PCONV_BIAS 0
#endif

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "gdn_compat.h"
#include "api/compute/eltwise_binary_sfpu.h"
#if !PCONV_FP32_ACC
#include "api/compute/eltwise_unary/addcmul.h"
#endif

namespace {

constexpr uint32_t cb_x = 0;    // RT tiles a channel tile (double-buffered: 2 RT)
constexpr uint32_t cb_s = 1;    // the conv state's tile (zeros without a state)
constexpr uint32_t cb_w = 2;    // w0..w3 (and bias when PCONV_BIAS=1), each row-replicated
constexpr uint32_t cb_k = 3;    // the constant 0/1 tiles (KI below), pushed once
constexpr uint32_t cb_sh = 4;   // PCONV_FP32_ACC only: 4 bf16 tiles [x(t-3), x(t-2), x(t-1), x(t)]
constexpr uint32_t cb_out = 16;
constexpr uint32_t cb_ns = 17;  // the new state's tile
constexpr uint32_t NW = PCONV_BIAS ? 5 : 4;
// cb_k's tiles: L_s (row r <- row r - s), C_s (rows r < s <- the previous tile's row 32 + r - s), P_s (rows r < s <-
// the state's row 3 + r - s), s = 1, 2, 3 at index s - 1; then NS_LAST, NS_PREV, NS_STATE.
constexpr uint32_t KL = 0, KC = 3, KP = 6, KNL = 9, KNP = 10, KNS = 11;
constexpr uint32_t ONE_F32 = 0x3f800000u;  // addcmul's value: 1.0 (the stock op's default)

#if PCONV_FP32_ACC && PCONV_BIAS
ALWI void wait_sfpu() {
#ifdef TRISC_MATH
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_MATH, ckernel::p_stall::WAIT_SFPU);
#endif
}
#endif

}  // namespace

void kernel_main() {
    constexpr uint32_t RT = get_compile_time_arg_val(0);
#if !PCONV_FP32_ACC
    constexpr uint32_t NS_PREV = get_compile_time_arg_val(1);
    constexpr uint32_t NS_STATE = get_compile_time_arg_val(2);
#endif
    const uint32_t n = get_arg_val<uint32_t>(0);  // channel tiles on this core
    static_assert(RT >= 1, "pconv: at least one row tile");
    static_assert(!PCONV_BIAS || PCONV_FP32_ACC, "pconv: bias requires PCONV_FP32_ACC=1");
#if PCONV_FP32_ACC
    static_assert(DST_ACCUM_MODE, "pconv fp32_acc: fp32_dest_acc_en must be enabled");
#else
    static_assert(!DST_ACCUM_MODE, "pconv: Dst in 16-bit mode, as the stock ops (Dst 0-7 is one half of it)");
#endif

    compute_kernel_hw_startup(cb_x, cb_k, cb_out);  // Initialize srcA, srcB, and the packer.
    cb_wait_front(cb_k, PCONV_FP32_ACC ? 9 : 12);
    for (uint32_t i = 0; i < n; i++) {
        cb_wait_front(cb_s, 1);
        cb_wait_front(cb_w, NW);
        cb_wait_front(cb_x, RT);
        for (uint32_t rt = 0; rt < RT; rt++) {
            DeviceZoneScopedN("P-tile");
#if PCONV_FP32_ACC
            // Stage [x(t-3), x(t-2), x(t-1), x(t)] into 4-tile bf16 cb_sh in one acquire (4 fp32 Dst slots).
            cb_reserve_back(cb_sh, 4);
            pack_reconfig_data_format(cb_sh);
            reconfig_data_format(cb_x, cb_k);  // matmul: in0 (cb_k) -> srcB, in1 (cb_x) -> srcA
            gdn::mm_init(cb_k, cb_x, 0);
            tile_regs_acquire();
            for (uint32_t s = 3; s >= 1; s--) {
                const uint32_t d = 3 - s;  // Dst 0 = x(t-3), Dst 1 = x(t-2), Dst 2 = x(t-1)
                matmul_tiles(cb_k, cb_x, KL + s - 1, rt, d);
                if (rt == 0) {
                    matmul_tiles(cb_k, cb_s, KP + s - 1, 0, d);
                } else {
                    matmul_tiles(cb_k, cb_x, KC + s - 1, rt - 1, d);
                }
            }
            reconfig_data_format_srca(cb_x);
            gdn::copy_init(cb_x);
            copy_tile(cb_x, rt, 3);  // Dst 3 = x(t)
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sh);
            pack_tile(1, cb_sh);
            pack_tile(2, cb_sh);
            pack_tile(3, cb_sh);
            tile_regs_release();
            cb_push_back(cb_sh, 4);

            // Accumulate taps in fp32 Dst in gdn_conv / fold_conv order, then optional bias + SiLU.
            cb_wait_front(cb_sh, 4);
            cb_reserve_back(cb_out, 1);
            pack_reconfig_data_format(cb_out);
            reconfig_data_format(cb_w, cb_sh);
            gdn::mul_init(cb_w, cb_sh);
            tile_regs_acquire();
            mul_tiles(cb_w, cb_sh, 3, 3, 0);  // Dst 0 = w3 * x(t)
            mul_tiles(cb_w, cb_sh, 0, 0, 1);  // Dst 1 = w0 * x(t-3)
            mul_tiles(cb_w, cb_sh, 1, 1, 2);  // Dst 2 = w1 * x(t-2)
            mul_tiles(cb_w, cb_sh, 2, 2, 3);  // Dst 3 = w2 * x(t-1)
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            add_binary_tile(0, 2, 0);
            add_binary_tile(0, 3, 0);
#if PCONV_BIAS
            wait_sfpu();
            reconfig_data_format_srca(cb_w);
            gdn::copy_init(cb_w);
            copy_tile(cb_w, 4, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
#endif
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
            gdn::pop(cb_sh, 4);
#else
            cb_reserve_back(cb_out, 1);
            tile_regs_acquire();
            // x(t-3), x(t-2), x(t-1) into Dst 0, 2, 4 (zeroed by tile_regs_release): the matmul accumulates
            reconfig_data_format(cb_x, cb_k);  // matmul: in0 (the 0/1 tile) -> srcB, in1 (x) -> srcA
            gdn::mm_init(cb_k, cb_x, 0);
            for (uint32_t s = 3; s >= 1; s--) {
                const uint32_t d = 2 * (3 - s);
                matmul_tiles(cb_k, cb_x, KL + s - 1, rt, d);
                if (rt == 0) {
                    matmul_tiles(cb_k, cb_s, KP + s - 1, 0, d);
                } else {
                    matmul_tiles(cb_k, cb_x, KC + s - 1, rt - 1, d);
                }
            }
            // the taps into Dst 1, 3, 5, 7 and x(t) into Dst 6
            gdn::copy_init(cb_w);
            copy_tile(cb_w, 0, 1);
            copy_tile(cb_w, 1, 3);
            copy_tile(cb_w, 2, 5);
            copy_tile(cb_w, 3, 7);
            gdn::copy_init(cb_x);
            copy_tile(cb_x, rt, 6);
            // the stock ops' SFPU steps, in their order and operand order
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            addcmul_tile_init();
            addcmul_tile<DataFormat::Float16_b>(0, 2, 3, 0, ONE_F32);
            addcmul_tile<DataFormat::Float16_b>(0, 4, 5, 0, ONE_F32);
            addcmul_tile<DataFormat::Float16_b>(0, 6, 7, 0, ONE_F32);
            silu_tile_init();
            silu_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 1);
#endif
        }
#if !PCONV_FP32_ACC
        {
            DeviceZoneScopedN("P-state");  // rows 0..2 = x(T-3 .. T-1)
            cb_reserve_back(cb_ns, 1);
            pack_reconfig_data_format(cb_ns);
            reconfig_data_format(cb_x, cb_k);
            gdn::mm_init(cb_k, cb_x, 0);
            tile_regs_acquire();
            matmul_tiles(cb_k, cb_x, KNL, RT - 1, 0);
            if constexpr (NS_PREV) {
                matmul_tiles(cb_k, cb_x, KNP, RT - 2, 0);
            }
            if constexpr (NS_STATE) {
                matmul_tiles(cb_k, cb_s, KNS, 0, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_ns);
            tile_regs_release();
            cb_push_back(cb_ns, 1);
        }
#endif
        gdn::pop(cb_x, RT);
        gdn::pop(cb_s, 1);
        gdn::pop(cb_w, NW);
    }
}
