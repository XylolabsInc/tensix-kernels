// SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Chunked Mamba-2 State-Space Duality (SSD) prefill compute kernel: runs all chunks for the
// heads assigned to this Tensix core, keeping the recurrent state S [N, P_pad] in L1 in fp32.
//
// Per chunk of C = 32 * Ct tokens (Kt = N / 32, Vt = ceil(P / 32)):
//   dt = max(softplus(dt_raw + dt_bias), DT_FLOOR) * valid     (column 0 of Ct fp32 tiles)
//   g  = a_neg * dt                                            (<= 0)
//   x_dt = x * dt                                              ([C, P_pad])
//   decay = tril @ g,  dexp = exp(decay)                       ([C, 1])
//   L_mask[i,j] = exp(sum(g[j+1:i+1])) for j <= i, else 0     ([C, C])
//   g_sum = ones @ g,  dfac = exp(strict_upper @ g)           ([C, 1])
//   M = (C @ B^T) * L_mask                                     ([C, C])
//   C_dec = C * dexp,  B_dec_t = (B * dfac)^T                  ([C, N], [N, C])
//   y = C_dec @ S_prev + M @ x_dt + D * x                      ([C, P_pad] -> out_dtype)
//   S_next = exp(g_sum) * S_prev + B_dec_t @ x_dt              ([N, P_pad], fp32 Dst when F32S=1)
//
// Compared to Gated DeltaNet (gdn_compute.cpp), Mamba-2 has no L2 norm, no Householder/WY
// triangular inverse, and no fused per-head RMSNorm (Mamba-2's gated RMSNorm groups span
// multiple heads). F32S=1 keeps the state carry in fp32 Dst using UnpackToDestFp32 on cb_S0
// and cb_sa with wait_sfpu() before the FPU matmul accumulation, avoiding TF32 decay drift.
//
// Compile-time args: Ct, Kt, Vt, SCR, DST (1, 2, or 4), F32S (0 or 1), DT_FLOOR (fp32 bits; 0 none),
// NH (maximum heads per core; unread, distinguishes program-cache runtime-arg lengths).
// Runtime args: nh, NC, then per head (a_neg, dt_bias, D) as fp32 bits.

// Built at O2: Os can break the LLK's immediate-operand assembly.
#pragma GCC optimize("O2")

#include <cstdint>
#include "gdn_compat.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/clamp.h"

namespace {

// CB plan (must match mamba2_scan.py). Reader produces 0-7; writer consumes 24-25.
constexpr uint32_t cb_C = 0, cb_B = 1, cb_x = 2, cb_dt_raw = 3, cb_valid = 4;
constexpr uint32_t cb_tril = 5, cb_ones = 6, cb_S0 = 7;
constexpr uint32_t cb_sa = 8;  // state carried between chunks (compute-only; UnpackToDestFp32 when F32S=1)
constexpr uint32_t cb_dt = 9, cb_g = 10;
constexpr uint32_t cb_decay = 11, cb_dexp = 12, cb_dfac = 13;
constexpr uint32_t cb_lmask = 14, cb_xdt = 15, cb_M = 16;
constexpr uint32_t cb_Cdec = 17, cb_Bdect = 18;
constexpr uint32_t cb_s1 = 19, cb_s2 = 20, cb_s3 = 21;
constexpr uint32_t cb_strict_lower = 22, cb_strict_upper = 23;
constexpr uint32_t cb_out = 24, cb_final = 25;

constexpr int ADD = 0, SUB = 1, MUL = 2;

constexpr uint32_t SCR = get_compile_time_arg_val(3);
constexpr uint32_t DST = get_compile_time_arg_val(4);
constexpr uint32_t F32S = get_compile_time_arg_val(5);
constexpr uint32_t DT_FLOOR = get_compile_time_arg_val(6);
static_assert(DST == 1 || DST == 2 || DST == 4, "mamba2_scan: DST must be 1, 2, or 4");
static_assert(F32S <= 1, "mamba2_scan: F32S must be 0 or 1");
constexpr uint32_t DST_F32 = 4;

ALWI void WAIT(uint32_t cb, uint32_t n) { cb_wait_front(cb, n); }
ALWI void POP(uint32_t cb, uint32_t n) { gdn::pop(cb, n); }

// Reset a scratch CB (SCR tiles) to base after consuming n tiles so multi-tile blocks never wrap.
ALWI void DONE(uint32_t cb, uint32_t n) {
    gdn::pop(cb, n);
    const uint32_t rest = (SCR - n % SCR) % SCR;
    if (rest) {
        cb_reserve_back(cb, rest);
        cb_push_back(cb, rest);
        cb_wait_front(cb, rest);
        gdn::pop(cb, rest);
    }
}

ALWI uint32_t group(uint32_t n, uint32_t t0) { return (n - t0 < DST) ? (n - t0) : DST; }

ALWI void pack_group(uint32_t m, uint32_t o) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t d = 0; d < m; d++) {
        pack_tile(d, o);
    }
    tile_regs_release();
}

// Wait for the SFPU before an FPU op reads/writes its Dst tiles.
ALWI void wait_sfpu() {
#ifdef TRISC_MATH
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG | ckernel::p_stall::STALL_MATH, ckernel::p_stall::WAIT_SFPU);
#endif
}

// o[Mt,Nt] = A[Mt,Kt] @ (tr ? B[Nt,Kt]^T : B[Kt,Nt]).
__attribute__((noinline)) void mm(
    uint32_t a, uint32_t b, uint32_t o, uint32_t Mt, uint32_t Kt, uint32_t Nt, bool tr) {
    const uint32_t n = Mt * Nt;
    cb_reserve_back(o, n);
    pack_reconfig_data_format(o);
    reconfig_data_format(b, a);  // matmul: in0 -> srcB, in1 -> srcA
    gdn::mm_init(a, b, tr ? 1 : 0);
    for (uint32_t t0 = 0; t0 < n; t0 += DST) {
        const uint32_t m = group(n, t0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            const uint32_t mi = (t0 + d) / Nt, ni = (t0 + d) % Nt;
            for (uint32_t ki = 0; ki < Kt; ki++) {
                const uint32_t bi = tr ? (ni * Kt + ki) : (ki * Nt + ni);
                matmul_tiles(a, b, mi * Kt + ki, bi, d);
            }
        }
        pack_group(m, o);
    }
    cb_push_back(o, n);
}

// o = A (op) B elementwise over n tiles.
__attribute__((noinline)) void ew(uint32_t a, uint32_t b, uint32_t o, uint32_t n, int op) {
    cb_reserve_back(o, n);
    pack_reconfig_data_format(o);
    reconfig_data_format(a, b);  // binary: a -> srcA, b -> srcB
    if (op == ADD) {
        gdn::add_init(a, b);
    } else if (op == SUB) {
        gdn::sub_init(a, b);
    } else {
        gdn::mul_init(a, b);
    }
    for (uint32_t t0 = 0; t0 < n; t0 += DST) {
        const uint32_t m = group(n, t0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            const uint32_t i = t0 + d;
            if (op == ADD) {
                add_tiles(a, b, i, i, d);
            } else if (op == SUB) {
                sub_tiles(a, b, i, i, d);
            } else {
                mul_tiles(a, b, i, i, d);
            }
        }
        pack_group(m, o);
    }
    cb_push_back(o, n);
}

// o = exp(in) over n tiles.
__attribute__((noinline)) void expc(uint32_t in, uint32_t o, uint32_t n) {
    cb_reserve_back(o, n);
    pack_reconfig_data_format(o);
    reconfig_data_format_srca(in);
    for (uint32_t t0 = 0; t0 < n; t0 += DST) {
        const uint32_t m = group(n, t0);
        gdn::copy_init(in);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            copy_tile(in, t0 + d, d);
        }
        exp_tile_init();
        for (uint32_t d = 0; d < m; d++) {
            exp_tile(d);
        }
        pack_group(m, o);
    }
    cb_push_back(o, n);
}

// o[Mt,Nt] = A[Mt,Nt] * col[Mt] (column 0 of each col tile broadcast across the row).
__attribute__((noinline)) void bcast_cols_mul(
    uint32_t a, uint32_t col, uint32_t o, uint32_t Mt, uint32_t Nt) {
    const uint32_t n = Mt * Nt;
    cb_reserve_back(o, n);
    pack_reconfig_data_format(o);
    reconfig_data_format(a, col);
    gdn::mul_bcast_cols_init(a, col);
    for (uint32_t t0 = 0; t0 < n; t0 += DST) {
        const uint32_t m = group(n, t0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            mul_tiles_bcast_cols(a, col, t0 + d, (t0 + d) / Nt, d);
        }
        pack_group(m, o);
    }
    cb_push_back(o, n);
}

// o = A * s[0,0] over n tiles (F32S=0 path).
__attribute__((noinline)) void bcast_scalar_mul(uint32_t a, uint32_t s, uint32_t o, uint32_t n) {
    cb_reserve_back(o, n);
    pack_reconfig_data_format(o);
    reconfig_data_format(a, s);
    gdn::mul_bcast_scalar_init(a, s);
    for (uint32_t t0 = 0; t0 < n; t0 += DST) {
        const uint32_t m = group(n, t0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            mul_tiles_bcast_scalar(a, s, t0 + d, 0, d);
        }
        pack_group(m, o);
    }
    cb_push_back(o, n);
}

// [Mt, Nt] block of `in` written as [Nt, Mt]: tile (ni, mi) of o is transpose(in[mi, ni]).
__attribute__((noinline)) void transpose_block(uint32_t in, uint32_t o, uint32_t Mt, uint32_t Nt) {
    const uint32_t n = Mt * Nt;
    cb_reserve_back(o, n);
    pack_reconfig_data_format(o);
    reconfig_data_format_srca(in);
    gdn::transpose_init(in);
    for (uint32_t t0 = 0; t0 < n; t0 += DST) {
        const uint32_t m = group(n, t0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            const uint32_t ni = (t0 + d) / Mt, mi = (t0 + d) % Mt;
            gdn::transpose_tile(in, mi * Nt + ni, d);
        }
        pack_group(m, o);
    }
    cb_push_back(o, n);
}

// o = raw * scale (fp32 scalar bits) over n tiles.
__attribute__((noinline)) void scale_copy(uint32_t raw, uint32_t o, uint32_t n, uint32_t scale) {
    cb_reserve_back(o, n);
    pack_reconfig_data_format(o);
    reconfig_data_format_srca(raw);
    for (uint32_t t0 = 0; t0 < n; t0 += DST) {
        const uint32_t m = group(n, t0);
        gdn::copy_init(raw);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            copy_tile(raw, t0 + d, d);
        }
        binop_with_scalar_tile_init();
        for (uint32_t d = 0; d < m; d++) {
            mul_unary_tile(d, scale);
        }
        pack_group(m, o);
    }
    cb_push_back(o, n);
}

// Copy n tiles from in to o (used to stage UnpackToDestFp32 state for FPU matmul reads and g_sum).
__attribute__((noinline)) void copy_tiles(uint32_t in, uint32_t o, uint32_t n) {
    cb_reserve_back(o, n);
    pack_reconfig_data_format(o);
    reconfig_data_format_srca(in);
    gdn::copy_init(in);
    for (uint32_t t0 = 0; t0 < n; t0 += DST) {
        const uint32_t m = group(n, t0);
        tile_regs_acquire();
        for (uint32_t d = 0; d < m; d++) {
            copy_tile(in, t0 + d, d);
        }
        pack_group(m, o);
    }
    cb_push_back(o, n);
}

// Compute dt = max(softplus(dt_raw + dt_bias), DT_FLOOR) * valid into cb_dt, then g = a_neg * dt into cb_g.
__attribute__((noinline)) void raw_gates(uint32_t Ct, uint32_t a_neg, uint32_t dt_bias) {
    constexpr uint32_t ONE = 0x3f800000u, THRESHOLD = 0x41a00000u;  // 1.0, 20.0 (torch's softplus)
    cb_reserve_back(cb_dt, Ct);
    pack_reconfig_data_format(cb_dt);
    for (uint32_t i = 0; i < Ct; i++) {
        reconfig_data_format_srca(cb_dt_raw);
        gdn::copy_init(cb_dt_raw);
        tile_regs_acquire();
        copy_tile(cb_dt_raw, i, 0);
        binop_with_scalar_tile_init();
        add_unary_tile(0, dt_bias);
        softplus_tile_init();
        softplus_tile(0, ONE, ONE, THRESHOLD);
        if constexpr (DT_FLOOR != 0) {
            clamp_tile_init();
            clamp_tile(0, DT_FLOOR, 0x7f800000u);
        }
        wait_sfpu();
        reconfig_data_format_srca(cb_valid);
        gdn::copy_init(cb_valid);
        copy_tile(cb_valid, i, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_dt);
        tile_regs_release();
    }
    cb_push_back(cb_dt, Ct);
    POP(cb_dt_raw, Ct);
    POP(cb_valid, Ct);
    WAIT(cb_dt, Ct);
    scale_copy(cb_dt, cb_g, Ct, a_neg);
}

// F32S decay multiply: every element of the decay tile holds exp(g_sum). Apply exp to one SFPU
// row per face (gdn::exp_first), then broadcast that row across each face in fp32 SFPU.
#ifdef TRISC_MATH
template <int ITER>
inline void mul_by_dec_face(const uint dst_in0, const uint dst_in1, const uint dst_out) {
    constexpr uint dst_tile_size_sfpi = 32;  // SFPI address stride per Dst tile
    const sfpi::vFloat dv = sfpi::dst_reg[dst_in1 * dst_tile_size_sfpi];
    for (int d = 0; d < ITER; d++) {
        sfpi::dst_reg[dst_out * dst_tile_size_sfpi] = sfpi::dst_reg[dst_in0 * dst_tile_size_sfpi] * dv;
        sfpi::dst_reg++;
    }
}
#endif

// F32S: S' = exp(g_sum) * S + B_dec_t @ x_dt in fp32 Dst into nxt_S. cur_S (UnpackToDestFp32) is
// popped SD tiles at a time before nxt_S is reserved so cur_S may alias nxt_S (cb_sa between chunks).
__attribute__((noinline)) void snew_f32(uint32_t cur_S, uint32_t nxt_S, uint32_t Ct, uint32_t Vt, uint32_t kv) {
    constexpr uint32_t SD = DST_F32 - 1;
    pack_reconfig_data_format(nxt_S);
    for (uint32_t t0 = 0; t0 < kv; t0 += SD) {
        const uint32_t m = (kv - t0 < SD) ? (kv - t0) : SD;
        tile_regs_acquire();
        reconfig_data_format(cb_ones, cb_decay);
        gdn::mul_bcast_scalar_init(cb_ones, cb_decay);
        mul_tiles_bcast_scalar(cb_ones, cb_decay, 0, 0, 0);  // g_sum everywhere
        exp_tile_init();
        gdn::exp_first(0);
        reconfig_data_format_srca(cur_S);
        gdn::copy_init(cur_S);
        for (uint32_t d = 0; d < m; d++) {
            copy_tile(cur_S, d, 1 + d);  // state as stored (UnpackToDestFp32)
        }
        POP(cur_S, m);
        mul_binary_tile_init();
        for (uint32_t d = 0; d < m; d++) {
            MATH((GDN_BPARAMS((mul_by_dec_face<8>), 1 + d, 0, 1 + d, RC)));
        }
        wait_sfpu();  // FPU matmul accumulates onto the SFPU-written Dst tiles
        reconfig_data_format(cb_xdt, cb_Bdect);  // matmul: in0 (cb_Bdect) -> srcB, in1 (cb_xdt) -> srcA
        gdn::mm_init(cb_Bdect, cb_xdt, 0);
        for (uint32_t d = 0; d < m; d++) {
            const uint32_t ki = (t0 + d) / Vt, vi = (t0 + d) % Vt;
            for (uint32_t c = 0; c < Ct; c++) {
                matmul_tiles(cb_Bdect, cb_xdt, ki * Ct + c, c * Vt + vi, 1 + d);
            }
        }
        cb_reserve_back(nxt_S, m);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < m; d++) {
            pack_tile(1 + d, nxt_S);
        }
        tile_regs_release();
        cb_push_back(nxt_S, m);
    }
}

__attribute__((noinline)) void chunk(
    uint32_t cur_S,
    uint32_t nxt_S,
    uint32_t Ct,
    uint32_t Kt,
    uint32_t Vt,
    uint32_t a_neg,
    uint32_t dt_bias,
    uint32_t d_skip) {
    const uint32_t cc = Ct * Ct, ck = Ct * Kt, cv = Ct * Vt, kv = Kt * Vt, kc = Kt * Ct;

    WAIT(cb_C, ck);
    WAIT(cb_B, ck);
    WAIT(cb_x, cv);
    WAIT(cb_dt_raw, Ct);
    WAIT(cb_valid, Ct);

    // ---- dt, g, x_dt ----
    raw_gates(Ct, a_neg, dt_bias);
    WAIT(cb_g, Ct);
    bcast_cols_mul(cb_x, cb_dt, cb_xdt, Ct, Vt);
    WAIT(cb_xdt, cv);
    POP(cb_dt, Ct);

    // Sum the required intervals directly. Subtracting two prefixes can lose
    // the entire interval after a sufficiently large earlier log decay.
    mm(cb_tril, cb_g, cb_decay, Ct, Ct, 1, false);
    WAIT(cb_decay, Ct);
    expc(cb_decay, cb_dexp, Ct);
    WAIT(cb_dexp, Ct);
    POP(cb_decay, Ct);
    bcast_cols_mul(cb_ones, cb_g, cb_s1, Ct, Ct);
    WAIT(cb_s1, cc);
    ew(cb_s1, cb_strict_lower, cb_s2, cc, MUL);
    WAIT(cb_s2, cc);
    DONE(cb_s1, cc);
    mm(cb_tril, cb_s2, cb_s1, Ct, Ct, Ct, false);
    WAIT(cb_s1, cc);
    DONE(cb_s2, cc);
    expc(cb_s1, cb_s3, cc);
    WAIT(cb_s3, cc);
    DONE(cb_s1, cc);
    ew(cb_s3, cb_tril, cb_lmask, cc, MUL);
    WAIT(cb_lmask, cc);
    DONE(cb_s3, cc);

    mm(cb_ones, cb_g, cb_decay, Ct, Ct, 1, false);
    mm(cb_strict_upper, cb_g, cb_s1, Ct, Ct, 1, false);
    WAIT(cb_s1, Ct);
    POP(cb_g, Ct);
    expc(cb_s1, cb_dfac, Ct);
    WAIT(cb_dfac, Ct);
    DONE(cb_s1, Ct);

    // ---- M = (C @ B^T) * L_mask, C_dec = C * dexp, B_dec_t = (B * dfac)^T ----
    mm(cb_C, cb_B, cb_s1, Ct, Kt, Ct, true);
    WAIT(cb_s1, cc);
    ew(cb_s1, cb_lmask, cb_M, cc, MUL);
    WAIT(cb_M, cc);
    DONE(cb_s1, cc);
    POP(cb_lmask, cc);

    bcast_cols_mul(cb_C, cb_dexp, cb_Cdec, Ct, Kt);
    WAIT(cb_Cdec, ck);
    POP(cb_C, ck);

    bcast_cols_mul(cb_B, cb_dfac, cb_s1, Ct, Kt);
    WAIT(cb_s1, ck);
    POP(cb_B, ck);
    transpose_block(cb_s1, cb_Bdect, Ct, Kt);
    WAIT(cb_Bdect, kc);
    DONE(cb_s1, ck);

    // ---- y = C_dec @ S_prev + M @ x_dt + D * x ----
    WAIT(cur_S, kv);
    const uint32_t S_mm = F32S ? cb_s3 : cur_S;
    if constexpr (F32S) {
        copy_tiles(cur_S, cb_s3, kv);
        WAIT(cb_s3, kv);
    }
    mm(cb_Cdec, S_mm, cb_s1, Ct, Kt, Vt, false);  // y_inter
    WAIT(cb_s1, cv);
    POP(cb_Cdec, ck);
    if constexpr (F32S) {
        DONE(cb_s3, kv);
    }
    mm(cb_M, cb_xdt, cb_s2, Ct, Ct, Vt, false);  // y_intra
    WAIT(cb_s2, cv);
    POP(cb_M, cc);
    ew(cb_s1, cb_s2, cb_s3, cv, ADD);  // y_inter + y_intra
    WAIT(cb_s3, cv);
    DONE(cb_s1, cv);
    DONE(cb_s2, cv);
    scale_copy(cb_x, cb_s1, cv, d_skip);  // D * x
    WAIT(cb_s1, cv);
    POP(cb_x, cv);
    ew(cb_s3, cb_s1, cb_out, cv, ADD);  // y -> writer
    DONE(cb_s3, cv);
    DONE(cb_s1, cv);

    // ---- S_next = exp(g_sum) * S_prev + B_dec_t @ x_dt ----
    if constexpr (F32S) {
        POP(cb_dfac, Ct);
        POP(cb_dexp, Ct);
        WAIT(cb_decay, Ct);
        snew_f32(cur_S, nxt_S, Ct, Vt, kv);
        POP(cb_decay, Ct);
        POP(cb_Bdect, kc);
        POP(cb_xdt, cv);
        return;
    }
    mm(cb_Bdect, cb_xdt, cb_s1, Kt, Ct, Vt, false);
    WAIT(cb_s1, kv);
    POP(cb_Bdect, kc);
    POP(cb_xdt, cv);
    WAIT(cb_decay, Ct);
    expc(cb_decay, cb_s3, Ct);  // exp(g_sum) in [0, 0]
    WAIT(cb_s3, Ct);
    POP(cb_decay, Ct);
    POP(cb_dfac, Ct);
    POP(cb_dexp, Ct);
    bcast_scalar_mul(cur_S, cb_s3, cb_s2, kv);
    WAIT(cb_s2, kv);
    DONE(cb_s3, Ct);
    POP(cur_S, kv);
    ew(cb_s2, cb_s1, nxt_S, kv, ADD);
    DONE(cb_s2, kv);
    DONE(cb_s1, kv);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t Ct = get_compile_time_arg_val(0);
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t Vt = get_compile_time_arg_val(2);
    const uint32_t nh = get_arg_val<uint32_t>(0);
    const uint32_t NC = get_arg_val<uint32_t>(1);
    constexpr uint32_t cc = Ct * Ct;

    compute_kernel_hw_startup(cb_x, cb_dt_raw, cb_out);

    // Constants, pushed once by the reader and never popped.
    WAIT(cb_tril, cc);
    WAIT(cb_ones, cc);
    WAIT(cb_strict_lower, cc);
    WAIT(cb_strict_upper, cc);

    for (uint32_t h = 0; h < nh; h++) {
        const uint32_t a_neg = get_arg_val<uint32_t>(2 + 3 * h);
        const uint32_t dt_bias = get_arg_val<uint32_t>(3 + 3 * h);
        const uint32_t d_skip = get_arg_val<uint32_t>(4 + 3 * h);
        for (uint32_t c = 0; c < NC; c++) {
            const uint32_t cur_S = (c == 0) ? cb_S0 : cb_sa;
            const uint32_t nxt_S = (c == NC - 1) ? cb_final : cb_sa;
            chunk(cur_S, nxt_S, Ct, Kt, Vt, a_neg, dt_bias, d_skip);
        }
    }
}
