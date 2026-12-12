// SPDX-License-Identifier: Apache-2.0
// Clean-room 0-semaphore 1-core BRISC Softmax-TopK Router kernel for Blackhole.
// Single-pass min-K scan using integer-ordered IEEE-754 bits (10x fewer L1 loads, 0 floats in scan!).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace {

inline uint32_t f32_to_u32(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return v.u;
}

inline float u32_to_f32(uint32_t u) {
    union { float f; uint32_t u; } v;
    v.u = u;
    return v.f;
}

inline int32_t f32_bits_to_ord(uint32_t u) {
    int32_t mask = static_cast<int32_t>(u) >> 31;
    return static_cast<int32_t>(u ^ (static_cast<uint32_t>(mask) >> 1));
}

inline uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_to_u32(x);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float fast_expf(float x) {
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float t = x * 1.4426950408889634f;
    const int32_t k = (t >= 0.0f) ? static_cast<int32_t>(t + 0.5f) : static_cast<int32_t>(t - 0.5f);
    const float r = x - static_cast<float>(k) * 0.6931471805599453f;
    const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * 0.041666668f)));
    const uint32_t s = static_cast<uint32_t>(k + 127) << 23;
    return p * u32_to_f32(s);
}

}  // namespace

void kernel_main() {
    constexpr uint32_t E = get_compile_time_arg_val(0);
    constexpr uint32_t TOP_K = get_compile_time_arg_val(1);
    constexpr auto logits_args = TensorAccessorArgs<2>();
    constexpr auto ids_args = TensorAccessorArgs<logits_args.next_compile_time_args_offset()>();
    constexpr auto w_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t logits_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row_start = get_arg_val<uint32_t>(a++);
    const uint32_t row_count = get_arg_val<uint32_t>(a++);

    constexpr uint32_t FP32_TILE = 4096;
    constexpr uint32_t NT = E / 32u;
    constexpr uint32_t OUT_PAGE = 64;

    const auto logits_acc = TensorAccessor(logits_args, logits_addr, FP32_TILE);
    const auto ids_acc = TensorAccessor(ids_args, ids_addr, OUT_PAGE);
    const auto w_acc = TensorAccessor(w_args, w_addr, OUT_PAGE);

    constexpr uint32_t cb_scr = 0;
    cb_reserve_back(cb_scr, 2);
    const uint32_t base = get_write_ptr(cb_scr);
    const uint32_t logits_l1 = base;
    const uint32_t ids_l1 = base + 4096u;
    const uint32_t w_l1 = base + 4160u;

    const uint32_t* log_u = reinterpret_cast<const uint32_t*>(logits_l1);
    const float* log_f = reinterpret_cast<const float*>(logits_l1);
    constexpr int32_t MIN_ORD = -2147483647 - 1;

    for (uint32_t ri = 0; ri < row_count; ++ri) {
        const uint32_t r = row_start + ri;
        const uint32_t rt = r >> 5;
        const uint32_t rr = r & 31u;
        const uint32_t fo = (rr >> 4) * 2048u + (rr & 15u) * 64u;

        for (uint32_t t = 0; t < NT; ++t) {
            const uint64_t la = logits_acc.get_noc_addr(rt * NT + t);
            const uint32_t off = t * 128u;
            noc_async_read(la + fo, logits_l1 + off, 64u);
            noc_async_read(la + fo + 1024u, logits_l1 + off + 64u, 64u);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        // Single-pass top-K insertion (sorted descending in win_ord[0..TOP_K-1]; tie-break lower index wins)
        int32_t win_ord[TOP_K];
        uint16_t win_id[TOP_K];
        for (uint32_t j = 0; j < TOP_K; ++j) {
            win_ord[j] = MIN_ORD;
            win_id[j] = 0u;
        }
        int32_t thresh = MIN_ORD;
        for (uint32_t e = 0; e < E; ++e) {
            const int32_t v = f32_bits_to_ord(log_u[e]);
            if (v > thresh) {
                uint32_t pos = TOP_K - 1u;
                while (pos > 0u && v > win_ord[pos - 1u]) {
                    win_ord[pos] = win_ord[pos - 1u];
                    win_id[pos] = win_id[pos - 1u];
                    --pos;
                }
                win_ord[pos] = v;
                win_id[pos] = static_cast<uint16_t>(e);
                thresh = win_ord[TOP_K - 1u];
            }
        }

        const float zmax = log_f[win_id[0]];
        float exps[TOP_K];
        float sum = 0.0f;
        for (uint32_t j = 0; j < TOP_K; ++j) {
            exps[j] = fast_expf(log_f[win_id[j]] - zmax);
            sum += exps[j];
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        volatile tt_l1_ptr uint16_t* out_ids = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ids_l1);
        volatile tt_l1_ptr uint16_t* out_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(w_l1);
        for (uint32_t j = 0; j < TOP_K; ++j) {
            out_ids[j] = win_id[j];
            out_w[j] = f32_to_bf16_rne(exps[j] * inv);
        }
        for (uint32_t j = TOP_K; j < 32u; ++j) {
            out_ids[j] = 0u;
            out_w[j] = 0u;
        }
        noc_async_write_page(r, ids_acc, ids_l1);
        noc_async_write_page(r, w_acc, w_l1);
        noc_async_write_barrier();
    }
}
