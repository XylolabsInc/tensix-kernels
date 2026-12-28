// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// ple_gather_int2.cpp: INT2-b32 symmetric 128-dim per-layer embedding gather and RNE BF16 unpacker.
// Each row is 40 B (8 uint32 words of 16 little-endian 2-bit codes + 4 BF16 block scales); 16 rows pack into one
// 640 B page. Compiled with PLE_BFP4, a row is 72 B instead (16 uint32 words of 32 little-endian BFP4 codes, sign and
// 3-bit mantissa, then 8 shared exponents, one per 16 values), 8 rows a 576 B page, and unpacks to the exact values.
// Supports:
//   - Two-tensor generic storage: rows [0, SHARDED_ROWS) in a single-bank HEIGHT_SHARDED DRAM tensor on logical bank
//     SHARDED_BANK_ID, rows [SHARDED_ROWS, TOTAL_ROWS) in an interleaved DRAM tensor. Out-of-range IDs unpack to zero.
//   - HASH_MODE == 0: reads [1, 1, S, 16] uint32 row IDs and unpacks [tok_start, tok_start + tok_count) into
//     [1, 1, S, 2048] BF16 ROW_MAJOR.
//   - HASH_MODE == 1 (S = 1, single core, trace-safe): reads tok_u32, 64 B history [prev_p2, prev_p1, eos_token_id],
//     and 320 B meta (int64 multipliers[3], 1 pad word, vocab_sizes[16], offsets[16]), updates history in DRAM to
//     [prev_p1, tok, eos_token_id], hashes 16 n-gram row IDs, and gathers/unpacks [1, 1, 1, 2048] BF16 ROW_MAJOR.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "store_done.h"

namespace {

constexpr uint32_t HEADS = 16;
#ifdef PLE_BFP4
constexpr uint32_t ROW_BYTES = 72;
constexpr uint32_t PAGE_SHIFT = 3;       // 8 rows a page
#else
constexpr uint32_t ROW_BYTES = 40;
constexpr uint32_t PAGE_SHIFT = 4;       // 16 rows a page
#endif
constexpr uint32_t PAGE_BYTES = ROW_BYTES << PAGE_SHIFT;  // 576 or 640 B, multiple of 64 B
constexpr uint32_t OUT_ROW_BYTES = 4096; // 16 * 128 * 2 B, multiple of 64 B

#ifdef PLE_BFP4
// The BF16 value of BFP4 magnitude m (1 to 7) with shared exponent e: m * 2^(e - 129). Subnormal results are 0.
static inline uint16_t bfp4_bf16(uint32_t m, uint32_t e) {
    const uint32_t down = (m >= 4u) ? 0u : (m >= 2u) ? 1u : 2u;
    return (e <= down) ? 0u : static_cast<uint16_t>(((e - down) << 7) | (((m << down) & 3u) << 5));
}

static inline void unpack_row_128(const volatile tt_l1_ptr uint32_t* row_words, volatile tt_l1_ptr uint32_t* dst32) {
    const volatile tt_l1_ptr uint8_t* exponents = reinterpret_cast<const volatile tt_l1_ptr uint8_t*>(row_words + 16);
    for (uint32_t b = 0; b < 8; ++b) {
        const uint32_t e = exponents[b];
        uint16_t lut[16];
        lut[0] = lut[8] = 0u;
        for (uint32_t m = 1; m < 8; ++m) {
            lut[m] = bfp4_bf16(m, e);
            lut[8u + m] = lut[m] ? static_cast<uint16_t>(lut[m] | 0x8000u) : 0u;
        }
        for (uint32_t w = 0; w < 2; ++w) {
            uint32_t bits = row_words[2 * b + w];
            for (uint32_t j = 0; j < 4; ++j) {
                *dst32++ = static_cast<uint32_t>(lut[bits & 15u]) | (static_cast<uint32_t>(lut[(bits >> 4) & 15u]) << 16);
                bits >>= 8;
            }
        }
    }
}
#else
static inline uint16_t mul_half_bf16(uint16_t s) {
    const uint16_t sign = static_cast<uint16_t>(s & 0x8000u);
    const uint32_t exp = (s >> 7) & 0xFFu;
    const uint32_t mant = s & 0x7Fu;
    if (exp == 0xFFu) {
        return mant ? static_cast<uint16_t>(s | 0x0040u) : s;
    }
    if (exp > 1u) {
        return static_cast<uint16_t>(sign | ((exp - 1u) << 7) | mant);
    }
    const uint32_t m = (exp == 1u) ? (0x80u | mant) : mant;
    uint32_t h = m >> 1;
    if ((m & 3u) == 3u) {
        h += 1u;
    }
    return static_cast<uint16_t>(sign | h);
}

static inline uint16_t mul_1p5_bf16(uint16_t s) {
    const uint16_t sign = static_cast<uint16_t>(s & 0x8000u);
    const uint32_t exp = (s >> 7) & 0xFFu;
    const uint32_t mant = s & 0x7Fu;
    if (exp == 0xFFu) {
        return mant ? static_cast<uint16_t>(s | 0x0040u) : s;
    }
    if (exp == 0u) {
        const uint32_t v = 3u * mant;
        uint32_t q = v >> 1;
        if ((v & 1u) && (q & 1u)) {
            q += 1u;
        }
        return static_cast<uint16_t>(sign | q);
    }
    const uint32_t m = 0x80u | mant;
    const uint32_t v = 3u * m;
    if (v < 512u) {
        uint32_t q = v >> 1;
        if ((v & 1u) && (q & 1u)) {
            q += 1u;
        }
        return static_cast<uint16_t>(sign | (exp << 7) | (q & 0x7Fu));
    }
    if (exp == 254u) {
        return static_cast<uint16_t>(sign | 0x7F80u);
    }
    uint32_t q = v >> 2;
    const uint32_t rem = v & 3u;
    if (rem > 2u || (rem == 2u && (q & 1u))) {
        q += 1u;
    }
    return static_cast<uint16_t>(sign | ((exp + 1u) << 7) | (q & 0x7Fu));
}

#endif

static inline uint64_t umod64(uint64_t n, uint64_t d) {
    uint64_t r = 0;
    for (int i = 63; i >= 0; --i) {
        r = (r << 1) | ((n >> i) & 1ULL);
        if (r >= d) {
            r -= d;
        }
    }
    return r;
}

static inline uint64_t euclid_mod64(int64_t a, int64_t b) {
    const uint64_t ub = static_cast<uint64_t>(b);
    if (a >= 0) {
        return umod64(static_cast<uint64_t>(a), ub);
    }
    const uint64_t mag = ~static_cast<uint64_t>(a) + 1ULL;
    const uint64_t r = umod64(mag, ub);
    return (r == 0ULL) ? 0ULL : (ub - r);
}

#ifndef PLE_BFP4
static inline void unpack_row_128(const volatile tt_l1_ptr uint32_t* row_words, volatile tt_l1_ptr uint32_t* dst32) {
    const volatile tt_l1_ptr uint16_t* scales = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(row_words + 8);
    for (uint32_t b = 0; b < 4; ++b) {
        const uint16_t sc = scales[b];
        const uint16_t h = mul_half_bf16(sc);
        const uint16_t t = mul_1p5_bf16(sc);
        const uint16_t lut[4] = {
            static_cast<uint16_t>(t ^ 0x8000u),
            static_cast<uint16_t>(h ^ 0x8000u),
            h,
            t,
        };
        const uint32_t w0 = row_words[2 * b];
        const uint32_t w1 = row_words[2 * b + 1];
        volatile tt_l1_ptr uint32_t* out_b = dst32 + b * 16;
        uint32_t bits = w0;
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t c0 = bits & 3u;
            const uint32_t c1 = (bits >> 2) & 3u;
            out_b[j] = static_cast<uint32_t>(lut[c0]) | (static_cast<uint32_t>(lut[c1]) << 16);
            bits >>= 4;
        }
        bits = w1;
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t c0 = bits & 3u;
            const uint32_t c1 = (bits >> 2) & 3u;
            out_b[8 + j] = static_cast<uint32_t>(lut[c0]) | (static_cast<uint32_t>(lut[c1]) << 16);
            bits >>= 4;
        }
    }
}
#endif

}  // namespace

void kernel_main() {
    constexpr bool HASH_MODE = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t TOTAL_ROWS = get_compile_time_arg_val(1);
    constexpr uint32_t SHARDED_ROWS = get_compile_time_arg_val(2);
    constexpr uint32_t SHARDED_BANK_ID = get_compile_time_arg_val(3);
    constexpr auto dram_args = TensorAccessorArgs<4>();
    constexpr auto ids_args = TensorAccessorArgs<dram_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<ids_args.next_compile_time_args_offset()>();
    constexpr auto hist_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto meta_args = TensorAccessorArgs<hist_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t dram_addr = get_arg_val<uint32_t>(a++);
    const uint32_t sharded_addr = get_arg_val<uint32_t>(a++);
    const uint32_t ids_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t hist_addr = get_arg_val<uint32_t>(a++);
    const uint32_t meta_addr = get_arg_val<uint32_t>(a++);
    const uint32_t tok_start = get_arg_val<uint32_t>(a++);
    const uint32_t tok_count = get_arg_val<uint32_t>(a++);

    const auto dram_acc = TensorAccessor(dram_args, dram_addr, PAGE_BYTES);
    const auto ids_acc = TensorAccessor(ids_args, ids_addr, HASH_MODE ? 64u : 64u);
    const auto out_acc = TensorAccessor(out_args, out_addr, OUT_ROW_BYTES);

    constexpr uint32_t cb_pages = 0;
    constexpr uint32_t cb_out = 1;
    constexpr uint32_t cb_ids = 2;
    constexpr uint32_t cb_tok = 3;
    constexpr uint32_t cb_meta = 4;

    cb_reserve_back(cb_pages, HEADS);
    const uint32_t pages_l1 = get_write_ptr(cb_pages);
    cb_reserve_back(cb_out, 2);
    const uint32_t out_l1_base = get_write_ptr(cb_out);
    cb_reserve_back(cb_ids, 1);
    const uint32_t ids_l1 = get_write_ptr(cb_ids);

    uint32_t row_ids[HEADS];

    auto gather_and_unpack = [&](uint32_t out_slot_l1) {
        for (uint32_t h = 0; h < HEADS; ++h) {
            const uint32_t id = row_ids[h];
            if (id >= TOTAL_ROWS) {
                continue;
            }
            const uint32_t dst_l1 = pages_l1 + h * PAGE_BYTES;
            if constexpr (SHARDED_ROWS > 0) {
                if (id < SHARDED_ROWS) {
                    const uint32_t page_idx = id >> PAGE_SHIFT;
                    noc_async_read(
                        get_noc_addr_from_bank_id<true>(SHARDED_BANK_ID, sharded_addr + page_idx * PAGE_BYTES),
                        dst_l1,
                        PAGE_BYTES);
                    continue;
                }
            }
            const uint32_t page_idx = (id - SHARDED_ROWS) >> PAGE_SHIFT;
            noc_async_read(dram_acc.get_noc_addr(page_idx), dst_l1, PAGE_BYTES);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();

        volatile tt_l1_ptr uint32_t* out32 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_slot_l1);
        for (uint32_t h = 0; h < HEADS; ++h) {
            volatile tt_l1_ptr uint32_t* head_out = out32 + h * 64;
            const uint32_t id = row_ids[h];
            if (id >= TOTAL_ROWS) {
                for (uint32_t j = 0; j < 64; ++j) {
                    head_out[j] = 0u;
                }
                continue;
            }
            const uint32_t row_in_page = id & ((1u << PAGE_SHIFT) - 1u);
            const volatile tt_l1_ptr uint32_t* row_ptr =
                reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(pages_l1 + h * PAGE_BYTES + row_in_page * ROW_BYTES);
            unpack_row_128(row_ptr, head_out);
        }
        tk::store_done(out_slot_l1 + OUT_ROW_BYTES - 4u);
    };

    if constexpr (HASH_MODE) {
        const auto hist_acc = TensorAccessor(hist_args, hist_addr, 64u);
        const auto meta_acc = TensorAccessor(meta_args, meta_addr, 320u);
        cb_reserve_back(cb_tok, 1);
        const uint32_t tok_l1 = get_write_ptr(cb_tok);
        cb_reserve_back(cb_meta, 1);
        const uint32_t meta_l1 = get_write_ptr(cb_meta);

        noc_async_read(ids_acc.get_noc_addr(0), tok_l1, 32u);
        noc_async_read(hist_acc.get_noc_addr(0), ids_l1, 64u);
        noc_async_read(meta_acc.get_noc_addr(0), meta_l1, 320u);
        noc_async_read_barrier();
        invalidate_l1_cache();

        const volatile tt_l1_ptr uint32_t* tok_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(tok_l1);
        volatile tt_l1_ptr uint32_t* hist_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1);
        const volatile tt_l1_ptr int64_t* meta64 = reinterpret_cast<const volatile tt_l1_ptr int64_t*>(meta_l1);

        const uint32_t tok = tok_ptr[0];
        const uint32_t prev_p2 = hist_ptr[0];
        const uint32_t prev_p1 = hist_ptr[1];
        const uint32_t eos = hist_ptr[2];

        hist_ptr[0] = prev_p1;
        hist_ptr[1] = tok;
        tk::store_done(hist_ptr + 1);
        noc_async_write(ids_l1, hist_acc.get_noc_addr(0), 64u);

        const uint64_t s0 = static_cast<uint64_t>(tok);
        const uint64_t s1 = static_cast<uint64_t>(prev_p1);
        const uint64_t s2 = static_cast<uint64_t>((prev_p1 == eos) ? eos : prev_p2);

        const uint64_t m0 = static_cast<uint64_t>(meta64[0]);
        const uint64_t m1 = static_cast<uint64_t>(meta64[1]);
        const uint64_t m2 = static_cast<uint64_t>(meta64[2]);

        const uint64_t p0 = s0 * m0;
        const uint64_t p1 = s1 * m1;
        const uint64_t p2 = s2 * m2;
        const int64_t mix2 = static_cast<int64_t>(p0 ^ p1);
        const int64_t mix3 = static_cast<int64_t>(p0 ^ p1 ^ p2);

        for (uint32_t h = 0; h < HEADS; ++h) {
            const int64_t mix = (h < 8u) ? mix2 : mix3;
            const int64_t v = meta64[4u + h];
            const int64_t off = meta64[20u + h];
            const uint64_t rem = euclid_mod64(mix, v);
            row_ids[h] = static_cast<uint32_t>(static_cast<int64_t>(rem) + off);
        }

        gather_and_unpack(out_l1_base);
        noc_async_write(out_l1_base, out_acc.get_noc_addr(0), OUT_ROW_BYTES);
        noc_async_write_barrier();
    } else {
        for (uint32_t i = 0; i < tok_count; ++i) {
            const uint32_t t = tok_start + i;
            noc_async_read(ids_acc.get_noc_addr(t), ids_l1, 64u);
            noc_async_read_barrier();
            invalidate_l1_cache();

            const volatile tt_l1_ptr uint32_t* id_ptr = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1);
            for (uint32_t h = 0; h < HEADS; ++h) {
                row_ids[h] = id_ptr[h];
            }

            if (i >= 2u) {
                noc_async_write_barrier();
            }
            const uint32_t out_slot = out_l1_base + (i & 1u) * OUT_ROW_BYTES;
            gather_and_unpack(out_slot);
            noc_async_write(out_slot, out_acc.get_noc_addr(t), OUT_ROW_BYTES);
        }
        noc_async_write_barrier();
    }
}
