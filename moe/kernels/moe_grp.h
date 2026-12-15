// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//
// moe_grp.h: the walk that the grouped expert kernels (moe_grp_reader.cpp, moe_grp_compute.cpp, moe_grp_writer.cpp;
// moe_grouped.py) share, so the three agree on every block without talking.
//
// A sub-unit v = u * NH + j is unit u's part j of the I split. Part j holds the gate/up pairs of the pack's ranks
// [r0, r1): the ranks with pairs (min(BANKS, PAIRS) of them, rank r holding pairs PAIRS / BANKS, one more for r <
// PAIRS % BANKS) split into NH runs as moe8._split splits. Expert e's rank r sits in bank (r + e) mod BANKS.
//
// Gate/up blocks: the banks from bank `sb` on (sb = v mod BANKS with ROT, else 0), each bank whose rank is part j's,
// its 2 x pairs tiles (gate p, up p, ...) cut into blocks of SB tiles (the last may be narrower).
// Down blocks: the pack's down slices (bank, core split) from bank sb's first on, each slice's columns in blocks of
// SBD tiles; K runs over part j's I rows in chunks of KWD (the last may be shorter).

#pragma once

#include <cstdint>

namespace grp {

// moe8._split(total, parts)[i]'s start
inline uint32_t split_start(uint32_t total, uint32_t parts, uint32_t i) {
    const uint32_t q = total / parts, m = total % parts;
    return i * q + (i < m ? i : m);
}

template <uint32_t PAIRS, uint32_t BANKS>
inline uint32_t pair_first(uint32_t rank) {
    return split_start(PAIRS, BANKS, rank);
}

template <uint32_t PAIRS, uint32_t BANKS>
inline uint32_t pair_count(uint32_t rank) {
    return PAIRS / BANKS + (rank < PAIRS % BANKS ? 1 : 0);
}

// part j's ranks [r0, r1) and its first pair and pair count
template <uint32_t PAIRS, uint32_t BANKS, uint32_t NH>
struct Part {
    uint32_t r0, r1, p0, np;
    explicit Part(uint32_t j) {
        constexpr uint32_t NB = PAIRS < BANKS ? PAIRS : BANKS;
        r0 = split_start(NB, NH, j);
        r1 = split_start(NB, NH, j + 1);
        p0 = pair_first<PAIRS, BANKS>(r0);
        np = pair_first<PAIRS, BANKS>(r1) - p0;
    }
};

// rank of expert e's tiles in bank b
template <uint32_t BANKS>
inline uint32_t rank_of(uint32_t b, uint32_t e) {
    return (b + BANKS - e % BANKS) % BANKS;
}

// the sub-unit's first bank of its walks
template <uint32_t BANKS, bool ROT>
inline uint32_t start_bank(uint32_t v) {
    return ROT ? v % BANKS : 0;
}

inline uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

}  // namespace grp
