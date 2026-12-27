// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#ifndef TK_STORE_DONE_H
#define TK_STORE_DONE_H

#include <stdint.h>

namespace tk {

// Pass the aligned word overlapping the last store by this RISC. On Blackhole,
// consuming the read-back waits for that store before issuing a NoC or CB command.
template <typename Address>
__attribute__((always_inline)) inline void store_done(Address last_word) {
    asm volatile("" ::: "memory");
#ifdef ARCH_BLACKHOLE
    const uint32_t value = *reinterpret_cast<const volatile uint32_t*>(last_word);
    asm volatile("addi zero, %0, 0" :: "r"(value) : "memory");
#else
    (void)last_word;
#endif
}

}  // namespace tk

// Enable the additional CB read-backs with TK_ENABLE_CB_STORE_READBACK.
// The default builds keep the existing CB instruction paths.
#ifdef TK_ENABLE_CB_STORE_READBACK
#define TK_CB_STORE_DONE(last_word) ::tk::store_done(last_word)
#else
#define TK_CB_STORE_DONE(last_word) ((void)sizeof(last_word))
#endif

#endif  // TK_STORE_DONE_H
