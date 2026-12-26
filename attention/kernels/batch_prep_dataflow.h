// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include "api/dataflow/dataflow_api.h"

template <typename Word>
FORCE_INLINE void fence_after_l1_store(volatile tt_l1_ptr Word* address) {
    // Consume the readback before publishing an L1 scalar store to another worker thread.
    uint32_t readback = *address;
    asm volatile("addi %0, %0, 0\n\tfence" : "+r"(readback) : : "memory");
}
