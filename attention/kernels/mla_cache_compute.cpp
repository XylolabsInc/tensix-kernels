// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#include "mla_decode_rope.h"

void kernel_main() {
    compute_kernel_hw_startup(cb_rot, cb_cos, cb_rope_out);
    rotate_pair();
}
