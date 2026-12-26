// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

#pragma once

#include <cstdint>

constexpr uint32_t cb_x = 0, cb_gamma = 1, cb_cos = 2, cb_sin = 3, cb_v = 4;
constexpr uint32_t cb_scaler = 5, cb_eps = 6, cb_negative = 7;
constexpr uint32_t cb_sq = 8, cb_mean = 9, cb_factor = 10, cb_norm = 11;
constexpr uint32_t cb_sin_term = 12, cb_cos_term = 13, cb_scaled = 14, cb_scratch = 15;
constexpr uint32_t cb_out = 16, cb_half = 17, cb_bridge = 18;
constexpr uint32_t tile_bytes = 2048;
