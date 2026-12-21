# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "kernels",
#     "torch",
#     "ttnn==0.83.0",
# ]
# ///
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""ple: quantize and dequantize symmetric INT2-b32 PLE rows through the Hub package."""

import torch
from kernels import get_kernel

REPO = "Xylolabs/ple-Tenstorrent-Tensix"
ple = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

g = torch.Generator().manual_seed(0)
w = (torch.randn(64, 128, generator=g) * 0.2).to(torch.bfloat16)
packed, scales = ple.pack_ple_int2_b32_sym(w)
rec = ple.dequant_ple_int2_b32_sym(packed, scales)
print(f"ple example: packed {tuple(packed.shape)}, reconstructed {tuple(rec.shape)}")
