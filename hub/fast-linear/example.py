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
"""fast-linear: one token through a subblock-major BFP4 matmul on a Tensix device (or ttsim), against torch."""

import torch
from kernels import get_kernel

REPO = "Xylolabs/fast-linear-Tenstorrent-Tensix"
fast_linear = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

device = fast_linear.open_device(0)
try:
    g = torch.Generator().manual_seed(0)
    w = torch.randn(2048, 1024, generator=g) * 0.02
    x = torch.randn(1, 1024, generator=g)
    weight = fast_linear.pack_weight(device, w, "bfloat4_b")
    y = fast_linear.matmul(x, weight, fidelity="hifi4")
    ref = fast_linear.reference(x, weight)
    rel = ((y.double() - ref).norm() / ref.norm()).item()
    print(f"fast-linear example: relative error {100 * rel:.3f} % against torch")
    assert rel < 0.01, rel
    weight.deallocate()
finally:
    fast_linear.close_device(device)
