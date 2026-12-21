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
"""gated-group-rmsnorm: single-row decode gated group RMSNorm on a Tensix device (or ttsim), against torch."""

import torch
from kernels import get_kernel

REPO = "Xylolabs/gated-group-rmsnorm-Tenstorrent-Tensix"
gnorm = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

device = gnorm.open_device(0)
try:
    g = torch.Generator().manual_seed(0)
    y_in = torch.randn(1, 2048, generator=g)
    z_in = torch.randn(1, 2048, generator=g)
    w = torch.ones(2048) + 0.1 * torch.randn(2048, generator=g)
    out = gnorm.gated_group_rmsnorm(y_in, z_in, w, groups=8, eps=1e-5, device=device)
    ref = gnorm.reference(y_in, z_in, w, groups=8, eps=1e-5)
    rel = ((out.double() - ref).norm() / ref.norm()).item()
    print(f"gated-group-rmsnorm example: relative error {100 * rel:.3f} % against torch")
    assert rel < 0.01, rel
finally:
    gnorm.close_device(device)
