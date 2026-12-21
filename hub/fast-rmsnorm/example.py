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
"""fast-rmsnorm: single-row decode RMSNorm on a Tensix device (or ttsim), against torch."""

import torch
from kernels import get_kernel

REPO = "Xylolabs/fast-rmsnorm-Tenstorrent-Tensix"
fast_rmsnorm = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

device = fast_rmsnorm.open_device(0)
try:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(1, 2048, generator=g)
    w = torch.ones(2048) + 0.1 * torch.randn(2048, generator=g)
    y = fast_rmsnorm.rms_norm(x, w, 1e-6, device=device)
    ref = fast_rmsnorm.reference(x, w, 1e-6)
    rel = ((y.double() - ref).norm() / ref.norm()).item()
    print(f"fast-rmsnorm example: relative error {100 * rel:.3f} % against torch")
    assert rel < 0.01, rel
finally:
    fast_rmsnorm.close_device(device)
