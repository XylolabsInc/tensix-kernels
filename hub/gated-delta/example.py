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
"""gated-delta: verify the Hub package loads and runs the float64 recurrent reference."""

import torch
from kernels import get_kernel

REPO = "Xylolabs/gated-delta-Tenstorrent-Tensix"
gdn = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

g = torch.Generator().manual_seed(0)
q = torch.randn(1, 2, 4, 32, generator=g) * 0.2
k = torch.randn(1, 2, 4, 32, generator=g) * 0.2
v = torch.randn(1, 2, 4, 32, generator=g) * 0.2
decay = -0.3 - 0.2 * torch.rand(1, 2, 4, generator=g)
beta = torch.sigmoid(torch.randn(1, 2, 4, generator=g))
out, state = gdn.reference(q, k, v, decay, beta)
print(f"gated-delta example: out {tuple(out.shape)}, state {tuple(state.shape)}")
