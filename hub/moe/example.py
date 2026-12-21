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
"""moe: one token through a 32-expert, top-4 MoE layer on a Tensix device (or ttsim), routed on the device, against a
float64 reference in torch.

  python example.py      # before the kernel is on the Hub: LOCAL_KERNELS=Xylolabs/moe-Tenstorrent-Tensix=build python example.py
"""

import torch
from kernels import get_kernel

REPO = "Xylolabs/moe-Tenstorrent-Tensix"
# kernels 0.19 and later load a kernel of an untrusted Hub publisher only when trust_remote_code names it
moe = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

E, H, I, K = 32, 1024, 512, 4
device = moe.open_device(0)
try:
    g = torch.Generator().manual_seed(0)
    # experts on the BFP4_b grid, so the packed weights hold them exactly: gate_up [E, H, 2I] as [up | gate], down
    # [E, I, H]
    gate_up = moe.bfp4_round(torch.randn(E, H, 2 * I, generator=g) * 0.02).to(torch.bfloat16)
    down = moe.bfp4_round(torch.randn(E, I, H, generator=g) * 0.02).to(torch.bfloat16)
    experts = moe.pack(device, gate_up, down)
    x = torch.randn(1, H, generator=g).to(torch.bfloat16)
    logits = torch.randn(1, E, generator=g) * 3  # the router's output for this token
    y = moe.moe(x, experts, logits, K, act="silu", fidelity="hifi4")  # [1, H] bf16
    ids, w = moe.route(logits, K, device=device)
    ref = moe.reference(x, gate_up, down, ids, w, act="silu")
    rel = ((y.double() - ref).norm() / ref.norm()).item()
    print(f"moe example: experts {ids[0].tolist()}, relative error {100 * rel:.3f} % against the float64 reference")
    assert sorted(ids[0].tolist()) == sorted(torch.topk(logits[0], K).indices.tolist())
    assert rel < 0.01, rel
finally:
    moe.close_device(device)
