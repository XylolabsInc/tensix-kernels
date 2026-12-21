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
"""lm-head-topk: token ids for two rows from a bfloat4_b head on a Tensix device (or ttsim), rescored and picked on
the device, against a bf16 head in torch.

  python example.py      # before the kernel is on the Hub: LOCAL_KERNELS=Xylolabs/lm-head-topk-Tenstorrent-Tensix=build python example.py
"""

import torch
from kernels import get_kernel

REPO = "Xylolabs/lm-head-topk-Tenstorrent-Tensix"
# kernels 0.19 and later load a kernel of an untrusted Hub publisher only when trust_remote_code names it
lm_head_topk = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

VOCAB, DIM, ROWS = 4096, 1024, 2
device = lm_head_topk.open_device(0)
try:
    g = torch.Generator().manual_seed(0)
    w = (torch.randn(VOCAB, DIM, generator=g) * 0.05).to(torch.bfloat16)  # the head [vocab, dim]
    x = torch.randn(ROWS, DIM, generator=g).to(torch.bfloat16)
    head = lm_head_topk.prepare_head(device, w, fmt="bfloat4_b", chunks=2, device_pick=True)
    got = lm_head_topk.lm_head(x, head)
    want = lm_head_topk.reference(x, w)  # bf16 logits; the lowest id among equal ones
    print(f"lm-head-topk example: tokens {got.tolist()}, torch's bf16 head {want.tolist()}")
    assert torch.equal(got, want)
    head.deallocate()
finally:
    lm_head_topk.close_device(device)
