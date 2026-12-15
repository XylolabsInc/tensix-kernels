# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device parity tests for lm_head_topk/fast_head.py on Wormhole / Blackhole (or ttsim)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ttnn = pytest.importorskip("ttnn")

from lm_head_topk import fast_head  # noqa: E402


@pytest.mark.parametrize("sbw,cpb,kw,xrows", [(4, 2, 4, 0), (8, 1, 8, 1), (4, 2, 4, 2)])
def test_fast_head_matches_exact_bf16_argmax(device, sbw, cpb, kw, xrows):
    torch.manual_seed(17 + sbw * 3 + cpb)
    dim = 256
    vocab = 3100  # non-multiple of 32 to exercise partial final tile masking
    w = torch.randn(vocab, dim, dtype=torch.bfloat16) * 0.25
    x = torch.randn(1, dim, dtype=torch.bfloat16)
    # Plant a decisive winner so BFP4 candidate retrieval includes the exact argmax reliably.
    winner = 2137
    w[winner] = x[0] * 1.5

    ref_logits = (x.float() @ w.float().T).to(torch.bfloat16).float()
    ref_tok = int(ref_logits.argmax(dim=-1).item())
    assert ref_tok == winner

    head = fast_head.FastDeviceHead(
        device,
        w,
        sbw=sbw,
        k=4,
        top=16,
        logits="bf16",
        device_pick=True,
        cpb=cpb,
        kw=kw,
        ring=2,
        share=0.60,
        xrows=xrows,
    )
    try:
        x_dev = ttnn.from_torch(
            x.reshape(1, 1, 1, dim),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        tok = head(x_dev, rows=1)
        assert int(tok.item()) == ref_tok
        ttnn.deallocate(x_dev)
    finally:
        head.deallocate()
