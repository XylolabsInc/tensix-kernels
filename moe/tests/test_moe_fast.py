# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Device parity tests for moe/moe_fast.py against moe/moe8.py on Wormhole / Blackhole (or ttsim)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ttnn = pytest.importorskip("ttnn")

from moe import moe8, moe_fast  # noqa: E402


@pytest.mark.parametrize("compact,split_last,xrows", [(False, False, 0), (True, True, 1)])
def test_moe_fast_matches_moe8(device, compact, split_last, xrows):
    torch.manual_seed(42 + int(compact) * 7 + int(split_last))
    E, H, I, k = 16, 512, 256, 5
    gu = torch.randn(E, H, 2 * I, dtype=torch.bfloat16) * 0.2
    dn = torch.randn(E, I, H, dtype=torch.bfloat16) * 0.2
    x_h = torch.randn(1, 1, 1, H, dtype=torch.bfloat16)
    ids_h = torch.tensor([3, 11, 0, 14, 7], dtype=torch.int32)
    w_h = torch.tensor([0.35, 0.25, 0.20, 0.12, 0.08], dtype=torch.bfloat16)

    P = moe8.pack(device, gu, dn, cores_per_bank=2)
    x_dev = ttnn.from_torch(
        x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    ids_pad = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
    ids_pad[0, 0, 0, :k] = ids_h
    w_pad = torch.zeros(1, 1, 1, 32, dtype=torch.bfloat16)
    w_pad[0, 0, 0, :k] = w_h
    ids_dev = ttnn.from_torch(
        ids_pad.to(torch.uint16), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    w_dev = ttnn.from_torch(
        w_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    try:
        h_ref = moe8.gate_up(x_dev, P, ids_dev, w_dev, k, act="silu", fidelity="lofi",
                             memory_config=ttnn.L1_MEMORY_CONFIG)
        y_ref = moe8.down(h_ref, P, ids_dev, k, fidelity="lofi", memory_config=ttnn.DRAM_MEMORY_CONFIG)

        h_fast = moe_fast.gate_up_fast(
            x_dev, P, ids_dev, w_dev, k, cpb=2, kw=4, ring=2, xrows=xrows,
            fidelity="lofi", act="silu", split_last=split_last, compact=compact,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        y_fast = moe_fast.down_fast(
            h_fast, P, ids_dev, k, kw=4, ring=2, xrows=xrows,
            fidelity="lofi", compact=compact, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        hr = ttnn.to_torch(h_ref)[0, 0, 0, : k * I].float()
        hf = ttnn.to_torch(h_fast)[0, 0, 0, : k * I].float()
        yr = ttnn.to_torch(y_ref)[0, 0, 0, :H].float()
        yf = ttnn.to_torch(y_fast)[0, 0, 0, :H].float()

        if not compact:
            assert torch.equal(hr, hf)
            assert torch.equal(yr, yf)
        else:
            pcc_h = torch.corrcoef(torch.stack([hr, hf]))[0, 1].item()
            pcc_y = torch.corrcoef(torch.stack([yr, yf]))[0, 1].item()
            assert pcc_h > 0.99999, f"compact gate_up PCC={pcc_h}"
            assert pcc_y > 0.99999, f"compact down PCC={pcc_y}"

        for t in (h_ref, y_ref, h_fast, y_fast):
            ttnn.deallocate(t)
    finally:
        for t in (x_dev, ids_dev, w_dev, P["gu"], P["gu_table"], P["dn"]):
            ttnn.deallocate(t)
