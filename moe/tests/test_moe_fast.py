# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device parity tests for moe/moe_fast.py against moe/moe8.py on Wormhole / Blackhole (or ttsim)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ttnn = pytest.importorskip("ttnn")

from moe import moe8, moe_fast, moe_relu2  # noqa: E402


@pytest.mark.parametrize("compact,split_last,xrows", [(False, False, 0), (True, True, 1), (False, False, 2), (True, True, 2)])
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


def test_moe_fast_swiglu_oai_bias_and_relu2(device):
    torch.manual_seed(123)
    E, H, I, k = 8, 512, 256, 4
    gu = torch.randn(E, H, 2 * I, dtype=torch.bfloat16) * 0.2
    dn = torch.randn(E, I, H, dtype=torch.bfloat16) * 0.2
    gb = torch.randn(E, 2 * I, dtype=torch.bfloat16) * 0.1
    x_h = torch.randn(1, 1, 1, H, dtype=torch.bfloat16)
    ids_h = torch.tensor([2, 5, 0, 7], dtype=torch.int32)
    w_h = torch.tensor([0.4, 0.3, 0.2, 0.1], dtype=torch.bfloat16)

    P = moe8.pack(device, gu, dn, cores_per_bank=2, gu_bias=gb, kblock=True)
    up_w = torch.randn(E, H, I, dtype=torch.bfloat16) * 0.2
    Pr = moe_relu2.pack_relu2(device, up_w, dn, cores_per_bank=2)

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
        h_ref = moe8.gate_up(
            x_dev, P, ids_dev, w_dev, k, act="swiglu_oai", fidelity="hifi3", memory_config=ttnn.L1_MEMORY_CONFIG
        )
        h_fast = moe_fast.gate_up_fast(
            x_dev, P, ids_dev, w_dev, k, cpb=2, kw=4, ring=2, xrows=2,
            fidelity="hifi3", act="swiglu_oai", memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        hr = ttnn.to_torch(h_ref)[0, 0, 0, : k * I].float()
        hf = ttnn.to_torch(h_fast)[0, 0, 0, : k * I].float()
        assert torch.equal(hr, hf), f"swiglu_oai max diff={(hr - hf).abs().max().item()}"

        u_ref = moe_relu2.up_relu2_fast(
            x_dev, Pr, ids_dev, w_dev, k, cpb=2, kw=4, ring=1, xrows=0,
            fidelity="hifi3", memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        u_fast = moe_relu2.up_relu2_fast(
            x_dev, Pr, ids_dev, w_dev, k, cpb=2, kw=4, ring=1, xrows=2,
            fidelity="hifi3", memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        ur = ttnn.to_torch(u_ref)[0, 0, 0, : k * I].float()
        uf = ttnn.to_torch(u_fast)[0, 0, 0, : k * I].float()
        assert torch.equal(ur, uf), f"up_relu2 xrows=2 max diff={(ur - uf).abs().max().item()}"

        # Also compare up_relu2_fast against FP32 torch reference to verify fused relu2 * w math.
        ref_parts = []
        xv = x_h[0, 0, 0].float()
        for s in range(k):
            ei = int(ids_h[s].item())
            z = torch.relu(xv @ up_w[ei].float())
            ref_parts.append((z * z) * float(w_h[s].item()))
        u_pt = torch.cat(ref_parts, dim=0)
        pcc = torch.corrcoef(torch.stack([u_pt, uf]))[0, 1].item()
        assert pcc > 0.99, f"up_relu2 vs torch PCC={pcc}"

        for t in (h_ref, h_fast, u_ref, u_fast):
            ttnn.deallocate(t)
    finally:
        for t in (x_dev, ids_dev, w_dev, P["gu"], P["gu_table"], P["dn"], Pr["up"], Pr["up_table"], Pr["dn"]):
            ttnn.deallocate(t)


def test_moe_fast_down_prime_it_tail(device):
    """down_fast must support non-dividing kw (e.g. prime I//32=29 with kw=6,8) bit-identically to kw=1."""
    torch.manual_seed(77)
    E, H, I, k = 12, 512, 928, 6  # I//32 = 29 (prime)
    up_w = torch.randn(E, H, I, dtype=torch.bfloat16) * 0.15
    dn_w = torch.randn(E, I, H, dtype=torch.bfloat16) * 0.15
    h_host = torch.randn(1, 1, 1, k * I, dtype=torch.bfloat16) * 0.5
    ids_h = torch.tensor([1, 4, 7, 9, 0, 11], dtype=torch.int32)

    P = moe_relu2.pack_relu2(device, up_w, dn_w, cores_per_bank=2)
    h_dev = ttnn.from_torch(
        h_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    ids_pad = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
    ids_pad[0, 0, 0, :k] = ids_h
    ids_dev = ttnn.from_torch(
        ids_pad.to(torch.uint16), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    try:
        y_ref = moe_fast.down_fast(
            h_dev, P, ids_dev, k, kw=1, ring=2, share=0.5, xrows=2, fidelity="hifi3",
            compact=False, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        yr = ttnn.to_torch(y_ref)[0, 0, 0, :H].float()
        ttnn.deallocate(y_ref)
        for kw in (5, 6, 8):
            for share in (1.0, 0.5):
                for compact in (False, True):
                    y_got = moe_fast.down_fast(
                        h_dev, P, ids_dev, k, kw=kw, ring=2, share=share, xrows=2, fidelity="hifi3",
                        compact=compact, memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                    yg = ttnn.to_torch(y_got)[0, 0, 0, :H].float()
                    ttnn.deallocate(y_got)
                    assert torch.equal(yr, yg), f"prime IT=29 kw={kw} share={share} compact={compact}: max_diff={(yr - yg).abs().max().item()}"
    finally:
        for t in (h_dev, ids_dev, P["up"], P["up_table"], P["dn"]):
            ttnn.deallocate(t)
