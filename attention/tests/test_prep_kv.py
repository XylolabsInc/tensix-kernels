# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device parity tests for attention/prep_kv.py on Wormhole / Blackhole (or ttsim)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ttnn = pytest.importorskip("ttnn")

from attention import prep_kv  # noqa: E402


def _ref_rms_rope(x, w, cos, sin, eps, rotary_dim):
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * r * w.float()
    half = rotary_dim // 2
    y_rot = y[..., :rotary_dim]
    y_pass = y[..., rotary_dim:]
    rot = y_rot * cos.float() + torch.cat([-y_rot[..., half:], y_rot[..., :half]], dim=-1) * sin.float()
    return torch.cat([rot, y_pass], dim=-1)


@pytest.mark.parametrize("fused,batch4", [(True, True), (False, False)])
def test_attn_prep_kv_matches_reference(device, fused, batch4):
    torch.manual_seed(101 + int(fused) * 13 + int(batch4))
    heads, kv_heads, head_dim, rotary_dim = 8, 2, 128, 64
    block_size, blocks, pos_val = 64, 4, 37
    eps = 1e-6

    q_h = torch.randn(heads, head_dim, dtype=torch.bfloat16)
    g_h = torch.randn(heads, head_dim, dtype=torch.bfloat16)
    k_h = torch.randn(kv_heads, head_dim, dtype=torch.bfloat16)
    v_h = torch.randn(kv_heads, head_dim, dtype=torch.bfloat16)
    qw_h = torch.randn(head_dim, dtype=torch.bfloat16) * 0.5 + 1.0
    kw_h = torch.randn(head_dim, dtype=torch.bfloat16) * 0.5 + 1.0
    ang = torch.randn(rotary_dim, dtype=torch.float32)
    cos_h = torch.cos(ang).to(torch.bfloat16)
    sin_h = torch.sin(ang).to(torch.bfloat16)

    q_ref = _ref_rms_rope(q_h, qw_h, cos_h, sin_h, eps, rotary_dim)
    k_ref = _ref_rms_rope(k_h, kw_h, cos_h, sin_h, eps, rotary_dim)

    if fused:
        raw = torch.cat([q_h.reshape(-1), g_h.reshape(-1), k_h.reshape(-1), v_h.reshape(-1)])
        q_src = ttnn.from_torch(
            raw.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        kv_src = None
    else:
        qg = torch.cat([q_h.reshape(-1), g_h.reshape(-1)])
        kv = torch.cat([k_h.reshape(-1), v_h.reshape(-1)])
        q_src = ttnn.from_torch(
            qg.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        kv_src = ttnn.from_torch(
            kv.reshape(1, 1, 1, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=ttnn.L1_MEMORY_CONFIG,
        )

    qw_t = ttnn.from_torch(
        qw_h.reshape(1, 1, 1, head_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    kw_t = ttnn.from_torch(
        kw_h.reshape(1, 1, 1, head_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    cos_t = ttnn.from_torch(
        cos_h.reshape(1, 1, 1, rotary_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    sin_t = ttnn.from_torch(
        sin_h.reshape(1, 1, 1, rotary_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    cache_k_init = torch.randn(blocks, kv_heads, block_size, head_dim, dtype=torch.bfloat16) * 0.1
    cache_v_init = torch.randn(blocks, kv_heads, block_size, head_dim, dtype=torch.bfloat16) * 0.1
    cache_k = ttnn.from_torch(
        cache_k_init, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    cache_v = ttnn.from_torch(
        cache_v_init, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pos_t = ttnn.from_torch(
        torch.tensor([pos_val], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    pt_h = torch.tensor([[2, 0, 3, 1]], dtype=torch.int32)
    pt_t = ttnn.from_torch(
        pt_h, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    try:
        q_out, g_out = prep_kv.attn_prep_kv(
            q_src, qw_t, kw_t, cos_t, sin_t, cache_k, cache_v, pos_t, pt_t,
            kv_src=kv_src, eps=eps, heads=heads, kv_heads=kv_heads,
            head_dim=head_dim, rotary_dim=rotary_dim, q_then_gate=True,
            gate_cores=4, batch4=batch4,
        )
        qo = ttnn.to_torch(q_out)[0, 0, :heads, :head_dim].float()
        go = ttnn.to_torch(g_out)[0, 0, 0, : heads * head_dim].to(torch.bfloat16)
        ck = ttnn.to_torch(cache_k).float()
        cv = ttnn.to_torch(cache_v).float()

        blk = int(pt_h[0, pos_val // block_size].item())
        slot = pos_val % block_size

        q_pcc = torch.corrcoef(torch.stack([qo.flatten(), q_ref.flatten()]))[0, 1].item()
        k_pcc = torch.corrcoef(torch.stack([ck[blk, :, slot, :].flatten(), k_ref.flatten()]))[0, 1].item()
        v_pcc = torch.corrcoef(torch.stack([cv[blk, :, slot, :].flatten(), v_h.float().flatten()]))[0, 1].item()
        assert q_pcc > 0.9999, f"Q PCC={q_pcc}"
        assert k_pcc > 0.999, f"K BFP8 PCC={k_pcc}"
        assert v_pcc > 0.999, f"V BFP8 PCC={v_pcc}"
        assert torch.equal(go, g_h.reshape(-1)), "gate copy must be bit-exact"

        # Untouched cache row must stay bit-identical to initial BFP8 values.
        other_slot = (slot + 1) % block_size
        k_init_b8 = ttnn.to_torch(
            ttnn.from_torch(
                cache_k_init, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT,
                device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        assert torch.equal(ck[blk, :, other_slot, :], k_init_b8[blk, :, other_slot, :].float())
        ttnn.deallocate(q_out)
        ttnn.deallocate(g_out)
    finally:
        for t in (q_src, qw_t, kw_t, cos_t, sin_t, cache_k, cache_v, pos_t, pt_t):
            ttnn.deallocate(t)
        if kv_src is not None:
            ttnn.deallocate(kv_src)
