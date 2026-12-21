# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tests for paged_sdpa_sink_decode (sdpa_sink.py) across single-tile and multi-tile contexts."""

import math
import os
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from attention import prep as attn_prep  # noqa: E402
from attention import sdpa_sink  # noqa: E402


def _ref_sdpa_sink(q, k, v, sinks, scale, pos, sliding_window=0):
    """FP64 reference GQA decode attention with optional per-head sinks and sliding window."""
    # q: [1, 1, H, D], k/v: [1, G, S, D], sinks: [H] or None
    H, D = q.shape[2], q.shape[3]
    G = k.shape[1]
    gqa = H // G
    end = pos + 1
    start = max(0, end - sliding_window) if sliding_window > 0 else 0
    qf = q[0, 0].reshape(G, gqa, D).double()
    kf = k[0, :, start:end, :].double()
    vf = v[0, :, start:end, :].double()
    sc = torch.einsum("ghd,gsd->ghs", qf, kf) * scale
    if sinks is not None:
        sc = torch.cat([sc, sinks.reshape(G, gqa, 1).double()], dim=-1)
        pr = torch.softmax(sc, dim=-1)[..., :-1]
    else:
        pr = torch.softmax(sc, dim=-1)
    return torch.einsum("ghs,gsd->ghd", pr, vf).reshape(1, 1, 1, H * D)


@pytest.mark.skipif(
    os.environ.get("TENSIX_RUN_SILICON", "0") != "1",
    reason="silicon test (set TENSIX_RUN_SILICON=1 on a TT host)",
)
@pytest.mark.parametrize("seq_len", [31, 73, 133])
@pytest.mark.parametrize("with_sinks", [True, False])
def test_sdpa_sink_multitile_and_prep_no_qknorm(device, seq_len, with_sinks):
    """Verify attention_prep(q_norm=False, k_norm=False) + paged_sdpa_sink_decode at seq_len=31, 73, 133."""
    import ttnn

    dev = device
    torch.manual_seed(100 + seq_len)
    H, G, D, blocks = 64, 8, 64, 16
    scale = 1.0 / math.sqrt(D)
    sinks_h = (torch.randn(H, dtype=torch.bfloat16) * 5.0 + 3.0) if with_sinks else None
    sinks_p = sdpa_sink.pack_sinks(dev, sinks_h, G) if with_sinks else None

    k_all = torch.randn(1, G, blocks * 32, D, dtype=torch.bfloat16) * 0.5
    v_all = torch.randn(1, G, blocks * 32, D, dtype=torch.bfloat16) * 0.5
    k_paged = k_all.reshape(1, G, blocks, 32, D).squeeze(0).permute(1, 0, 2, 3).contiguous()
    v_paged = v_all.reshape(1, G, blocks, 32, D).squeeze(0).permute(1, 0, 2, 3).contiguous()
    k_dev = ttnn.from_torch(
        k_paged, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    v_dev = ttnn.from_torch(
        v_paged, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    pt = ttnn.from_torch(
        torch.arange(blocks, dtype=torch.int32).reshape(1, blocks),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
    )

    # Decode token at pos = seq_len via attention_prep with q_norm=False, k_norm=False
    qkv_h = torch.randn(1, 1, 1, (H + 2 * G) * D, dtype=torch.bfloat16) * 1.5
    cos_h = torch.ones(1, 1, 1, D, dtype=torch.bfloat16)
    sin_h = torch.zeros(1, 1, 1, D, dtype=torch.bfloat16)
    qkv_t = ttnn.from_torch(
        qkv_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    cos_t = ttnn.from_torch(
        cos_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    sin_t = ttnn.from_torch(
        sin_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    cur_t = ttnn.from_torch(
        torch.tensor([seq_len], dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
    )

    q_t, _, _, _ = attn_prep.attention_prep(
        qkv_t,
        cos_t,
        sin_t,
        None,
        None,
        heads=H,
        kv_heads=G,
        head_dim=D,
        rotary_dim=D,
        q_norm=False,
        k_norm=False,
        heads_per_core=2,
        cache=dict(k=k_dev, v=v_dev, pos=cur_t, page_table=pt),
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    q_ref = qkv_h[0, 0, 0, : H * D].reshape(1, 1, H, D)
    k_all[:, :, seq_len : seq_len + 1, :] = qkv_h[0, 0, 0, H * D : (H + G) * D].reshape(1, G, 1, D)
    v_all[:, :, seq_len : seq_len + 1, :] = qkv_h[0, 0, 0, (H + G) * D :].reshape(1, G, 1, D)

    q_got = ttnn.to_torch(q_t)[:, :, :H, :]
    assert (q_got.float() - q_ref.float()).abs().max().item() < 1e-2

    for win, sp in ((0, 1), (0, 8), (0, 12), (128, 1)):
        o_t = sdpa_sink.paged_sdpa_sink_decode(
            q_t,
            k_dev,
            v_dev,
            cur_t,
            pt,
            heads=H,
            kv_heads=G,
            head_dim=D,
            scale=scale,
            sinks=sinks_p,
            sliding_window=win,
            splits=sp,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        got = ttnn.to_torch(o_t).double()
        ref = _ref_sdpa_sink(q_ref, k_all, v_all, sinks_h, scale, seq_len, sliding_window=win)
        diff = (got - ref).abs().max().item()
        gx, rx = got.reshape(-1), ref.reshape(-1)
        pcc = float(
            ((gx - gx.mean()) * (rx - rx.mean())).sum()
            / ((gx - gx.mean()).norm() * (rx - rx.mean()).norm())
        )
        assert pcc > 0.9995 and diff < 0.05, f"seq_len={seq_len} win={win} sp={sp}: diff={diff} pcc={pcc}"
        ttnn.deallocate(o_t)
    for t in (q_t, qkv_t, cos_t, sin_t, cur_t, pt, k_dev, v_dev):
        ttnn.deallocate(t)
    if sinks_p is not None:
        ttnn.deallocate(sinks_p)


@pytest.mark.skipif(
    os.environ.get("TENSIX_RUN_SILICON", "0") != "1",
    reason="silicon test (set TENSIX_RUN_SILICON=1 on a TT host)",
)
def test_sdpa_sink_splits2_asymmetric_and_long_4096(device):
    """Verify Split-K merge accumulates across splits (90% mass in split 0) and holds precision at T=4096."""
    import ttnn

    dev = device
    torch.manual_seed(777)
    H, G, D, blocks = 64, 8, 64, 128  # 4096 positions
    scale = 1.0 / math.sqrt(D)
    sinks_h = torch.randn(H, dtype=torch.bfloat16) * 2.0
    sinks_p = sdpa_sink.pack_sinks(dev, sinks_h, G)

    q_h = torch.randn(1, 1, H, D, dtype=torch.bfloat16) * 0.5
    k_all = torch.randn(1, G, blocks * 32, D, dtype=torch.bfloat16) * 0.3
    v_all = torch.randn(1, G, blocks * 32, D, dtype=torch.bfloat16) * 0.5
    # Put dominant keys in block 0 so split 0 holds >90% of attention mass while split 1 holds ~10%
    k_all[:, :, 5, :] = q_h[0, 0, :: (H // G), :] * 3.0
    v_all[:, :, 5, :] = 1.5

    k_paged = k_all.reshape(1, G, blocks, 32, D).squeeze(0).permute(1, 0, 2, 3).contiguous()
    v_paged = v_all.reshape(1, G, blocks, 32, D).squeeze(0).permute(1, 0, 2, 3).contiguous()
    q_t = ttnn.from_torch(q_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    k_dev = ttnn.from_torch(k_paged, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v_dev = ttnn.from_torch(v_paged, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pt = ttnn.from_torch(
        torch.arange(blocks, dtype=torch.int32).reshape(1, blocks),
        dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
    )

    for pos, sp in ((15, 8), (63, 2), (4095, 8)):
        cur_t = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        o_t = sdpa_sink.paged_sdpa_sink_decode(
            q_t, k_dev, v_dev, cur_t, pt,
            heads=H, kv_heads=G, head_dim=D, scale=scale,
            sinks=sinks_p, sliding_window=0, splits=sp,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        got = ttnn.to_torch(o_t).double()
        ref = _ref_sdpa_sink(q_h, k_all, v_all, sinks_h, scale, pos, sliding_window=0)
        diff = (got - ref).abs().max().item()
        gx, rx = got.reshape(-1), ref.reshape(-1)
        pcc = float(((gx - gx.mean()) * (rx - rx.mean())).sum() / ((gx - gx.mean()).norm() * (rx - rx.mean()).norm()))
        assert pcc > 0.999 and diff < 0.05, f"pos={pos} sp={sp}: diff={diff} pcc={pcc}"
        ttnn.deallocate(o_t)
        ttnn.deallocate(cur_t)
    for t in (q_t, k_dev, v_dev, pt, sinks_p):
        ttnn.deallocate(t)


@pytest.mark.skipif(
    os.environ.get("TENSIX_RUN_SILICON", "0") != "1",
    reason="silicon test (set TENSIX_RUN_SILICON=1 on a TT host)",
)
@pytest.mark.parametrize("H,G,D,sp", [(8, 1, 512, 8), (32, 2, 128, 8), (32, 4, 64, 16)])
def test_sdpa_sink_stage2_d_splits(device, H, G, D, sp):
    """Verify Stage-2 D-split merge matches FP64 reference for low-kv_heads large-head_dim shapes."""
    import ttnn

    dev = device
    torch.manual_seed(900 + D)
    blocks, pos = 8, 211
    scale = 1.0 / math.sqrt(D)
    q_h = torch.randn(1, 1, H, D, dtype=torch.bfloat16) * 0.4
    k_all = torch.randn(1, G, blocks * 32, D, dtype=torch.bfloat16) * 0.4
    v_all = torch.randn(1, G, blocks * 32, D, dtype=torch.bfloat16) * 0.4
    k_paged = k_all.reshape(1, G, blocks, 32, D).squeeze(0).permute(1, 0, 2, 3).contiguous()
    v_paged = v_all.reshape(1, G, blocks, 32, D).squeeze(0).permute(1, 0, 2, 3).contiguous()
    q_t = ttnn.from_torch(q_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    k_dev = ttnn.from_torch(k_paged, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v_dev = ttnn.from_torch(v_paged, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    pt = ttnn.from_torch(
        torch.arange(blocks, dtype=torch.int32).reshape(1, blocks),
        dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev,
    )
    cur_t = ttnn.from_torch(torch.tensor([pos], dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    o_t = sdpa_sink.paged_sdpa_sink_decode(
        q_t, k_dev, v_dev, cur_t, pt,
        heads=H, kv_heads=G, head_dim=D, scale=scale,
        sinks=None, sliding_window=0, splits=sp,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    got = ttnn.to_torch(o_t).double()
    ref = _ref_sdpa_sink(q_h, k_all, v_all, None, scale, pos, sliding_window=0)
    diff = (got - ref).abs().max().item()
    gx, rx = got.reshape(-1), ref.reshape(-1)
    pcc = float(((gx - gx.mean()) * (rx - rx.mean())).sum() / ((gx - gx.mean()).norm() * (rx - rx.mean()).norm()))
    assert pcc > 0.9995 and diff < 0.05, f"H={H} G={G} D={D} sp={sp}: diff={diff} pcc={pcc}"
    for t in (o_t, cur_t, pt, k_dev, v_dev, q_t):
        ttnn.deallocate(t)


@pytest.mark.skipif(
    os.environ.get("TENSIX_RUN_SILICON", "0") != "1",
    reason="silicon test (set TENSIX_RUN_SILICON=1 on a TT host)",
)
def test_sdpa_sink_three_independent_pages(device):
    """With uniform attention each of three active splits supplies a separate output lane."""
    import ttnn

    def upload(host, tiled=True):
        return ttnn.from_torch(
            host,
            device=device,
            dtype=ttnn.bfloat16 if tiled else ttnn.int32,
            layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    q = upload(torch.zeros(1, 1, 8, 64))
    k = upload(torch.zeros(3, 1, 32, 64))
    values = torch.zeros(3, 1, 32, 64)
    for i, value in enumerate((3.0, -6.0, 9.0)):
        values[i, :, :, i::3] = value
    v = upload(values)
    pos = upload(torch.tensor([95], dtype=torch.int32), False)
    table = upload(torch.arange(3, dtype=torch.int32).reshape(1, 3), False)
    expected = values.mean(dim=(0, 1, 2)).expand(8, 64)
    for splits in (3, 5, 3):
        out = sdpa_sink.paged_sdpa_sink_decode(
            q,
            k,
            v,
            pos,
            table,
            heads=8,
            kv_heads=1,
            head_dim=64,
            scale=0.125,
            splits=splits,
        )
        torch.testing.assert_close(
            ttnn.to_torch(out).float().reshape(8, 64), expected, atol=0.01, rtol=0
        )
        ttnn.deallocate(out)
    for t in (q, k, v, pos, table):
        ttnn.deallocate(t)


@pytest.mark.skipif(
    os.environ.get("TENSIX_RUN_SILICON", "0") != "1",
    reason="silicon test (set TENSIX_RUN_SILICON=1 on a TT host)",
)
@pytest.mark.parametrize("splits", [1, 8])
def test_sdpa_sink_rising_max_keeps_unit_mass(device, splits):
    """Scores rise with position, so the running max grows in every block. With V = 1 the output is
    a convex combination of ones and must stay 1; a rescale factor that differs between the numerator
    and l drifts it once per block."""
    import ttnn

    blocks, H, D = 128, 8, 64
    t = blocks * 32
    c = (0.5 * torch.arange(t, dtype=torch.float64) / t).to(torch.bfloat16)
    k_rows = c.reshape(t, 1).expand(t, D)
    k_paged = k_rows.reshape(blocks, 1, 32, D).contiguous()
    v_paged = torch.ones(blocks, 1, 32, D, dtype=torch.bfloat16)

    def upload(host, tiled=True):
        return ttnn.from_torch(
            host,
            device=device,
            dtype=ttnn.bfloat16 if tiled else ttnn.int32,
            layout=ttnn.TILE_LAYOUT if tiled else ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    q = upload(torch.ones(1, 1, H, D, dtype=torch.bfloat16))
    k = upload(k_paged)
    v = upload(v_paged)
    pos = upload(torch.tensor([t - 1], dtype=torch.int32), False)
    table = upload(torch.arange(blocks, dtype=torch.int32).reshape(1, blocks), False)
    out = sdpa_sink.paged_sdpa_sink_decode(
        q, k, v, pos, table, heads=H, kv_heads=1, head_dim=D, scale=1.0 / math.sqrt(D), splits=splits
    )
    got = ttnn.to_torch(out).float().reshape(H, D)
    err = (got - 1.0).abs().max().item()
    assert err <= 2.0**-7, f"splits={splits}: max |out - 1| = {err} (mean {got.mean().item()})"
    for x in (out, q, k, v, pos, table):
        ttnn.deallocate(x)
