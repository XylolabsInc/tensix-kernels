# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Wave 4 kernel features:
- moe8 BFP8_b tile packing/unpacking, cache metadata, and repack_down
- moe_fast cache key separation between BFP4_b and BFP8_b
- moe_grouped act="relu2" layout & pack checks
- fast_linear mesh_chips sharding/replication & output topology update
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dense_reader import fast_linear  # noqa: E402
from moe import moe8, moe_grouped, moe_relu2  # noqa: E402


def test_moe8_bfp8_tiles_matches_fast_linear_and_roundtrips():
    torch.manual_seed(42)
    w = (torch.randn(64, 96) * 0.5).to(torch.bfloat16)
    tiles = moe8.bfp8_tiles(w, kblock=False)
    assert tiles.shape == (2, 3, 1088)
    assert tiles.dtype == np.uint8

    # Must match fast_linear._pack_tiles_nk bit-for-bit on transposed [N, K]
    fl_tiles = fast_linear._pack_tiles_nk(w.T.contiguous(), ttnn.bfloat8_b).numpy()
    assert np.array_equal(tiles, fl_tiles)

    # Values round-trip exactly on the BFP8 grid (idempotent second pack)
    vals = moe8.bfp8_values(tiles, kblock=False).transpose(0, 2, 1, 3).reshape(64, 96)
    assert np.allclose(vals, w.float().numpy(), atol=2e-2, rtol=2e-2)
    tiles2 = moe8.bfp8_tiles(vals, kblock=False)
    assert np.array_equal(tiles, tiles2)

    # kblock=True round-trip
    tk = moe8.bfp8_tiles(w, kblock=True)
    vk = moe8.bfp8_values(tk, kblock=True).transpose(0, 2, 1, 3).reshape(64, 96)
    assert np.array_equal(tk, moe8.bfp8_tiles(vk, kblock=True))


def test_moe8_bfp8_pack_host_cache_and_repack_down(tmp_path):
    torch.manual_seed(7)
    E, H, I, banks = 4, 64, 64, 2
    gu = torch.randn(E, H, 2 * I, dtype=torch.bfloat16)
    dn = torch.randn(E, I, H, dtype=torch.bfloat16)
    bias = torch.randn(E, 2 * I, dtype=torch.bfloat16)
    cdir = tmp_path / "bfp8_cache"

    h1 = moe8.pack_host(gu, dn, banks=banks, cores_per_bank=1, cache=cdir, gu_bias=bias, dtype=ttnn.bfloat8_b)
    assert h1["dtype"] == ttnn.bfloat8_b
    assert h1["tb"] == 1088
    assert h1["dn_data"].shape == (banks, E * (I // 32) * h1["dn_width"] * 1088)

    # Cached read hits identically
    h2 = moe8.pack_host(gu, dn, banks=banks, cores_per_bank=1, cache=cdir, gu_bias=bias, dtype="bfp8")
    assert np.array_equal(h1["gu_data"], h2["gu_data"])
    assert np.array_equal(h1["dn_data"], h2["dn_data"])
    assert np.array_equal(h1["table"], h2["table"])

    # Mismatched dtype on same cache raises PackCacheMismatch
    with pytest.raises(moe8.PackCacheMismatch):
        moe8.pack_host(gu, dn, banks=banks, cores_per_bank=1, cache=cdir, gu_bias=bias, dtype=ttnn.bfloat4_b)

    # repack_down preserves exact BFP8 byte layout for new cpb
    changed = moe8.repack_down(cdir, 2)
    assert changed is True
    h3 = moe8.pack_host(gu, dn, banks=banks, cores_per_bank=2, cache=cdir, gu_bias=bias, dtype=ttnn.bfloat8_b)
    h_ref = moe8.pack_host(gu, dn, banks=banks, cores_per_bank=2, gu_bias=bias, dtype=ttnn.bfloat8_b)
    assert np.array_equal(h3["dn_data"], h_ref["dn_data"])


def test_moe_grouped_relu2_layout_and_pack_check():
    torch.manual_seed(11)
    E, H, I, banks = 8, 256, 512, 8
    up = torch.randn(E, H, I, dtype=torch.bfloat16)
    dn = torch.randn(E, I, H, dtype=torch.bfloat16)
    host = moe_relu2.pack_relu2_host(up, dn, banks=banks, cpb=1)

    fake_u8 = SimpleNamespace(dtype=ttnn.uint8)
    P = {
        "version": host["version"],
        "E": E,
        "H": H,
        "I": I,
        "banks": banks,
        "up": fake_u8,
        "up_table": SimpleNamespace(dtype=ttnn.uint32),
        "dn": fake_u8,
        "dn_cols": host["dn_cols"],
        "dn_core": host["dn_core"],
        "dn_width": host["dn_width"],
        "kblock": False,
        "tb": 576,
    }
    moe_grouped._check_pack(P, H=H, act="relu2")
    for mb in (1, 2):
        L = moe_grouped._layout(P, S=128, ks=6, E=E, mb=mb, nh=1, kw=4, kwd=4, depth=2, act="relu2")
        assert mb * L["sb"] + mb <= 8
        assert L["G"] == 1 or L["GW"] % L["sb"] == 0

    # Large I (Nemotron-3-Nano-30B-A3B shape: H=2688, I=1856, banks=8 -> G=2, GW=4)
    P_nano = dict(P, H=2688, I=1856, dn_cols=[(0, 11)] * 4 + [(44, 10)] * 4, dn_core=[[(0, 4), (4, 4), (8, 3)]] * 8, dn_width=11)
    for mb in (1, 2):
        L = moe_grouped._layout(P_nano, S=512, ks=6, E=128, mb=mb, nh=1, kw=8, kwd=8, depth=2, act="relu2")
        assert L["G"] == 2 and L["GW"] == 4
        assert mb * L["sb"] + mb <= 8
        assert L["GW"] % L["sb"] == 0


def test_fast_linear_mesh_pack_and_topology(monkeypatch):
    captured = []

    def fake_from_torch(t, **kw):
        captured.append((tuple(t.shape), kw))
        return SimpleNamespace(shape=t.shape, kw=kw)

    fake_dev = SimpleNamespace(
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
    )
    shard_sentinel = object()
    repl_sentinel = object()
    monkeypatch.setattr(fast_linear.ttnn, "from_torch", fake_from_torch)
    monkeypatch.setattr(fast_linear.ttnn, "ShardTensorToMesh", lambda dev, dim: (shard_sentinel, dim))
    monkeypatch.setattr(fast_linear.ttnn, "ReplicateTensorToMesh", lambda dev: repl_sentinel)

    # Divisible by 32 * 2 -> sharded along dim=0 with local n_out = 128
    w = torch.randn(256, 128, dtype=torch.bfloat16)
    p_split = fast_linear.pack_weight(fake_dev, w, ttnn.bfloat4_b, mesh_chips=2)
    assert p_split["mesh_split"] is True
    assert p_split["mesh_chips"] == 2
    assert p_split["n_out"] == 128
    shape_s, kw_s = captured[-1]
    assert kw_s["mesh_mapper"] == (shard_sentinel, 0)
    assert shape_s[0] % 2 == 0

    # Non-divisible by 32 * 2 -> replicated with full n_out = 96
    w_odd = torch.randn(96, 128, dtype=torch.bfloat16)
    p_repl = fast_linear.pack_weight(fake_dev, w_odd, ttnn.bfloat4_b, mesh_chips=2)
    assert p_repl["mesh_split"] is False
    assert p_repl["n_out"] == 96
    _, kw_r = captured[-1]
    assert kw_r["mesh_mapper"] is repl_sentinel

    # _fix_mesh_topology updates PlacementShard(last_dim)
    topo_calls = []
    fake_y = SimpleNamespace(
        shape=(1, 1, 1, 128),
        tensor_topology=lambda: SimpleNamespace(mesh_coords=lambda: ["c0", "c1"]),
        update_tensor_topology=lambda topo: topo_calls.append(topo),
    )
    monkeypatch.setattr(fast_linear.ttnn, "MeshShape", lambda s: ("ms", tuple(s)))
    monkeypatch.setattr(fast_linear.ttnn, "PlacementShard", lambda d: ("shard", d))
    monkeypatch.setattr(fast_linear.ttnn, "TensorTopology", lambda ms, pl, co: (ms, pl, co))
    fast_linear._fix_mesh_topology(fake_y, p_split)
    assert topo_calls == [(("ms", (2,)), [("shard", 3)], ["c0", "c1"])]
    fast_linear._fix_mesh_topology(fake_y, p_repl)
    assert len(topo_calls) == 1
