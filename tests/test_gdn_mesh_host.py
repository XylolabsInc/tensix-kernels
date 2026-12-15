# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for multi-chip mesh sharding in gated_delta conv tap packers."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
GDN_DIR = ROOT / "gated_delta"


def _fake_ttnn(shard_map):
    captured = {}

    class _ShardMapper:
        def __init__(self, device, dim):
            self.device = device
            self.dim = dim

    def from_torch(t, **kw):
        captured["tensor"] = t.clone()
        captured["kw"] = kw
        return SimpleNamespace(host=t, kw=kw)

    fake = SimpleNamespace(
        bfloat16="BF16",
        float32="FP32",
        TILE_LAYOUT="TILE",
        DRAM_MEMORY_CONFIG="DRAM", UnpackToDestMode=SimpleNamespace(Default="DEF", UnpackToDestFp32="FP32"),
        ShardTensorToMesh=_ShardMapper,
        get_device_tensors=lambda t: shard_map[id(t)],
        to_torch=lambda dt: dt,
        from_torch=from_torch,
    )
    return fake, captured


def test_gdn_verify_fold_taps_shards_each_chip():
    sys.path.insert(0, str(GDN_DIR))
    taps = [object() for _ in range(4)]
    # 4 chips, each with 64 channels (2 tiles), distinct per chip and tap
    shard_map = {
        id(taps[k]): [torch.full((1, 1, 64), float(10 * r + k + 1)) for r in range(4)]
        for k in range(4)
    }
    fake, captured = _fake_ttnn(shard_map)
    dev = SimpleNamespace(get_num_devices=lambda: 4)
    with patch.dict(sys.modules, {"ttnn": fake}):
        sys.modules.pop("gdn_verify", None)
        sys.modules.pop("gdn_scan", None)
        gv = importlib.import_module("gdn_verify")
        gv._FOLD_TAPS.clear()
        out = gv._fold_taps(dev, taps, None, [[0, 1]])
    assert out is not None
    host = captured["tensor"]
    assert host.shape == (4 * 5, 32, 32)
    assert captured["kw"]["mesh_mapper"].dim == 0
    for r in range(4):
        for k in range(4):
            val = float(host[r * 5 + k, 0, 0])
            assert val == float(10 * r + k + 1), f"chip {r} tap {k}: got {val}"


def test_gdn_conv_packed_shards_each_chip():
    sys.path.insert(0, str(GDN_DIR))
    taps = [object() for _ in range(4)]
    shard_map = {
        id(taps[k]): [torch.full((1, 1, 64), float(100 * r + k + 1)) for r in range(4)]
        for k in range(4)
    }
    fake, captured = _fake_ttnn(shard_map)
    dev = SimpleNamespace(get_num_devices=lambda: 4)
    with patch.dict(sys.modules, {"ttnn": fake}):
        sys.modules.pop("gdn_conv", None)
        gc = importlib.import_module("gdn_conv")
        gc._PACKED.clear()
        packed, first = gc._packed(dev, taps, None, 64, [(None, 0, 2)])
    assert first == [0]
    host = captured["tensor"]
    assert host.shape == (4 * 5, 32, 32)
    assert captured["kw"]["mesh_mapper"].dim == 0
    for r in range(4):
        for k in range(4):
            assert float(host[r * 5 + k, 0, 0]) == float(100 * r + k + 1)


def test_gdn_pconv_wrep_and_gconsts_shard_each_chip():
    sys.path.insert(0, str(GDN_DIR))
    taps = [object() for _ in range(4)]
    shard_map = {
        id(taps[k]): [torch.full((1, 1, 64), float(20 * r + k + 1), dtype=torch.bfloat16) for r in range(4)]
        for k in range(4)
    }
    db_o, an_o = object(), object()
    shard_map[id(db_o)] = [torch.full((1, 1, 32), float(r + 1), dtype=torch.bfloat16) for r in range(4)]
    shard_map[id(an_o)] = [torch.full((1, 1, 32), float(-(r + 1)), dtype=torch.bfloat16) for r in range(4)]
    fake, captured = _fake_ttnn(shard_map)
    dev = SimpleNamespace(get_num_devices=lambda: 4)
    with patch.dict(sys.modules, {"ttnn": fake}):
        sys.modules.pop("gdn_pconv", None)
        gp = importlib.import_module("gdn_pconv")
        gp._WREP.clear()
        gp._GCONSTS.clear()
        gp._wrep(dev, taps, 64)
        wrep = captured["tensor"]
        assert wrep.shape == (4 * 4 * 32, 64)
        assert captured["kw"]["mesh_mapper"].dim == 0
        for r in range(4):
            assert float(wrep[r * 128, 0]) == float(20 * r + 1)
        gp._gconsts(dev, db_o, an_o, 8, 0)
        gc = captured["tensor"]
        assert gc.shape == (4 * 4 * 32, 32)
        assert captured["kw"]["mesh_mapper"].dim == 0
        for r in range(4):
            assert float(gc[r * 128, 0]) == float(r + 1)
            assert float(gc[r * 128 + 32, 0]) == float(-(r + 1))
