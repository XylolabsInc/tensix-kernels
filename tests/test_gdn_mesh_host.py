# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for multi-chip mesh sharding in gated_delta conv tap packers."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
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


@pytest.mark.parametrize("chips, split", [(1, False), (2, True), (4, True)])
def test_prepared_decode_matches_rank_pages_and_programs(monkeypatch, chips, split):
    from collections import defaultdict
    from unittest.mock import MagicMock

    monkeypatch.syspath_prepend(str(GDN_DIR))
    monkeypatch.setenv("GDN_FOLD_SPLIT", str(int(split)))
    h, hv, k = 8 // chips, 16 // chips, 128
    width = (2 * h + hv) * k
    w = torch.randn(chips * width, 4, generator=torch.Generator().manual_seed(42))
    dev = SimpleNamespace(
        get_num_devices=lambda: chips,
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
    )
    fake = MagicMock()
    fake.bfloat16, fake.float32, fake.TILE_LAYOUT = "bf16", "fp32", "tile"
    fake.CoreCoord.side_effect = lambda x, y: SimpleNamespace(x=x, y=y)
    fake.get_dram_alignment.return_value = 64
    fake.get_memory_view.return_value.largest_contiguous_bytes_free_per_bank = 1400000
    fake.RuntimeArgs.side_effect = lambda: defaultdict(dict)
    for name in (
        "CBDescriptor",
        "KernelDescriptor",
        "ComputeConfigDescriptor",
        "ProgramDescriptor",
    ):
        getattr(fake, name).side_effect = lambda **kw: SimpleNamespace(**kw)
    fake.TensorAccessorArgs.side_effect = lambda t: SimpleNamespace(
        get_compile_time_args=lambda: [t.dtype]
    )

    def tensor(shape, dtype="bf16", address=1024):
        return SimpleNamespace(
            shape=shape,
            padded_shape=(*shape[:-2], 32, shape[-1]),
            layout="tile",
            dtype=dtype,
            buffer_address=lambda: address,
            device=lambda: dev,
        )

    def upload(host, **kw):
        out = tensor(host.shape, kw["dtype"], 2048)
        out.pages = host.bfloat16()
        return out

    fake.from_torch.side_effect = upload
    fake.allocate_tensor_on_device.side_effect = lambda *a: tensor((1, 1, hv * k))
    with patch.dict(sys.modules, {"ttnn": fake}):
        for name in ("gdn_verify", "gdn_scan", "gdn_decode"):
            sys.modules.pop(name, None)
        gd = importlib.import_module("gdn_decode")
        gv = gd.gdn_verify
        state = tensor((1, hv, k, k), "fp32")
        hist = tensor((1, 3, width))
        args = tensor((1, 1, width)), tensor((1, 1, 32)), tensor((1, 1, 32)), state
        kw = {
            "num_heads": h,
            "num_v_heads": hv,
            "cols": (0, h * 4, h * 8),
            "gate": tensor((1, 1, hv * k)),
            "norm_weight": tensor((1, 1, k)),
            "raw_gates": ([-1.0] * hv, [0.25] * hv),
        }
        taps = [tensor((1, 1, width)) for _ in range(4)]
        for j, t in enumerate(taps):
            t.data = w[:, j].bfloat16().reshape(chips, 1, width)
        fake.to_torch.side_effect = lambda t: t.data if hasattr(t, "data") else t
        fake.get_device_tensors.side_effect = lambda t: list(t.data.unbind(0))
        legacy = hist, taps, None, None
        gd.gated_delta_decode(*args, conv=legacy, **kw)
        ref = fake.generic_op.call_args.args[1]
        prepared = gd.prepare_folded_decode(
            dev, state, hist, w, num_heads=h, mesh_chips=chips
        )
        original = gv._fold_taps(dev, taps, None, prepared.chans)
        assert torch.equal(
            original.pages.view(torch.int16), prepared.packed.pages.view(torch.int16)
        )
        assert len(prepared.plan) == (hv if split else h)
        assert gv.fast_calls == 1

        def forbidden(*a, **kw):
            pytest.fail("device query or transfer during decode")

        for op in (
            "to_torch",
            "get_device_tensors",
            "from_torch",
            "get_memory_view",
            "get_dram_alignment",
        ):
            getattr(fake, op).side_effect = forbidden
        dev.compute_with_storage_grid_size = dev.get_num_devices = forbidden
        for _ in range(2):
            gd.gated_delta_decode(*args, conv=prepared, decode_l1_bytes=1400000, **kw)
            actual = fake.generic_op.call_args.args[1]
            assert [c.total_size for c in actual.cbs] == [c.total_size for c in ref.cbs]
            for a, b in zip(actual.kernels, ref.kernels, strict=True):
                assert a.kernel_source == b.kernel_source
                assert a.compile_time_args == b.compile_time_args
                assert a.runtime_args == b.runtime_args
            config = actual.kernels[2].config
            assert config.math_fidelity == fake.MathFidelity.HiFi4
            assert config.fp32_dest_acc_en and not config.math_approx_mode
        with pytest.raises(ValueError, match="does not match"):
            gd.gated_delta_decode(
                *args[:3], tensor(state.shape, "fp32"), conv=prepared, **kw
            )
        with pytest.raises(ValueError, match="positive L1"):
            gd.gated_delta_decode(*args, conv=prepared, **kw)
        with pytest.raises(ValueError, match="margin"):
            gd.gated_delta_decode(*args, conv=prepared, decode_l1_bytes=1024, **kw)
        assert fake.generic_op.call_count == 3
