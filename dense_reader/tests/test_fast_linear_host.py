# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only (0-chip) unit tests for dense_reader/fast_linear.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dense_reader import fast_linear as fl  # noqa: E402
from moe import moe8  # noqa: E402


def test_pack_tiles_nk_bfp4_matches_moe8_bit_exact():
    torch.manual_seed(7)
    w = (torch.randn(128, 256) * 0.3).to(torch.bfloat16)
    got = fl._pack_tiles_nk(w, ttnn.bfloat4_b).numpy()
    ref = moe8.bfp4_tiles(w.T.contiguous().float())
    assert np.array_equal(got, ref)


def test_pack_tiles_nk_bfp8_roundtrip():
    torch.manual_seed(11)
    w = (torch.randn(96, 128) * 0.25).to(torch.bfloat16)
    packed = fl._pack_tiles_nk(w, ttnn.bfloat8_b)
    assert packed.shape == (4, 3, 1088)
    exps = packed[..., :64].to(torch.int32).reshape(4, 3, 4, 16, 1)
    codes = packed[..., 64:].reshape(4, 3, 4, 16, 16).to(torch.int32)
    mag = (codes & 0x7F).float()
    sgn = torch.where(((codes >> 7) == 1) & (mag != 0), -1.0, 1.0)
    vals = sgn * mag * torch.exp2((exps - 133).float())
    wt_dec = vals.reshape(4, 3, 2, 2, 16, 16).permute(0, 2, 4, 1, 3, 5).reshape(128, 96)
    max_err = (wt_dec - w.T.float()).abs().max().item()
    assert max_err < 0.02


def test_pack_tiles_nk_bf16_face_order():
    torch.manual_seed(13)
    w = (torch.randn(64, 96) * 0.5).to(torch.bfloat16)
    packed = fl._pack_tiles_nk(w, ttnn.bfloat16)
    assert packed.shape == (3, 2, 2048)
    faces = packed.view(torch.bfloat16).reshape(3, 2, 2, 2, 16, 16)
    wt_dec = faces.permute(0, 2, 4, 1, 3, 5).reshape(96, 64)
    assert torch.equal(wt_dec, w.T)


def test_choose_kw_invariants():
    for kt in (32, 64, 96, 128, 160, 448, 672):
        for sbw in (2, 4):
            for tb in (576, 1088, 2048):
                kw = fl._choose_kw(kt, sbw, tb)
                assert kw >= 1 and kt % kw == 0
                assert kw == 1 or kw * sbw * tb <= 20480


def test_kernel_sources_inline_cleanly():
    for name in ("fast_linear_reader.cpp", "fast_linear_compute.cpp", "fast_linear_writer.cpp"):
        src = fl._source(name)
        assert "kernel_main()" in src
        assert '#include "split.h"' not in src
        assert '#include "dense_ops.h"' not in src


def test_pack_weight_input_guards():
    w = torch.zeros(64, 64, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="unsupported dtype"):
        fl.pack_weight(None, w, ttnn.float32)
    with pytest.raises(ValueError, match="2D weight"):
        fl.pack_weight(None, w.unsqueeze(0), ttnn.bfloat4_b)
    with pytest.raises(ValueError, match="in % 32 == 0"):
        fl.pack_weight(None, torch.zeros(64, 48), ttnn.bfloat4_b)
    with pytest.raises(ValueError, match="glu_up shape"):
        fl.pack_weight(None, w, ttnn.bfloat4_b, glu_up=torch.zeros(32, 64))


def test_prefill_kernel_sources_inline_cleanly():
    for name in (
        "fast_linear_prefill_reader.cpp",
        "fast_linear_prefill_compute.cpp",
        "fast_linear_prefill_writer.cpp",
    ):
        src = fl._source(name)
        assert "kernel_main()" in src
        assert '#include "dense_ops.h"' not in src


def test_choose_prefill_config_invariants():
    class FakeDev:
        def compute_with_storage_grid_size(self):
            class G:
                x, y = 11, 10
            return G()

    dev = FakeDev()
    for bank_nsb, kt, sbw, dt, tb in (
        (6, 128, 4, ttnn.bfloat4_b, 576),
        (28, 128, 4, ttnn.bfloat4_b, 576),
        (21, 168, 4, ttnn.bfloat8_b, 1088),
        (4, 448, 4, ttnn.bfloat4_b, 576),
        (2, 64, 2, ttnn.bfloat4_b, 576),
    ):
        pk = {
            "banks": 8,
            "bank_nsb": bank_nsb,
            "kt": kt,
            "sbw": sbw,
            "tb": tb,
            "glu": False,
            "dtype": dt,
            "k": kt * 32,
            "nt_real": 8 * bank_nsb * sbw,
        }
        cfg = fl._choose_prefill_config(dev, pk, 16, False, False)
        assert cfg is not None
        assert cfg["cpb"] >= 1 and cfg["cpb"] <= bank_nsb
        assert 8 * cfg["cpb"] * cfg["m_groups"] <= 110
        assert kt % cfg["kw"] == 0 and kt // cfg["kw"] >= 2
        assert cfg["mt_sub"] * sbw <= 8
    # Narrow bank_nsb == 1 falls back cleanly to standard multi-group path
    pk1 = {"banks": 8, "bank_nsb": 1, "kt": 64, "sbw": 2, "tb": 576, "glu": False, "dtype": ttnn.bfloat4_b, "k": 2048, "nt_real": 16}
    assert fl._choose_prefill_config(dev, pk1, 16, False, False) is None


def test_l1_limit_reads_from_device(monkeypatch):
    """L1 budget must be queried from common.device.l1_free(device), not fixed by core count."""
    small = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8))
    large = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    monkeypatch.setattr(fl.dev_mod, "l1_free", lambda dev: 1_500_000 if dev is small else 1_100_000)
    assert fl._l1_limit(small) == 1_500_000 - fl.L1_MARGIN
    assert fl._l1_limit(large) == 1_100_000 - fl.L1_MARGIN
    monkeypatch.setattr(fl.dev_mod, "l1_free", lambda dev: None)
    assert fl._l1_limit(large) == fl.L1_FALLBACK


def test_gated_group_rmsnorm_validation():
    import pytest
    import ttnn
    from dense_reader import fast_rmsnorm

    class FakeMC:
        def is_sharded(self):
            return False

    class FakeGrid:
        x, y = 11, 10

    class FakeDev:
        def compute_with_storage_grid_size(self):
            return FakeGrid()

    class FakeTensor:
        def __init__(self, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
            self.shape = shape
            self.dtype = dtype
            self.layout = layout
            self._dev = FakeDev()
            self._mc = FakeMC()

        def device(self):
            return self._dev

        def memory_config(self):
            return self._mc

    y = FakeTensor([1, 1, 1, 4096])
    z = FakeTensor([1, 1, 1, 4096])
    w = FakeTensor([1, 1, 1, 4096])
    with pytest.raises(ValueError, match="divisible"):
        fast_rmsnorm.gated_group_rmsnorm(y, z, w, groups=7)
    with pytest.raises(ValueError, match="mismatched shapes"):
        fast_rmsnorm.gated_group_rmsnorm(y, FakeTensor([1, 1, 2, 4096]), w, groups=8)
    with pytest.raises(ValueError, match="exceeds grid cores"):
        fast_rmsnorm.gated_group_rmsnorm(FakeTensor([1, 1, 1, 128 * 32]), FakeTensor([1, 1, 1, 128 * 32]), FakeTensor([1, 1, 1, 128 * 32]), groups=128)


def test_prefill_config_scales_cores(monkeypatch):
    # Ensure prefill planner scales across the compute grid rather than collapsing to cpb=1.
    monkeypatch.setattr(fl.dev_mod, "l1_free", lambda _dev: 1_460_288)
    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )
    packed = {
        "banks": 8,
        "bank_nsb": 30,
        "kt": 120,
        "sbw": 4,
        "tb": 576,
        "glu": True,
        "dtype": ttnn.bfloat4_b,
        "k": 3840,
        "nt_real": 960,
    }
    cfg = fl._choose_prefill_config(dev, packed, 16, False, False, "hifi4")
    assert cfg is not None
    assert 8 * cfg["cpb"] * cfg["m_groups"] >= 64


def test_sbw1_allowed_for_narrow_non_glu_and_rejected_for_glu():
    from dense_reader import fast_linear

    # Verify non-GLU narrow projections accept sbw=1 while GLU rejects odd sbw.
    import inspect
    src = inspect.getsource(fast_linear.pack_weight)
    assert "sbw not in (1, 2, 4)" in src
    assert "elif nt_real <= banks:" in src


def _sent(monkeypatch, *args, **kw):
    """The bytes pack_weight uploads on a device with 8 banks."""
    sent = []
    monkeypatch.setattr(fl.dev_mod, "resolve_banks", lambda *_a: 8)
    monkeypatch.setattr(fl.dev_mod, "bank_grid", lambda _b: None)
    monkeypatch.setattr(fl.ttnn, "ShardSpec", lambda *_a: None)
    monkeypatch.setattr(fl.ttnn, "MemoryConfig", lambda *_a: None)
    monkeypatch.setattr(fl.ttnn, "from_torch", lambda t, **_kw: sent.append(t.clone()))
    meta = fl.pack_weight(None, *args, **kw)
    return sent[0], {k: v for k, v in meta.items() if k != "w"}


@pytest.mark.parametrize("dtype", ["bfloat4_b", "bfloat8_b", "bfloat16"])
@pytest.mark.parametrize("n_out", [32, 96, 736, 1024])
@pytest.mark.parametrize("glu", [False, True])
def test_pack_weight_from_tiles_gives_the_same_bytes(monkeypatch, dtype, n_out, glu):
    torch.manual_seed(3)
    dt = getattr(ttnn, dtype)
    w, up = ((torch.randn(n_out, 256) * 0.3).to(torch.bfloat16) for _ in range(2))
    kw = {"glu_up": up} if glu else {}
    tiles = {"tiles": fl._pack_tiles_nk(w, dt), **({"glu_tiles": fl._pack_tiles_nk(up, dt)} if glu else {})}
    want = _sent(monkeypatch, w, dt, **kw)
    monkeypatch.setattr(fl, "_pack_tiles_nk", lambda *_a: pytest.fail("packed again"))
    got = _sent(monkeypatch, w, dt, **kw, **tiles)
    assert torch.equal(got[0], want[0]) and want[0].any() and got[1] == want[1]


def test_pack_weight_refuses_tiles_that_do_not_fit(monkeypatch):
    w = torch.ones(64, 96, dtype=torch.bfloat16)
    good = fl._pack_tiles_nk(w, ttnn.bfloat4_b)
    for bad in (good.transpose(0, 1), good[:, :1], good.to(torch.int16), fl._pack_tiles_nk(w, ttnn.bfloat8_b)):
        with pytest.raises(ValueError, match="tiles"):
            _sent(monkeypatch, w, ttnn.bfloat4_b, tiles=bad)
    with pytest.raises(ValueError, match="glu_tiles"):
        _sent(monkeypatch, w, ttnn.bfloat4_b, glu_up=w, tiles=good)
    with pytest.raises(ValueError, match="one chip"):
        _sent(monkeypatch, w, ttnn.bfloat4_b, tiles=good, mesh_chips=2)
