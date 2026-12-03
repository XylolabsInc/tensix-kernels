# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Argument and cache guards that need no device: the packages are imported against a stand-in ttnn and called with
stand-in tensors, so the checks that run before any device call can be tested on the host (a device, when ttnn has one,
is not opened). Run with `pytest -s -p no:cacheprovider tests/test_host_guards.py`."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
PACKAGES = (
    "common",
    "lm_head_topk",
    "moe",
    "int4",
    "ternary_matmul",
    "gated_delta",
    "gdn_scan",
    "gdn_commit",
    "prefill_glu",
)


@pytest.fixture
def load(monkeypatch):
    """load("pkg.module"): the module imported against a stand-in ttnn; the real modules are put back afterwards."""
    before = dict(sys.modules)
    stub = MagicMock(name="ttnn")
    monkeypatch.setitem(sys.modules, "ttnn", stub)
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "gated_delta"))
    for name in list(sys.modules):
        if name.split(".")[0] in PACKAGES:
            monkeypatch.delitem(sys.modules, name)

    def get(name):
        mod = importlib.import_module(name)
        mod.ttnn = stub
        return mod

    yield get
    for name in list(sys.modules):
        if name.split(".")[0] in PACKAGES:
            del sys.modules[name]
    sys.modules.update({n: m for n, m in before.items() if n.split(".")[0] in PACKAGES})


def tensor(ttnn, shape, dtype=None, layout=None):
    mc = SimpleNamespace(
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
        buffer_type=ttnn.BufferType.DRAM,
        is_sharded=lambda: False,
    )
    return SimpleNamespace(
        shape=shape,
        dtype=dtype,
        layout=layout,
        memory_config=lambda: mc,
        buffer_address=lambda: 0x1000,
    )


# lm_head_topk.head_pick: the output page holds 32 rows ---------------------------------------------------------------


def pick_args(ttnn, nrows):
    """Stand-ins for a pick of nrows rows (k = 8, dim = 64) on a device with a large grid."""
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8)
    )
    x = tensor(ttnn, (1, 1, 32, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    x.device = lambda: device
    rows_t = tensor(ttnn, (1, 1, 100, 64), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    records = tensor(
        ttnn, (1, 1, 2, 2 * nrows * 8 * 4 // 4), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
    )
    records.device = lambda: device
    return records, x, rows_t


def test_pick_refuses_more_rows_than_the_output_page_holds(load):
    pick = load("lm_head_topk.head_pick")
    records, x, rows_t = pick_args(pick.ttnn, 33)
    with pytest.raises(AssertionError):
        pick.pick(records, x, rows_t, 33, 8)
    with pytest.raises(AssertionError):
        pick.pick_records(records, 33, 8, 100)


@pytest.mark.parametrize(
    "shape, dtype, layout",
    [
        ((1, 1, 16, 32), "uint32", "ROW_MAJOR_LAYOUT"),
        ((1, 1, 32, 32), "bfloat16", "ROW_MAJOR_LAYOUT"),
        ((1, 1, 32, 32), "uint32", "TILE_LAYOUT"),
    ],
)
def test_pick_refuses_a_malformed_out(load, shape, dtype, layout):
    pick = load("lm_head_topk.head_pick")
    ttnn = pick.ttnn
    records, x, rows_t = pick_args(ttnn, 4)
    out = tensor(ttnn, shape, getattr(ttnn, dtype), getattr(ttnn, layout))
    with pytest.raises(AssertionError):
        pick.pick(records, x, rows_t, 4, 8, out=out)
    with pytest.raises(AssertionError):
        pick.pick_records(records, 4, 8, 100, out=out)


def test_pick_takes_the_output_page_of_32_rows(load):
    pick = load("lm_head_topk.head_pick")
    ttnn = pick.ttnn
    records, x, rows_t = pick_args(ttnn, 32)
    out = tensor(ttnn, (1, 1, 32, 32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    pick.check_out(out)
    assert pick.pick(records, x, rows_t, 32, 8, out=out) is out


# gated_delta.gdn_commit: the copies are unordered --------------------------------------------------------------------


def addressed(ttnn, address, pages=20):
    """A stand-in state of `pages` tiles at a buffer address (more pages than one batch of the kernels)."""
    t = tensor(ttnn, (1, 1, 32 * pages, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    t.buffer_address = lambda: address
    t.memory_config().is_sharded = lambda: False
    return t


def test_commit_refuses_chained_pairs(load):
    gdn_commit = load("gdn_commit")
    a, b, c = (addressed(gdn_commit.ttnn, n) for n in (0x1000, 0x2000, 0x3000))
    with pytest.raises(ValueError, match="source"):
        gdn_commit.commit([(a, b), (b, c)])
    with pytest.raises(ValueError, match="source"):
        gdn_commit.commit([(b, c), (a, b)])
    with pytest.raises(
        ValueError, match="source"
    ):  # the same buffer through another tensor object
        gdn_commit.commit([(a, b), (addressed(gdn_commit.ttnn, 0x2000), c)])


def test_commit_refuses_two_pairs_with_one_destination(load):
    gdn_commit = load("gdn_commit")
    a, b, c = (addressed(gdn_commit.ttnn, n) for n in (0x1000, 0x2000, 0x3000))
    with pytest.raises(ValueError, match="one destination"):
        gdn_commit.commit([(a, c), (b, c)])


def test_commit_takes_independent_pairs(load):
    gdn_commit = load("gdn_commit")
    t = [addressed(gdn_commit.ttnn, 0x1000 * (i + 1)) for i in range(5)]
    gdn_commit._check_disjoint([(t[0], t[1]), (t[2], t[3])])
    gdn_commit._check_disjoint(
        [(t[0], t[1]), (t[0], t[2])]
    )  # one source, two destinations
    gdn_commit._check_disjoint([(t[0], t[0])])  # a copy onto itself


# moe.moe8: the pack cache's fingerprint covers every element ---------------------------------------------------------


@pytest.mark.parametrize("index", [0, 4093, 1, 5000, 8191])
def test_fingerprint_changes_with_any_element(load, index):
    """The first, a formerly sampled (4093) and unsampled elements, and the last one."""
    import torch

    moe8 = load("moe.moe8")
    w = torch.arange(8192, dtype=torch.float32).reshape(2, 64, 64)
    before = moe8._fingerprint(w)
    assert moe8._fingerprint(w.clone()) == before
    changed = w.clone()
    changed.reshape(-1)[index] += 1
    assert moe8._fingerprint(changed) != before


def test_fingerprint_names_shape_and_dtype(load):
    import torch

    moe8 = load("moe.moe8")
    w = torch.zeros(4, 8)
    assert moe8._fingerprint(w) != moe8._fingerprint(w.reshape(8, 4))
    assert moe8._fingerprint(w) != moe8._fingerprint(w.to(torch.bfloat16))
    assert moe8._fingerprint(w.numpy()) == moe8._fingerprint(w)  # numpy weights too


# the bank cap holds for explicit banks ------------------------------------------------------------------------------


def banks_device(banks=8):
    return SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=banks, y=1))


def test_resolve_banks(load):
    cdev = load("common.device")
    device = banks_device(8)
    assert cdev.resolve_banks(device) == 8
    assert cdev.resolve_banks(device, 0) == 8
    assert cdev.resolve_banks(device, None, 4) == 4
    assert cdev.resolve_banks(device, 4, 4) == 4
    assert cdev.resolve_banks(device, 3) == 3
    for banks, cap in ((8, 4), (9, None), (-1, None), (5, 4)):
        with pytest.raises(ValueError, match="banks is"):
            cdev.resolve_banks(device, banks, cap)


def test_resolve_banks_honors_the_global_cap(load, monkeypatch):
    cdev = load("common.device")
    monkeypatch.setattr(cdev, "MAX_BANKS", 4)
    assert cdev.resolve_banks(banks_device(8)) == 4
    with pytest.raises(ValueError, match="banks is 8"):
        cdev.resolve_banks(banks_device(8), 8)
    assert cdev.resolve_banks(banks_device(8), 4) == 4


def test_int4_weight_refuses_banks_over_the_cap(load):
    import torch

    w4a16 = load("int4.w4a16")
    codes = torch.zeros(64, 32, dtype=torch.int8)
    with pytest.raises(ValueError, match="banks is 8"):
        w4a16.int4_weight(banks_device(8), codes, banks=8, max_banks=4)
    w4a16.dev.MAX_BANKS = 4
    with pytest.raises(ValueError, match="banks is 8"):
        w4a16.int4_weight(banks_device(8), codes, banks=8)


def test_ternary_weight_refuses_banks_over_the_cap(load):
    import torch

    t2 = load("ternary_matmul.t2")
    trits = torch.zeros(64, 32, dtype=torch.int8)
    with pytest.raises(ValueError, match="banks is 8"):
        t2.ternary_weight(banks_device(8), trits, banks=8, max_banks=4)
    t2.dev.MAX_BANKS = 4
    with pytest.raises(ValueError, match="banks is 8"):
        t2.ternary_weight(banks_device(8), trits, banks=8)


def test_moe_pack_refuses_banks_over_the_cap(load, tmp_path):
    import torch

    moe8 = load("moe.moe8")
    cdev = load("common.device")
    cdev.MAX_BANKS = 4
    gate_up, down = torch.zeros(2, 32, 64), torch.zeros(2, 32, 32)
    with pytest.raises(ValueError, match="banks is 8"):
        moe8.pack(banks_device(8), gate_up, down, banks=8)
    (tmp_path / "meta.json").write_text("{}")
    with pytest.raises(ValueError, match="banks is 8"):
        moe8.pack_cached(banks_device(8), tmp_path, banks=8)


# moe.moe_grouped: refusals before any device work, and no read-back --------------------------------------------------


def grouped_world(load, monkeypatch, l1_free=1_400_000):
    """moe_grouped against a stand-in ttnn whose tensors carry shapes, dtypes and layouts, on a stand-in device of an
    8 x 8 grid and 8 DRAM banks with `l1_free` bytes of L1 free; any read back to the host fails."""
    mg = load("moe.moe_grouped")
    ttnn = mg.ttnn
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        arch=lambda: "stand-in",
    )
    monkeypatch.setattr(mg.dev, "l1_free", lambda d: l1_free)

    def t(shape, dtype, layout=ttnn.TILE_LAYOUT, on=device, address=0x1000):
        x = tensor(ttnn, tuple(shape), dtype, layout)
        x.padded_shape = tuple(shape)
        x.device = lambda: on
        x.buffer_address = lambda: address
        return x

    ttnn.Shape.side_effect = lambda s: tuple(s)
    ttnn.allocate_tensor_on_device.side_effect = lambda shape, dtype, layout, d, mc=None: t(shape, dtype, layout, d)
    ttnn.to_layout.side_effect = lambda x, layout, **kw: t(x.shape, x.dtype, layout)
    ttnn.reshape.side_effect = lambda x, shape, **kw: t(shape, x.dtype, x.layout)
    ttnn.embedding.side_effect = lambda i, w, **kw: t((1, i.shape[-1], w.shape[-1]), w.dtype, kw.get("layout"))
    ttnn.pad.side_effect = lambda x, pad, value, **kw: t(
        tuple(s + a + b for s, (a, b) in zip(x.shape, pad)), x.dtype, x.layout
    )
    ttnn.slice.side_effect = lambda x, a, b, **kw: t(tuple(e - s for s, e in zip(a, b)), x.dtype, x.layout)
    ttnn.concat.side_effect = lambda xs, dim, **kw: t(
        tuple(sum(x.shape[dim] for x in xs) if i == dim % 4 else s for i, s in enumerate(xs[0].shape)),
        xs[0].dtype,
        xs[0].layout,
    )
    for name in ("to_torch", "from_device", "copy_device_to_host_tensor", "to_device", "from_torch"):
        getattr(ttnn, name).side_effect = AssertionError(f"ttnn.{name}: a read back to the host")
    E, H, I = 32, 256, 128
    P = {
        "E": E, "H": H, "I": I, "banks": 8, "cpb": 1, "version": 1,
        "gu": t((1, 64), ttnn.uint8), "gu_table": t((E, 16), ttnn.uint32), "dn": t((1, 64), ttnn.uint8),
        "dn_cols": [(b, 1) for b in range(8)], "dn_core": [[(0, 1)] for _ in range(8)], "dn_width": 1,
        "gu_bias": False, "kblock": False,
    }
    return mg, ttnn, device, t, P


def grouped_inputs(ttnn, t, S=64, H=256, W=32):
    return t((1, 1, S, H), ttnn.bfloat16), t((1, 1, S, W), ttnn.float32)


def test_grouped_moe_reads_nothing_back(load, monkeypatch):
    mg, ttnn, device, t, P = grouped_world(load, monkeypatch)
    x, logits = grouped_inputs(ttnn, t, S=100)
    y, B = mg.moe(x, P, logits, 4)
    assert tuple(y.shape) == (1, 1, 100, 256)
    assert ttnn.generic_op.call_count == 4  # route_rows, plan, experts, combine_sum
    for name in ("to_torch", "from_device", "copy_device_to_host_tensor"):
        assert getattr(ttnn, name).call_count == 0


def refused(ttnn, fn, match):
    with pytest.raises(ValueError, match=match):
        fn()
    assert ttnn.generic_op.call_count == 0


def test_grouped_refuses_bad_sizes(load, monkeypatch):
    mg, ttnn, device, t, P = grouped_world(load, monkeypatch)
    refused(ttnn, lambda: mg.buffers(device, 40, 4, 32, 256), "multiple of 32")
    refused(ttnn, lambda: mg.route_rows(*grouped_inputs(ttnn, t, S=40)[1:], None, None, 4), "multiple of 32")
    refused(ttnn, lambda: mg.buffers(device, 64, 8, 32, 256, nh=2), "k_s x NH")
    refused(ttnn, lambda: mg.buffers(device, 4096, 8, 1024, 256, mb=4), "N_MAX")
    refused(ttnn, lambda: mg.buffers(device, 64, 17, 32, 256), "16")
    refused(ttnn, lambda: mg.buffers(device, 64, 4, 32, 256, mb=3), "mb")
    x, logits = grouped_inputs(ttnn, t)
    refused(ttnn, lambda: mg.moe(x, P, logits, 17), "16")
    refused(ttnn, lambda: mg.moe(x, P, logits, 4, mb=3), "mb")
    refused(ttnn, lambda: mg.moe(x, P, logits, 4, nh=2, route_kw={"slot": 0}), "k_s x NH|nh")


def test_grouped_refuses_bad_options_and_inputs(load, monkeypatch):
    mg, ttnn, device, t, P = grouped_world(load, monkeypatch)
    x, logits = grouped_inputs(ttnn, t)
    refused(ttnn, lambda: mg.moe(x, P, logits, 4, nocs=3), "nocs")
    B = mg.buffers(device, 64, 4, 32, 256)
    xg = t((1, 1, B["n_max"], 256), ttnn.bfloat16)
    refused(ttnn, lambda: mg.experts(xg, P, B, nocs=3), "nocs")
    refused(ttnn, lambda: mg.moe(x, P, logits, 4, route_kw={"slot": 32}), "slot")
    refused(ttnn, lambda: mg.moe(x, P, logits, 4, route_kw={"experts": 64}), "experts")
    refused(ttnn, lambda: mg.experts(xg, P, mg.buffers(device, 64, 4, 64, 256)), "experts")
    refused(ttnn, lambda: mg.moe(t((1, 1, 64, 256), ttnn.float32), P, logits, 4), "bf16 TILE")
    refused(ttnn, lambda: mg.moe(t((1, 1, 64, 256), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), P, logits, 4), "bf16 TILE")
    refused(ttnn, lambda: mg.moe(t((1, 1, 64, 512), ttnn.bfloat16), P, logits, 4), "H")
    other = SimpleNamespace(**vars(device))
    refused(ttnn, lambda: mg.moe(x, P, t((1, 1, 64, 32), ttnn.float32, on=other), 4), "different devices")
    bad = dict(P, gu=t((1, 64), ttnn.bfloat16))
    refused(ttnn, lambda: mg.moe(x, bad, logits, 4), "BFP4_b")


def test_grouped_refuses_circular_buffers_beyond_l1(load, monkeypatch):
    mg, ttnn, device, t, P = grouped_world(load, monkeypatch, l1_free=96 * 1024)
    x, logits = grouped_inputs(ttnn, t)
    refused(ttnn, lambda: mg.moe(x, P, logits, 4), "L1")
    B = mg.buffers(device, 64, 4, 32, 256)
    refused(ttnn, lambda: mg.experts(t((1, 1, B["n_max"], 256), ttnn.bfloat16), P, B), "L1")


# prefill_glu.glu_matmul: refusals before any device work ------------------------------------------------------------


class MatmulMultiCoreReuseMultiCastProgramConfig(SimpleNamespace):
    """A stand-in program config (glu_matmul checks the type by name)."""


def glu_world(load, monkeypatch, l1_free=1_400_000):
    gm = load("prefill_glu.glu_matmul")
    ttnn = gm.ttnn
    device = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    monkeypatch.setattr(gm.dev, "l1_free", lambda d: l1_free)

    def t(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mlayout=None, on=device, swt=None):
        x = tensor(ttnn, tuple(shape), dtype, layout)
        mc = SimpleNamespace(
            memory_layout=mlayout or ttnn.TensorMemoryLayout.INTERLEAVED,
            buffer_type=ttnn.BufferType.DRAM,
            shard_spec=SimpleNamespace(shape=(shape[-2], 32 * (swt or 1))),
        )
        x.memory_config = lambda: mc
        x.device = lambda: on
        return x

    def pc(**kw):
        base = dict(compute_with_storage_grid_size=SimpleNamespace(x=8, y=4), in0_block_w=4, out_subblock_h=1,
                    out_subblock_w=2, out_block_h=1, out_block_w=4, per_core_M=1, per_core_N=4,
                    transpose_mcast=False, fused_activation=None)
        base.update(kw)
        return MatmulMultiCoreReuseMultiCastProgramConfig(**base)

    def cc(**kw):
        base = dict(math_fidelity="hifi4", math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
                    dst_full_sync_en=False)
        base.update(kw)
        return SimpleNamespace(**base)

    return gm, ttnn, device, t, pc, cc


def test_glu_refusals(load, monkeypatch):
    gm, ttnn, device, t, pc, cc = glu_world(load, monkeypatch)
    x, g, u = t((1, 1, 128, 512)), t((512, 1024), ttnn.bfloat8_b), t((512, 1024), ttnn.bfloat8_b)
    out = t((1, 1, 128, 1024 + 64))

    def call(x=x, g=g, u=u, out=out, col0=0, wcol0=0, nb=None, p=None, c=None, mode="exact"):
        return gm.glu_matmul(x, g, u, out, col0, mode=mode, wcol0=wcol0, nb=nb, program_config=p or pc(),
                             compute_kernel_config=c or cc())

    def refused(fn, match):
        with pytest.raises(ValueError, match=match):
            fn()
        assert ttnn.generic_op.call_count == 0

    refused(lambda: call(c=cc(fp32_dest_acc_en=False)), "fp32_dest_acc_en")
    refused(lambda: call(c=cc(packer_l1_acc=False)), "packer_l1_acc")
    refused(lambda: call(u=t((512, 1024), ttnn.bfloat4_b)), "dtype")
    refused(lambda: call(u=t((512, 992), ttnn.bfloat8_b)), "shape")
    sharded = ttnn.TensorMemoryLayout.WIDTH_SHARDED
    refused(lambda: call(u=t((512, 1024), ttnn.bfloat8_b, mlayout=sharded, swt=16)), "memory config")
    refused(lambda: call(g=t((256, 1024), ttnn.bfloat8_b), u=t((256, 1024), ttnn.bfloat8_b)), "rows")
    refused(lambda: call(nb=1000), "multiple of 32")
    refused(lambda: call(x=t((1, 1, 128, 500)), g=t((500, 1024), ttnn.bfloat8_b), u=t((500, 1024), ttnn.bfloat8_b)),
            "multiple of 32")
    refused(lambda: call(col0=16), "multiple of 32")
    refused(lambda: call(wcol0=16, nb=512), "multiple of 32")
    refused(lambda: call(out=t((1, 1, 128, 960))), "too narrow")
    refused(lambda: call(out=t((1, 1, 128, 1024 + 64)), mode="raw"), "too narrow")
    refused(lambda: call(out=t((1, 1, 128, 1088), ttnn.float32)), "out must be")
    refused(lambda: call(out=t((1, 1, 128, 1088), layout=ttnn.ROW_MAJOR_LAYOUT)), "out must be")
    refused(lambda: call(out=t((1, 1, 128, 1088), mlayout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)), "out must be")
    refused(lambda: call(x=t((1, 1, 128, 512), ttnn.float32)), "x must be")
    refused(lambda: call(x=t((1, 1, 128, 512), layout=ttnn.ROW_MAJOR_LAYOUT)), "x must be")
    refused(lambda: call(x=t((1, 1, 128, 512), mlayout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)), "x must be")
    refused(lambda: call(x=t((2, 1, 128, 512))), "one matrix")
    refused(lambda: call(p=pc(transpose_mcast=True)), "transpose_mcast")
    refused(lambda: call(p=pc(fused_activation="relu")), "fused activation")
    refused(lambda: call(p=pc(compute_with_storage_grid_size=SimpleNamespace(x=4, y=4))), "cannot hold")
    # 32 columns a core in passes of 16, shards one tile wide: 16 segments a pass
    narrow = dict(mlayout=sharded, swt=1)
    refused(lambda: call(g=t((512, 1024), ttnn.bfloat8_b, **narrow), u=t((512, 1024), ttnn.bfloat8_b, **narrow),
                         p=pc(per_core_N=32, out_block_w=32, compute_with_storage_grid_size=SimpleNamespace(x=1, y=4))),
            "shard segments")


def test_glu_refuses_circular_buffers_beyond_l1(load, monkeypatch):
    gm, ttnn, device, t, pc, cc = glu_world(load, monkeypatch, l1_free=40 * 1024)
    with pytest.raises(ValueError, match="free L1"):
        gm.glu_matmul(t((1, 1, 128, 512)), t((512, 1024), ttnn.bfloat8_b), t((512, 1024), ttnn.bfloat8_b),
                      t((1, 1, 128, 1088)), 0, program_config=pc(), compute_kernel_config=cc())
    assert ttnn.generic_op.call_count == 0
