# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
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
    "attention",
    "common",
    "dense_reader",
    "lm_head_topk",
    "moe",
    "int4",
    "ternary_matmul",
    "gated_delta",
    "gdn_scan",
    "gdn_commit",
    "gdn_conv",
    "gdn_pconv",
    "mamba2_scan",
    "prefill_glu",
    "mhc",
    "ple",
    "flung",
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


# dense_reader: bit-exact NaN-safe 32-bit SWAR top-k pre-filter oracle -----------------------------------------------


def _bf16_order_key(u16):
    """Exact mirror of dense_writer.cpp lines 242-247: -0 -> +0 (0x8000), all NaNs -> 0xFFFF."""
    b = u16
    if (b & 0x7FFF) == 0:
        b = 0
    elif (b & 0x7F80) == 0x7F80 and (b & 0x007F) != 0:
        b = 0x7FFF
    return b ^ (0x8000 | (0x7FFF & ((0 - (b >> 15)) & 0xFFFF)))


def _swar_any_hit(w32, floor):
    """Exact mirror of dense_writer.cpp's branchless 32-bit SWAR row pre-filter (strict k > floor)."""
    mag = w32 & 0x7FFF7FFF
    nan_term = (mag + 0x007F007F) & 0xFFFFFFFF
    if floor >= 0x8000:
        c2 = (0x7FFF - (floor - 0x8000)) * 0x00010001
        acc = ((((mag + c2) & 0xFFFFFFFF) & (~w32 & 0xFFFFFFFF)) | nan_term) & 0xFFFFFFFF
    else:
        f3 = floor if floor < 0x7FFF else 0x7FFE
        c3 = (f3 + 1) * 0x00010001
        acc = ((~(w32 & ((mag + c3) & 0xFFFFFFFF)) & 0xFFFFFFFF) | nan_term) & 0xFFFFFFFF
    return acc & 0x80008000


@pytest.mark.parametrize("floor", [0x0000, 0x3F80, 0x7FFF, 0x8000, 0xBFFF, 0xFF7F, 0xFF80, 0xFFFF])
def test_topk_swar_exhaustive_65536_oracle(floor):
    """Exhaustive check across all 65,536 16-bit BF16 patterns in both halves of a 32-bit word: zero false rejects."""
    # Pair every u16 with -inf (0xFF80, key 0x007F) so lane isolation is tested in both low and high halves.
    below = 0xFF80
    for u in range(65536):
        is_nan = (u & 0x7FFF) > 0x7F80
        key = _bf16_order_key(u)
        must_keep = (key > floor) or (is_nan and floor < 0xFFFF)

        # Low half = u, high half = -inf (0xFF80)
        w_lo = u | (below << 16)
        hit_lo = _swar_any_hit(w_lo, floor) != 0
        if must_keep:
            assert hit_lo, f"false reject (lo): u={u:#06x} key={key:#06x} floor={floor:#06x}"
        elif floor >= 0x007F and not is_nan:
            assert not hit_lo, f"unexpected false keep (lo): u={u:#06x} key={key:#06x} floor={floor:#06x}"

        # High half = u, low half = -inf (0xFF80)
        w_hi = below | (u << 16)
        hit_hi = _swar_any_hit(w_hi, floor) != 0
        if must_keep:
            assert hit_hi, f"false reject (hi): u={u:#06x} key={key:#06x} floor={floor:#06x}"
        elif floor >= 0x007F and not is_nan:
            assert not hit_hi, f"unexpected false keep (hi): u={u:#06x} key={key:#06x} floor={floor:#06x}"


def test_device_head_forwards_topk_swar(load, monkeypatch):
    import torch

    lmhead = load("lm_head_topk.lmhead")
    ttnn = lmhead.ttnn
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )
    called = {}
    monkeypatch.setattr(
        lmhead.linear,
        "native_weight",
        lambda dev, w, fmt, **kw: (
            tensor(ttnn, (32, 32), ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
            tensor(ttnn, (1, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT),
        ),
    )
    monkeypatch.setattr(
        lmhead.linear,
        "topk_result",
        lambda dev, *a, **kw: tensor(ttnn, (1, 1, 2, 16), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    )
    ttnn.allocate_tensor_on_device.side_effect = lambda shape, dtype, layout, d, mc=None: tensor(
        ttnn, (1, 1, 32, 32), dtype, layout
    )

    def fake_mm(x, w, *a, **kw):
        called.update(kw)
        return x

    monkeypatch.setattr(lmhead.linear, "matmul", fake_mm)
    head = lmhead.DeviceHead(device, torch.zeros(32, 32), chunks=1, k=4, topk_swar=True)
    assert head.topk_swar is True
    x = tensor(ttnn, (1, 1, 32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    x.device = lambda: device
    head.logits_topk(x, rows=1)
    assert called["topk_swar"] is True


# mhc: packing round-trip across arbitrary bank counts & argument refusals -------------------------------------------


@pytest.mark.parametrize("banks", [1, 2, 4, 8])
def test_mhc_pack_down_and_up_tile_roundtrip(load, banks):
    import torch

    mhc4 = load("mhc.mhc4")
    torch.manual_seed(banks + 100)
    h, n = 256, 128
    wt, nt = h // 32, n // 32
    cpb = 2 if wt >= 2 * banks else 1

    # Pack w_down_t [4 * H, N] across `banks` banks and reconstruct every 32x32 tile bit-for-bit.
    w_down = torch.randn(4 * h, n, dtype=torch.bfloat16)
    packed_dn, t_bank_dn = mhc4._pack_w_down_tiles(w_down, banks, cpb)
    assert tuple(packed_dn.shape) == (1, 1, t_bank_dn * 32, banks * 32)
    sbw = mhc4._pick_sbw(nt)
    ns = nt // sbw
    dn_tiles = packed_dn.reshape(t_bank_dn, 32, banks, 32).permute(0, 2, 1, 3)  # [t_bank, banks, 32, 32]
    rebuilt_dn = torch.zeros(4, wt, nt, 32, 32, dtype=torch.bfloat16)
    for b, (j0_b, nj_b) in enumerate(mhc4._split(wt, banks)):
        pos = 0
        for c_j0, nj_c in mhc4._split(nj_b, cpb):
            if nj_c == 0:
                continue
            cnt = 4 * nj_c * nt
            sub = dn_tiles[pos : pos + cnt, b].reshape(ns, 4 * nj_c, sbw, 32, 32)
            sub = sub.permute(1, 0, 2, 3, 4).reshape(nj_c, 4, nt, 32, 32).permute(1, 0, 2, 3, 4)
            rebuilt_dn[:, j0_b + c_j0 : j0_b + c_j0 + nj_c] = sub
            pos += cnt
    src_dn = w_down.reshape(4, wt, 32, nt, 32).permute(0, 1, 3, 2, 4)
    assert torch.equal(rebuilt_dn, src_dn)

    # Pack w_up_t [lowrank, 4 * H] across `banks` banks and reconstruct every 32x32 tile bit-for-bit.
    lr = 64
    lr_t = lr // 32
    w_up = torch.randn(lr, 4 * h, dtype=torch.bfloat16)
    packed_up, t_bank_up = mhc4._pack_w_up_tiles(w_up, banks)
    assert tuple(packed_up.shape) == (1, 1, t_bank_up * 32, banks * 32)
    up_tiles = packed_up.reshape(t_bank_up, 32, banks, 32).permute(0, 2, 1, 3)
    rebuilt_up = torch.zeros(wt, 4, lr_t, 32, 32, dtype=torch.bfloat16)
    for b, (j0_b, nj_b) in enumerate(mhc4._split(wt, banks)):
        if nj_b == 0:
            continue
        cnt = nj_b * 4 * lr_t
        rebuilt_up[j0_b : j0_b + nj_b] = up_tiles[:cnt, b].reshape(nj_b, 4, lr_t, 32, 32)
    src_up = w_up.reshape(lr_t, 32, 4, wt, 32).permute(3, 2, 0, 1, 4)
    assert torch.equal(rebuilt_up, src_up)


def test_mhc_refusals(load):
    import torch

    mhc4 = load("mhc.mhc4")
    ttnn = mhc4.ttnn
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )

    # banks > max_banks refusal
    w_dn = torch.zeros(4 * 256, 64, dtype=torch.bfloat16)
    w_up = torch.zeros(64, 4 * 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="banks is 8"):
        mhc4.pack_w_down_splitk(device, w_dn, ttnn.bfloat8_b, banks=8, max_banks=4)
    with pytest.raises(ValueError, match="banks is 8"):
        mhc4.pack_w_up_grouped(device, w_up, ttnn.bfloat8_b, banks=8, max_banks=4)

    # Bad shapes
    with pytest.raises(ValueError, match="rows %"):
        mhc4.pack_w_down_splitk(device, torch.zeros(100, 64), ttnn.bfloat8_b, banks=2)
    with pytest.raises(ValueError, match="cols %"):
        mhc4.pack_w_up_grouped(device, torch.zeros(64, 100), ttnn.bfloat8_b, banks=2)

    # mhc_pre bad hc_count / dtype
    h_bad = tensor(ttnn, (1, 1, 8, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    h_bad.device = lambda: device
    g_ok = tensor(ttnn, (1, 1, 4, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    g_ok.device = lambda: device
    with pytest.raises(ValueError, match="4"):
        mhc4.mhc_pre(h_bad, g_ok)
    h_f32 = tensor(ttnn, (1, 1, 4, 256), ttnn.float32, ttnn.TILE_LAYOUT)
    h_f32.device = lambda: device
    with pytest.raises(ValueError, match="bfloat16"):
        mhc4.mhc_pre(h_f32, g_ok)
    assert ttnn.generic_op.call_count == 0


# moe: append_shared_expert & router_fused host checks ---------------------------------------------------------------


def test_moe_append_shared_expert_bit_identity_and_refusals(load):
    import numpy as np
    import torch

    moe8 = load("moe.moe8")
    torch.manual_seed(7)
    e, h, inter, banks = 4, 128, 64, 2
    gu = torch.randn(e, h, 2 * inter)
    dn = torch.randn(e, inter, h)
    host_pack = moe8.pack_host(gu, dn, banks=banks)

    sh_gu = torch.randn(h, 2 * inter)
    sh_dn = torch.randn(inter, h)
    merged = moe8.append_shared_expert(host_pack, sh_gu, sh_dn)

    assert merged["E"] == e + 1
    assert merged["table"].shape == (e + 1, 16)
    # Experts 0..E-1 table rows and DRAM byte prefixes stay bit-for-bit identical.
    assert np.array_equal(merged["table"][:e], host_pack["table"])
    kt, it, tb = h // 32, inter // 32, moe8.TB
    for b in range(banks):
        fill_b = sum(2 * moe8.gu_pairs(ex, b, banks, it)[1] * kt * tb for ex in range(e))
        assert np.array_equal(merged["gu_data"][b, :fill_b], host_pack["gu_data"][b, :fill_b])
        assert int(merged["table"][e, b]) == fill_b
    # Down bytes for experts 0..E-1 at every bank match bit-for-bit.
    old_dn_len = host_pack["dn_data"].shape[1]
    assert np.array_equal(merged["dn_data"][:, :old_dn_len], host_pack["dn_data"])

    # Verify expert E matches exact moe8.bfp4_tiles encoding on gu and down.
    exp_gu = moe8.bfp4_tiles(sh_gu, kblock=False).reshape(kt, 2, it, tb)
    exp_gu = exp_gu[:, ::-1].transpose(0, 2, 1, 3).reshape(kt, 2 * it, tb)
    exp_dn = moe8.bfp4_tiles(sh_dn, kblock=False).reshape(it, kt, tb)
    for b in range(banks):
        p0, pc = moe8.gu_pairs(e, b, banks, it)
        fill_b = int(merged["table"][e, b])
        want_gu = exp_gu[:, 2 * p0 : 2 * (p0 + pc)].reshape(-1)
        assert np.array_equal(merged["gu_data"][b, fill_b : fill_b + want_gu.size], want_gu)
        c0, _ = merged["dn_cols"][b]
        for j0, jc in merged["dn_core"][b]:
            want_dn = exp_dn[:, c0 + j0 : c0 + j0 + jc].reshape(-1)
            off = old_dn_len + it * j0 * tb
            assert np.array_equal(merged["dn_data"][b, off : off + want_dn.size], want_dn)

    # Refusals: gu_bias=True, kblock=True, wrong shapes
    hp_bias = dict(host_pack, gu_bias=True)
    with pytest.raises(ValueError, match="gu_bias"):
        moe8.append_shared_expert(hp_bias, sh_gu, sh_dn)
    hp_kb = dict(host_pack, kblock=True)
    with pytest.raises(ValueError, match="kblock"):
        moe8.append_shared_expert(hp_kb, sh_gu, sh_dn)
    with pytest.raises(ValueError, match="gate_up"):
        moe8.append_shared_expert(host_pack, torch.zeros(h, inter), sh_dn)
    with pytest.raises(ValueError, match="down"):
        moe8.append_shared_expert(host_pack, sh_gu, torch.zeros(inter, h + 32))


@pytest.mark.parametrize("banks", [1, 2, 4, 8])
@pytest.mark.parametrize("with_shared", [False, True])
def test_moe_router_fused_pack_roundtrip_and_refusals(load, banks, with_shared):
    import torch

    rf = load("moe.router_fused")
    torch.manual_seed(banks * 13 + int(with_shared))
    e, h = 64, 256
    kt = h // 32
    cpb = 2 if kt >= 2 * banks else 1
    rw = torch.randn(e, h, dtype=torch.bfloat16)
    sg = torch.randn(1, h, dtype=torch.bfloat16) if with_shared else None
    packed, t_bank = rf._pack_router_tiles(rw, sg, banks, cpb)
    nt = (e + (1 if with_shared else 0) + 31) // 32
    assert tuple(packed.shape) == (1, 1, t_bank * 32, banks * 32)
    sbw = rf._pick_sbw(nt)
    ns = nt // sbw
    p_tiles = packed.reshape(t_bank, 32, banks, 32).permute(0, 2, 1, 3)  # [t_bank, banks, 32, 32]
    rebuilt = torch.zeros(kt, nt, 32, 32, dtype=torch.bfloat16)
    for b, (k0_b, nk_b) in enumerate(rf._split(kt, banks)):
        pos = 0
        for c_k0, nk_c in rf._split(nk_b, cpb):
            if nk_c == 0:
                continue
            cnt = nk_c * nt
            sub = p_tiles[pos : pos + cnt, b].reshape(ns, nk_c, sbw, 32, 32)
            sub = sub.permute(1, 0, 2, 3, 4).reshape(nk_c, nt, 32, 32)
            rebuilt[k0_b + c_k0 : k0_b + c_k0 + nk_c] = sub
            pos += cnt
    full = torch.zeros(h, nt * 32, dtype=torch.bfloat16)
    full[:, :e] = rw.t()
    if with_shared:
        full[:, e] = sg.reshape(h)
    src = full.reshape(kt, 32, nt, 32).permute(0, 2, 1, 3)
    assert torch.equal(rebuilt, src)


def test_moe_router_fused_refusals(load):
    import torch

    rf = load("moe.router_fused")
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )
    with pytest.raises(ValueError, match="multiple of 32"):
        rf.pack_router_splitk(device, torch.zeros(40, 256, dtype=torch.bfloat16), banks=2)
    with pytest.raises(ValueError, match="banks is 8"):
        rf.pack_router_splitk(device, torch.zeros(64, 256, dtype=torch.bfloat16), banks=8, max_banks=4)
    with pytest.raises(ValueError, match="512"):
        rf.pack_router_splitk(device, torch.zeros(544, 256, dtype=torch.bfloat16), banks=2)


# gated_delta: output_gate_type="sigmoid" vs "silu" & upfront validation ---------------------------------------------


def test_gated_delta_sigmoid_vs_silu_and_refusals(load):
    import torch

    gdn_scan = load("gated_delta.gdn_scan")
    gdn_verify = load("gated_delta.gdn_verify")
    gdn_decode = load("gated_delta.gdn_decode")

    torch.manual_seed(42)
    b, h, t, d = 1, 2, 6, 32
    q = torch.randn(b, h, t, d) * 0.3
    k = torch.randn(b, h, t, d) * 0.3
    v = torch.randn(b, h, t, d) * 0.3
    g = -0.2 - torch.rand(b, h, t) * 0.5
    beta = torch.sigmoid(torch.randn(b, h, t))
    gate = torch.randn(b, h, t, d)
    nw = 0.8 + 0.4 * torch.rand(d)

    o_raw, s_raw = gdn_scan.torch_recurrent(q, k, v, g, beta)
    o_silu, s_silu = gdn_scan.torch_recurrent(
        q, k, v, g, beta, gate=gate, norm_weight=nw, output_gate_type="silu"
    )
    o_sig, s_sig = gdn_scan.torch_recurrent(
        q, k, v, g, beta, gate=gate, norm_weight=nw, output_gate_type="sigmoid"
    )
    assert torch.allclose(s_silu, s_raw, atol=1e-12)
    assert torch.allclose(s_sig, s_raw, atol=1e-12)
    assert not torch.allclose(o_silu, o_sig, atol=1e-2)

    # Exact float64 formula check
    r64 = o_raw.to(torch.float64)
    inv = torch.rsqrt((r64 * r64).mean(dim=-1, keepdim=True) + 1e-6)
    normed = r64 * inv * nw.to(torch.float64)
    want_silu = normed * torch.nn.functional.silu(gate.to(torch.float64))
    want_sig = normed * torch.sigmoid(gate.to(torch.float64))
    assert (o_silu.to(torch.float64) - want_silu).abs().max().item() < 1e-12
    assert (o_sig.to(torch.float64) - want_sig).abs().max().item() < 1e-12

    # Unknown output_gate_type raises ValueError before any device allocation
    with pytest.raises(ValueError, match="output_gate_type"):
        gdn_scan.torch_recurrent(q, k, v, g, beta, output_gate_type="gelu")
    with pytest.raises(ValueError, match="output_gate_type"):
        gdn_scan.gated_delta_rule(None, None, None, None, None, num_heads=2, num_v_heads=2, output_gate_type="gelu")
    with pytest.raises(ValueError, match="output_gate_type"):
        gdn_scan.chunk_gated_delta_rule_seq_adapter(None, None, None, None, None, output_gate_type="gelu")
    with pytest.raises(ValueError, match="output_gate_type"):
        gdn_verify.gated_delta_verify(None, None, None, None, None, num_heads=2, num_v_heads=2, output_gate_type="gelu")
    with pytest.raises(ValueError, match="output_gate_type"):
        gdn_decode.gated_delta_decode(None, None, None, None, num_heads=2, num_v_heads=2, output_gate_type="gelu")
    assert gdn_scan.ttnn.generic_op.call_count == 0
    assert gdn_scan.ttnn.allocate_tensor_on_device.call_count == 0


# ple: INT2-b32 MSE, 640 B page layout, exhaustive BF16 integer unpack oracle, ngram EOS continuity & refusals -------


def test_ple_int2_pack_dequant_mse_and_pages(load):
    import torch

    pg = load("ple.gather")
    torch.manual_seed(99)
    n = 37  # non-multiple of 16 -> 3 pages (48 rows, last 11 zero-padded)
    w = torch.randn(n, 128).to(torch.bfloat16)
    packed, scales = pg.pack_ple_int2_b32_sym(w)
    assert packed.shape == (n, 8) and packed.dtype == torch.int32
    assert scales.shape == (n, 4) and scales.dtype == torch.bfloat16

    dq = pg.dequant_ple_int2_b32_sym(packed, scales)
    assert dq.shape == (n, 128) and dq.dtype == torch.bfloat16
    mse = float(((dq.float() - w.float()) ** 2).mean())
    # 2-bit symmetric Gaussian Lloyd-Max optimum is ~0.118; 3-iter ALS with block-32 scales beats 0.14 easily.
    assert mse < 0.14, f"INT2-b32 MSE too high: {mse:.6f}"

    pages = pg.pack_ple_int2_pages(packed, scales)
    assert pages.shape == (3, 160) and pages.dtype == torch.int32
    assert pages.element_size() * pages.shape[1] == 640
    flat_rows = pages.reshape(48, 10)
    assert torch.equal(flat_rows[:n, :8], packed)
    assert torch.equal(flat_rows[:n, 8:10], scales.view(torch.int32))
    assert (flat_rows[n:] == 0).all()


def test_ple_int2_integer_bf16_unpack_exhaustive_65536():
    """Verify ple_gather_int2.cpp's integer RNE mul_half_bf16 / mul_1p5_bf16 matches torch BF16 bit-for-bit."""
    import torch

    def mul_half_bf16(s):
        sign = s & 0x8000
        exp = (s >> 7) & 0xFF
        mant = s & 0x7F
        if exp == 0xFF:
            return (s | 0x0040) if mant else s
        if exp > 1:
            return sign | ((exp - 1) << 7) | mant
        m = (0x80 | mant) if exp == 1 else mant
        h = m >> 1
        if (m & 3) == 3:
            h += 1
        return sign | h

    def mul_1p5_bf16(s):
        sign = s & 0x8000
        exp = (s >> 7) & 0xFF
        mant = s & 0x7F
        if exp == 0xFF:
            return (s | 0x0040) if mant else s
        if exp == 0:
            v = 3 * mant
            q = v >> 1
            if (v & 1) and (q & 1):
                q += 1
            return sign | q
        m = 0x80 | mant
        v = 3 * m
        if v < 512:
            q = v >> 1
            if (v & 1) and (q & 1):
                q += 1
            return sign | (exp << 7) | (q & 0x7F)
        if exp == 254:
            return sign | 0x7F80
        q = v >> 2
        rem = v & 3
        if rem > 2 or (rem == 2 and (q & 1)):
            q += 1
        return sign | ((exp + 1) << 7) | (q & 0x7F)

    all_u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    bf16_vals = all_u16.view(torch.bfloat16)
    ref_half = (bf16_vals.float() * 0.5).to(torch.bfloat16).view(torch.uint16).to(torch.int32).tolist()
    ref_1p5 = (bf16_vals.float() * 1.5).to(torch.bfloat16).view(torch.uint16).to(torch.int32).tolist()

    for u in range(65536):
        is_nan = (u & 0x7FFF) > 0x7F80
        gh = mul_half_bf16(u)
        gt = mul_1p5_bf16(u)
        if is_nan:
            assert (gh & 0x7FFF) > 0x7F80 and (gt & 0x7FFF) > 0x7F80
        else:
            assert gh == ref_half[u], f"mul_half mismatch at {u:#06x}: got {gh:#06x}, want {ref_half[u]:#06x}"
            assert gt == ref_1p5[u], f"mul_1p5 mismatch at {u:#06x}: got {gt:#06x}, want {ref_1p5[u]:#06x}"


def test_ple_ngram_row_ids_eos_continuity(load):
    import torch

    pg = load("ple.gather")
    mults = [2654435761, -7046029254386353131, 6364136223846793005]
    vocabs = [101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179]
    offsets = [i * 200 for i in range(16)]
    eos = 2
    tokens = [10, 20, 30, eos, 40, 50, eos, eos, 60, 70]

    full_ids, full_ctx = pg.ngram_row_ids(tokens, mults, vocabs, offsets, eos_token_id=eos)
    assert full_ids.shape == (len(tokens), 16) and full_ids.dtype == torch.int64
    assert full_ctx == (60, 70)

    # Multi-token prefill split into [0:5] + step-by-step decode [5:10] must be bit-for-bit identical.
    pre_ids, ctx = pg.ngram_row_ids(tokens[:5], mults, vocabs, offsets, eos_token_id=eos)
    dec_rows = [pre_ids]
    for tok in tokens[5:]:
        step_ids, ctx = pg.ngram_row_ids([tok], mults, vocabs, offsets, eos_token_id=eos, prev_context=ctx)
        dec_rows.append(step_ids)
    assert torch.equal(torch.cat(dec_rows, dim=0), full_ids)
    assert ctx == full_ctx

    # Token immediately after EOS must get identical 3-gram heads to a fresh sequence starting with that token.
    fresh_40, _ = pg.ngram_row_ids([40], mults, vocabs, offsets, eos_token_id=eos)
    assert torch.equal(full_ids[4], fresh_40[0])
    # And all IDs fall in [offset[h], offset[h] + vocab[h]).
    for h in range(16):
        col = full_ids[:, h]
        assert (col >= offsets[h]).all() and (col < offsets[h] + vocabs[h]).all()


def test_ple_refusals(load):
    pg = load("ple.gather")
    tr = load("ple.tok_ring")
    ttnn = pg.ttnn
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )
    dp = tensor(ttnn, (8, 160), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    with pytest.raises(ValueError, match="divisible by 16"):
        pg.PleTable(device, dp, 128, sharded_pages=dp, sharded_rows=10)
    with pytest.raises(ValueError, match="sharded_bank_id"):
        pg.PleTable(device, dp, 128, sharded_pages=dp, sharded_rows=16, sharded_bank_id=8)
    tbl = pg.PleTable(device, dp, 128)
    tok = tensor(ttnn, (1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
    with pytest.raises(ValueError, match="meta"):
        pg.ple_gather_int2(tbl, tok, seq_len=1, hash_mode=True)
    with pytest.raises(ValueError, match="seq_len=1"):
        pg.ple_gather_int2(tbl, tok, seq_len=2, hash_mode=True)
    with pytest.raises(ValueError, match="rows"):
        tr.history(device, 0)
    with pytest.raises(ValueError, match="limit"):
        tr.advance(dp, dp, dp, dp, -1)
    assert ttnn.generic_op.call_count == 0


# flung: persistent KV tail write, fused SwiGLU split, and 6-way modulation LUT unpack --------------------------------


def test_flung_kv_write_guards_and_dispatch(load):
    fl = load("flung.ops")
    ttnn = fl.ttnn
    ttnn.CoreCoord = lambda x, y: SimpleNamespace(x=x, y=y)
    ttnn.TensorAccessorArgs.return_value.get_compile_time_args.return_value = [1]
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
    )

    def mk(shape, dtype=None, layout=None):
        t = tensor(ttnn, shape, ttnn.bfloat16 if dtype is None else dtype, ttnn.TILE_LAYOUT if layout is None else layout)
        t.device = lambda: device
        return t

    kr = mk((1, 8, 64, 64))
    v = mk((1, 8, 64, 64))
    kw = mk((1, 8, 192, 64))
    vw = mk((1, 8, 192, 64))

    with pytest.raises(ValueError, match="past_len"):
        fl.flung_kv_write(kr, v, kw, vw, past_len=-32)
    with pytest.raises(ValueError, match="past_len"):
        fl.flung_kv_write(kr, v, kw, vw, past_len=16)
    with pytest.raises(ValueError, match="exceeds"):
        fl.flung_kv_write(kr, v, kw, vw, past_len=160)
    with pytest.raises(ValueError, match="v shape"):
        fl.flung_kv_write(kr, mk((1, 4, 64, 64)), kw, vw, past_len=64)
    with pytest.raises(ValueError, match="bfloat16 TILE"):
        fl.flung_kv_write(mk((1, 8, 64, 64), dtype=ttnn.float32), v, kw, vw, past_len=64)
    assert ttnn.generic_op.call_count == 0

    fl.flung_kv_write(kr, v, kw, vw, past_len=64)
    fl.flung_kv_write(kr, v, kw, vw, past_len=128)
    assert ttnn.generic_op.call_count == 2
    assert len(fl._KV_PROGRAMS) == 1


def test_flung_swiglu_split_guards_and_dispatch(load):
    fl = load("flung.ops")
    ttnn = fl.ttnn
    ttnn.CoreCoord = lambda x, y: SimpleNamespace(x=x, y=y)
    ttnn.TensorAccessorArgs.return_value.get_compile_time_args.return_value = [1]
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
    )

    def mk(shape, dtype=None, layout=None):
        t = tensor(ttnn, shape, ttnn.bfloat16 if dtype is None else dtype, ttnn.TILE_LAYOUT if layout is None else layout)
        t.device = lambda: device
        return t

    with pytest.raises(ValueError, match="width % 64"):
        fl.flung_swiglu_split(mk((1, 1, 64, 96)))
    with pytest.raises(ValueError, match="out shape"):
        fl.flung_swiglu_split(mk((1, 1, 64, 256)), out=mk((1, 1, 64, 64)))
    assert ttnn.generic_op.call_count == 0

    m_gu = mk((1, 1, 64, 256))
    out = mk((1, 1, 64, 128))
    got = fl.flung_swiglu_split(m_gu, out=out)
    assert got is out
    assert ttnn.generic_op.call_count == 1


def test_flung_mod_split6_guards_and_grid_fallback(load):
    fl = load("flung.ops")
    ttnn = fl.ttnn
    ttnn.CoreCoord = lambda x, y: SimpleNamespace(x=x, y=y)
    ttnn.TensorAccessorArgs.return_value.get_compile_time_args.return_value = [1]
    ttnn.get_memory_view.return_value = SimpleNamespace(largest_contiguous_bytes_free_per_bank=1024 * 1024)

    for gx, gy in ((8, 8), (2, 2)):
        device = SimpleNamespace(
            compute_with_storage_grid_size=lambda gx=gx, gy=gy: SimpleNamespace(x=gx, y=gy),
        )
        step = tensor(ttnn, (1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        step.device = lambda device=device: device
        lut = tensor(ttnn, (65 * 6, 128), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
        outs = tuple(tensor(ttnn, (1, 1, 1, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT) for _ in range(6))

        with pytest.raises(ValueError, match="expected 6"):
            fl.flung_mod_split6(step, lut, outs[:5])
        with pytest.raises(ValueError, match="uint32 ROW_MAJOR"):
            fl.flung_mod_split6(tensor(ttnn, (1, 1), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), lut, outs)
        with pytest.raises(ValueError, match="rows % 6"):
            fl.flung_mod_split6(step, tensor(ttnn, (7, 128), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), outs)
        with pytest.raises(ValueError, match="outs\\[0\\] shape"):
            fl.flung_mod_split6(
                step,
                lut,
                (tensor(ttnn, (1, 1, 1, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT), *outs[1:]),
            )

        before = ttnn.generic_op.call_count
        fl.flung_mod_split6(step, lut, outs)
        fl.flung_mod_split6(step, lut, outs)
        assert ttnn.generic_op.call_count == before + 2

    ttnn.get_memory_view.return_value = SimpleNamespace(largest_contiguous_bytes_free_per_bank=4096)
    with pytest.raises(ValueError, match="exceed free L1"):
        fl.flung_mod_split6(step, lut, outs)


# lm_head_topk.fast_head, moe.moe_fast, attention.prep_kv, mhc.mega, gated_delta cold_os -----------------------------


def test_fast_head_split_encoding_and_guards(load):
    import torch

    fh = load("lm_head_topk.fast_head")
    ttnn = fh.ttnn
    assert fh.extended_split_arg(1.0) == 0
    assert fh.extended_split_arg(0.0) == ((1 << 24) | 1)
    assert fh.extended_split_arg(0.5) == 1
    assert fh.extended_split_arg(0.60) != 0
    assert fh.extended_split_arg(0.40) != 0
    with pytest.raises(ValueError, match="share"):
        fh.extended_split_arg(1.2)
    with pytest.raises(ValueError, match="unsupported share"):
        fh.extended_split_arg(0.98)

    dev8 = banks_device(8)
    with pytest.raises(ValueError, match="sbw"):
        fh.pack_lmhead_subblock(dev8, torch.zeros(64, 64), sbw=2)
    with pytest.raises(ValueError, match="banks is 9"):
        fh.pack_lmhead_subblock(dev8, torch.zeros(64, 64), banks=9)
    with pytest.raises(ValueError, match="dim"):
        fh.pack_lmhead_subblock(dev8, torch.zeros(64, 48))
    assert ttnn.generic_op.call_count == 0


def test_moe_fast_guards_and_split(load):
    mf = load("moe.moe_fast")
    ttnn = mf.ttnn
    assert mf.split_arg(1.0) == 0
    assert mf.split_arg(0.5) == 1
    assert mf.split_arg(0.60) != 0
    with pytest.raises(ValueError, match="share"):
        mf.split_arg(0.2)

    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
    )
    x = tensor(ttnn, (1, 1, 1, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    x.device = lambda: dev
    ids = tensor(ttnn, (1, 1, 1, 32), ttnn.uint16, ttnn.TILE_LAYOUT)
    w = tensor(ttnn, (1, 1, 1, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    P_bad = {"H": 256, "I": 3072, "banks": 8, "cpb": 1, "gu_bias": True, "kblock": False,
             "dn8": False, "dn_width": 4, "dn_core": [[(0, 2), (2, 2)]] * 8}
    with pytest.raises(ValueError, match="bias CB"):
        mf.gate_up_fast(x, P_bad, ids, w, 16)
    P_dn8 = dict(P_bad, gu_bias=False, dn8=True)
    with pytest.raises(ValueError, match="BFP4"):
        mf.down_fast(x, P_dn8, ids, 4)
    assert ttnn.generic_op.call_count == 0


def test_attn_prep_kv_guards_and_dispatch(load):
    pkv = load("attention.prep_kv")
    ttnn = pkv.ttnn
    ttnn.CoreCoord = lambda x, y: SimpleNamespace(x=x, y=y)
    ttnn.TensorAccessorArgs.return_value.get_compile_time_args.return_value = [1]
    device = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=8, y=8),
    )

    def mk(shape, dtype=None, layout=None):
        t = tensor(ttnn, shape, ttnn.bfloat16 if dtype is None else dtype, ttnn.TILE_LAYOUT if layout is None else layout)
        t.device = lambda: device
        return t

    q_src = mk((1, 1, 1, (2 * 8 + 2 * 2) * 128))
    qw = mk((1, 1, 1, 128))
    kw = mk((1, 1, 1, 128))
    cos = mk((1, 1, 1, 64))
    sin = mk((1, 1, 1, 64))
    ck = mk((4, 2, 64, 128), dtype=ttnn.bfloat8_b)
    cv = mk((4, 2, 64, 128), dtype=ttnn.bfloat8_b)
    pos = mk((1,), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
    pt = mk((1, 4), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)

    with pytest.raises(ValueError, match="rotary_dim"):
        pkv.attn_prep_kv(q_src, qw, kw, cos, sin, ck, cv, pos, pt, heads=8, kv_heads=2, head_dim=128, rotary_dim=32)
    with pytest.raises(TypeError, match="rotary_dim"):
        pkv.attn_prep_kv(q_src, qw, kw, cos, sin, ck, cv, pos, pt, heads=8, kv_heads=2, head_dim=128)
    with pytest.raises(ValueError, match="bfloat8_b"):
        pkv.attn_prep_kv(q_src, qw, kw, cos, sin, mk((4, 2, 64, 128)), cv, pos, pt, heads=8, kv_heads=2, head_dim=128, rotary_dim=64)
    with pytest.raises(ValueError, match="fused q_src width"):
        pkv.attn_prep_kv(mk((1, 1, 1, 512)), qw, kw, cos, sin, ck, cv, pos, pt, heads=8, kv_heads=2, head_dim=128, rotary_dim=64)
    with pytest.raises(ValueError, match="gate_cores"):
        pkv.attn_prep_kv(q_src, qw, kw, cos, sin, ck, cv, pos, pt, heads=8, kv_heads=2, head_dim=128, rotary_dim=64, gate_cores=0)
    assert ttnn.generic_op.call_count == 0

    q_out, g_out = pkv.attn_prep_kv(
        q_src, qw, kw, cos, sin, ck, cv, pos, pt, heads=8, kv_heads=2, head_dim=128, rotary_dim=64, gate_cores=4
    )
    assert q_out is not None and g_out is not None
    assert ttnn.generic_op.call_count == 1
    assert len(pkv._PROGRAMS) == 1


def test_mhc_mega_guards_and_cold_os(load):
    import torch

    mg = load("mhc.mega")
    ttnn = mg.ttnn
    dev8 = banks_device(8)
    with pytest.raises(ValueError, match="banks is 9"):
        mg.pack_w_down_mega(dev8, torch.zeros(1024, 256), dtype=ttnn.bfloat16, banks=9)
    with pytest.raises(ValueError, match="w_combine_2d"):
        mg.pack_w_down_mega(dev8, torch.zeros(1024, 256), torch.zeros(1024, 2), dtype=ttnn.bfloat16, banks=8)
    with pytest.raises(ValueError, match="router shape"):
        mg.pack_router_mega(dev8, torch.zeros(512, 1024), torch.zeros(1, 1024), banks=8)
    with pytest.raises(ValueError, match="H % 32"):
        mg.pack_gamma_mega(dev8, torch.zeros(1, 1, 4, 48), banks=8)

    # gated_delta cold_os helper
    sys.path.insert(0, str(ROOT / "gated_delta"))
    gv = load("gdn_verify")
    assert gv.cold_os_enabled(1, 6) is True
    assert gv.cold_os_enabled(1, 2) is (gv.VF_COLD_OS or False)
    assert ttnn.generic_op.call_count == 0


def test_gated_delta_and_mamba2_invariants(load):
    sys.path.insert(0, str(ROOT / "gated_delta"))
    gs = load("gdn_scan")
    m2 = load("mamba2")

    # cb_h must hold at least 2 tiles so block_inverse never deadlocks at Ct=1.
    assert gs.cb_tiles(1, 4, 4)["h"] >= 2
    assert gs.cb_tiles(2, 4, 4)["h"] == 4

    # gdn_ops.h must branch on GATE_SIGMOID just like gdn_compute.cpp.
    ops_h = (ROOT / "gated_delta/kernels/gdn_ops.h").read_text()
    assert "#if GATE_SIGMOID" in ops_h and "sigmoid_tile_init();" in ops_h

    # Mamba2 dt floor follows time_step_limit[0], not time_step_min.
    assert m2._dt_floor({"eps": 1e-5, "n_groups": 8, "time_step_min": 1e-3}, None) == 0.0
    assert m2._dt_floor({"eps": 1e-5, "n_groups": 8, "time_step_limit": (0.0, float("inf"))}, None) == 0.0
    assert m2._dt_floor({"eps": 1e-5, "n_groups": 8, "time_step_limit": [1e-3, 1.0]}, None) == 1e-3
    assert m2._dt_floor({"eps": 1e-5, "n_groups": 8, "time_step_limit": None}, None) == 0.0
    assert m2._dt_floor({"eps": 1e-5, "n_groups": 8, "time_step_limit": [1e-3, 1.0]}, 0.0) == 0.0
    assert m2._dt_floor({"eps": 1e-5, "n_groups": 8}, 2e-3) == 2e-3

    # RMSNormGated keeps y * silu(z) in float32 before variance & weight scale.
    m2_src = (ROOT / "gated_delta/mamba2.py").read_text()
    assert "yz = ttnn.multiply(y, sz, dtype=ttnn.float32" in m2_src


def test_moe8_bfp8_weight_tile_bytes_invariants(load):
    kdir = ROOT / "moe/kernels"
    for fn in (
        "moe_gu_reader.cpp",
        "moe_gu2_reader.cpp",
        "moe_gu2_writer.cpp",
        "moe_gur_reader.cpp",
        "moe_gur2_writer.cpp",
        "moe_dn_reader.cpp",
        "moe_dn2_reader.cpp",
        "moe_dn2_writer.cpp",
        "moe_dnr_reader.cpp",
        "moe_dnr2_writer.cpp",
    ):
        src_txt = (kdir / fn).read_text()
        assert "constexpr uint32_t TB = WEIGHT_TILE_BYTES;" in src_txt, fn
        assert "constexpr uint32_t TB = 576;" not in src_txt, fn

    sys.path.insert(0, str(ROOT / "moe"))
    m8 = load("moe8")
    bfp8_src = m8.source("moe_gur_reader.cpp", defines=("WEIGHT_TILE_BYTES 1088",))
    assert bfp8_src.startswith("#define WEIGHT_TILE_BYTES 1088\n")
    bfp4_src = m8.source("moe_gur_reader.cpp")
    assert not bfp4_src.startswith("#define WEIGHT_TILE_BYTES")
    m8_src = (ROOT / "moe/moe8.py").read_text()
    assert m8_src.count('w_dtype, tb = _resolve_dtype(P.get("dtype", ttnn.bfloat4_b))') == 4
    assert "(1, ttnn.bfloat4_b, TB," not in m8_src
    assert "(4, ttnn.bfloat4_b, TB," not in m8_src


def test_sink_program_cache_rebinds_addresses_and_rechecks_l1(load):
    from collections import defaultdict

    sdpa = load("attention.sdpa_sink")
    tt = sdpa.ttnn
    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10)
    )
    tt.CoreCoord.side_effect = lambda x, y: SimpleNamespace(x=x, y=y)
    tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
    for ctor in (tt.ProgramDescriptor, tt.ComputeConfigDescriptor, tt.KernelDescriptor):
        ctor.side_effect = SimpleNamespace
    tt.generic_op.side_effect = lambda io, prog: io[-1]

    def alloc(shape, dtype, layout, device, mc):
        t = tensor(tt, shape, dtype, layout)
        t.memory_config = lambda: mc
        t.buffer_address = lambda: id(t)
        return t

    tt.allocate_tensor_on_device.side_effect = alloc
    q = tensor(tt, (1, 1, 8, 64), tt.bfloat16, tt.TILE_LAYOUT)
    q.device = lambda: dev
    kv = tensor(tt, (8, 1, 32, 64), tt.bfloat16, tt.TILE_LAYOUT)
    pos, pt = tensor(tt, (1,)), tensor(tt, (1, 8))

    def run(limit, mc):
        with sdpa.cdev.decode_l1(limit):
            return sdpa.paged_sdpa_sink_decode(
                q,
                kv,
                kv,
                pos,
                pt,
                heads=8,
                kv_heads=1,
                head_dim=64,
                scale=0.125,
                splits=3,
                memory_config=mc,
            )

    with pytest.raises(ValueError, match="stage-1"):
        run(100, tt.L1_MEMORY_CONFIG)
    for mc in (tt.L1_MEMORY_CONFIG, tt.DRAM_MEMORY_CONFIG):
        first = run(900000, mc)
        a, b = (call.args[1] for call in tt.generic_op.call_args_list[-2:])
        q.buffer_address = lambda: 0xABCD
        last = run(900000, mc)
        assert first is not last and last.memory_config() is mc
        assert tt.generic_op.call_args_list[-2].args[1] is a
        assert tt.generic_op.call_args_list[-1].args[1] is b
        assert a.kernels[0].runtime_args[0][0][0] == q.buffer_address()
        assert b.kernels[1].runtime_args[0][0][0] == last.buffer_address()
        for prog in (a, b):
            cfg = prog.kernels[2].config
            assert cfg.fp32_dest_acc_en and not cfg.math_approx_mode
            assert cfg.math_fidelity == tt.MathFidelity.HiFi4
        modes = a.kernels[2].config.unpack_to_dest_mode
        for name in ("acc_a", "acc_b"):
            assert modes[sdpa.S1_CB[name]] == tt.UnpackToDestMode.UnpackToDestFp32
        with pytest.raises(ValueError, match="stage-1"):
            run(100, mc)
    assert len(sdpa._S1_PROGS) == 1 and len(sdpa._S2_PROGS) == 2
    assert tt.generic_op.call_count == 8


def test_route_program_tracks_device_stride_and_l1_limit(load):
    from collections import defaultdict

    m = load("moe.moe8")
    tt = m.ttnn
    tt.CoreCoord.side_effect = lambda x, y: SimpleNamespace(x=x, y=y)
    tt.RuntimeArgs.side_effect = lambda: defaultdict(dict)
    tt.ProgramDescriptor.side_effect = tt.KernelDescriptor.side_effect = SimpleNamespace
    ids = tensor(tt, (1, 1, 1, 4), tt.uint16, tt.TILE_LAYOUT)
    w = tensor(tt, ids.shape, tt.bfloat16, tt.TILE_LAYOUT)
    a, b = object(), object()

    def route(device, width, addr, limit=600000):
        logits = tensor(tt, (1, 1, 1, 64), tt.float32, tt.TILE_LAYOUT)
        logits.memory_config = lambda: tt.L1_MEMORY_CONFIG
        logits.padded_shape = (1, 1, 32, width)
        logits.device = lambda: device
        logits.buffer_address = lambda: addr
        with m.dev.decode_l1(limit):
            assert m.route(logits, ids, w, 4) is w
        return tt.generic_op.call_args.args[1]

    first = route(a, 64, 0x1000)
    assert route(a, 64, 0x2000) is first
    assert first.kernels[0].runtime_args[0][0][0] == 0x2000
    padded = route(a, 96, 0x3000)
    assert padded is not first
    assert first.kernels[0].compile_time_args[11] == 2
    assert padded.kernels[0].compile_time_args[11] == 3
    assert route(b, 64, 0x1000) is not first
    with pytest.raises(RuntimeError, match="moe8 route"):
        route(a, 64, 0x4000, 1)
    assert tt.generic_op.call_count == 4


# Mamba-2 standalone prompt guards


def mixer_tile(ttnn, device, shape, address):
    t = tensor(ttnn, shape, ttnn.bfloat16, ttnn.TILE_LAYOUT)
    t.device = lambda: device
    t.padded_shape = (*shape[:-2], *(-(-dim // 32) * 32 for dim in shape[-2:]))
    t.buffer_address = lambda: address
    return t


def assert_no_mixer_dispatch(ttnn):
    ttnn.allocate_tensor_on_device.assert_not_called()
    ttnn.to_device.assert_not_called()
    ttnn.generic_op.assert_not_called()
    ttnn.experimental.prepare_generic_op.assert_not_called()


@pytest.mark.parametrize(
    "case, message",
    [
        ("sharded", "output memory must be interleaved"),
        ("state", "invalid convolution output state"),
        ("alias", "out aliases"),
        ("prepare", "prepare requires"),
    ],
)
def test_fp32_prompt_conv_refuses_invalid_arguments(load, case, message):
    conv = load("gdn_pconv")
    ttnn = conv.ttnn
    device = object()
    ttnn.DRAM_MEMORY_CONFIG.is_sharded.return_value = False
    ttnn.is_tensor_storage_on_device.return_value = False
    x = mixer_tile(ttnn, device, (1, 65, 64), 0x1000)
    taps = [mixer_tile(ttnn, device, (1, 1, 64), 0x2000) for _ in range(4)]
    kw = {
        "sharded": dict(memory_config=SimpleNamespace(is_sharded=lambda: True)),
        "state": dict(out_state=mixer_tile(ttnn, device, (1, 4, 64), 0x3000)),
        "alias": dict(out=mixer_tile(ttnn, device, x.shape, x.buffer_address())),
        "prepare": dict(prepare=True),
    }[case]
    with pytest.raises(ValueError, match=message):
        conv.prefill_conv(x, None, taps, channels=64, fp32_acc=True, split_state=False, **kw)
    assert_no_mixer_dispatch(ttnn)


@pytest.mark.parametrize(
    "case, error, message",
    [
        ("decay", ValueError, "a_neg must be nonpositive"),
        ("alias", ValueError, "out aliases"),
        ("prepare", ValueError, "prepare requires"),
        ("l1", MemoryError, "L1 bytes per worker"),
    ],
)
def test_mamba_scan_refuses_invalid_arguments(load, case, error, message):
    scan = load("mamba2_scan")
    ttnn = scan.ttnn
    device = object()
    ttnn.DRAM_MEMORY_CONFIG.is_sharded.return_value = False
    ttnn.get_memory_view.return_value = SimpleNamespace(largest_contiguous_bytes_free_per_bank=1_400_000)
    rows = 65_536 if case == "l1" else 64
    x, b, c, dt = (
        mixer_tile(ttnn, device, (1, rows, width), address * 0x1000)
        for address, width in enumerate((160, 32, 32, 2), 1)
    )
    kw = {}
    if case == "alias":
        kw["out"] = mixer_tile(ttnn, device, x.shape, x.buffer_address())
    if case == "prepare":
        kw["prepare"] = True
    a_neg = [0.1, -0.5] if case == "decay" else [-0.2, -0.5]
    with pytest.raises(error, match=message):
        scan.mamba2_scan(
            x, b, c, dt, num_heads=1, num_v_heads=2, head_k_dim=32, head_v_dim=80,
            raw_gates=(a_neg, [0.0, 0.0]), ssm_d=[1.0, 1.0], **kw,
        )
    assert_no_mixer_dispatch(ttnn)
