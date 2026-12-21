# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Exercise the fast_linear launcher, its actual descriptors and the writer's tile ranges."""

from collections import defaultdict, namedtuple
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import ttnn

from dense_reader import fast_linear as fl

TILE_BYTES = {ttnn.bfloat4_b: 576, ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048, ttnn.float32: 4096}


class _Kernel(SimpleNamespace):
    SourceType = SimpleNamespace(SOURCE_CODE=0)


@pytest.fixture
def host(monkeypatch):
    """Record each generic_op dispatch before a cache hit rewrites its runtime args."""
    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        free=1_499_136,
        blocks=[],
        calls=[],
    )
    mc = SimpleNamespace(
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM
    )

    def tensor(shape, dtype, addr=0x1000, accessor=0):
        return SimpleNamespace(
            device=lambda: dev,
            shape=shape,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            buffer_address=lambda: addr,
            memory_config=lambda: mc,
            get_compile_time_args=lambda: [accessor],
        )

    def record(ios, program):
        rd, wr, cp = program.kernels
        slots = []
        for c, end in wr.core_ranges:
            assert c == end
            args = wr.runtime_args[c.x][c.y]
            assert args[0] == ios[-1].buffer_address()
            assert args[6] == ios[1].buffer_address()
            assert rd.runtime_args[c.x][c.y][0] == ios[0].buffer_address()
            assert cp.runtime_args[c.x][c.y] == [args[9]]
            slots.append(tuple(args))
        dev.calls.append((program, slots))

    def upload(data, **kwargs):
        weight = tensor(data.shape, kwargs["dtype"])
        weight.data = data
        return weight

    dev.tensor = tensor
    stub = SimpleNamespace(
        **{
            k: getattr(ttnn, k)
            for k in (
                "bfloat4_b",
                "bfloat8_b",
                "bfloat16",
                "float32",
                "uint8",
                "TILE_LAYOUT",
                "ROW_MAJOR_LAYOUT",
                "DRAM_MEMORY_CONFIG",
                "UnpackToDestMode",
                "TensorMemoryLayout",
                "BufferType",
                "ShardOrientation",
            )
        },
        CoreCoord=namedtuple("Coord", "x y"),
        CoreRange=lambda c, end: (c, end),
        CoreRangeSet=tuple,
        TensorAccessorArgs=lambda t: t,
        RuntimeArgs=lambda: defaultdict(dict),
        CBDescriptor=SimpleNamespace,
        CBFormatDescriptor=SimpleNamespace,
        ReaderConfigDescriptor=SimpleNamespace,
        WriterConfigDescriptor=SimpleNamespace,
        ComputeConfigDescriptor=SimpleNamespace,
        ProgramDescriptor=SimpleNamespace,
        KernelDescriptor=_Kernel,
        generic_op=record,
        get_memory_view=lambda d, kind: SimpleNamespace(
            largest_contiguous_bytes_free_per_bank=d.free, block_table=d.blocks
        ),
        MemoryConfig=lambda *args: args,
        ShardSpec=lambda *args: args,
        from_torch=upload,
    )
    monkeypatch.setattr(fl, "ttnn", stub)
    monkeypatch.setattr(fl.dev_mod, "ttnn", stub)
    monkeypatch.setattr(fl.dev_mod, "PLACE", "rows")
    monkeypatch.setattr(fl, "_PF_PROGRAMS", {})
    monkeypatch.setattr(fl, "_PROGRAMS", {})
    monkeypatch.setattr(fl.dev_mod, "_CACHED_DEVICES", {})
    return dev


def _metadata(dev, dtype, k, n, sbw, glu):
    # No tensor payload needed to inspect a large projection.
    nt = (n + 31) // 32
    physical = nt * (2 if glu else 1)
    steps = (physical + 8 * sbw - 1) // (8 * sbw)
    width = steps * sbw
    starts = [b * width for b in range(8)]
    return {
        "w": dev.tensor((), ttnn.uint8),
        "banks": 8,
        "kt": k // 32,
        "k": k,
        "n_out": n,
        "nt_out": nt,
        "nt_real": physical,
        "sbw": sbw,
        "glu": glu,
        "dtype": dtype,
        "tb": TILE_BYTES[dtype],
        "bank_nsb": steps,
        "bank_t0": starts,
        "bank_valid": [max(0, min(physical - start, width)) for start in starts],
    }


def _launch(dev, m, p, addr=0x1000, accessor=0, **kwargs):
    x = dev.tensor((1, 1, m, p["k"]), ttnn.bfloat16, addr, accessor)
    shape = (1, 1, m, p["n_out"])
    y = dev.tensor(shape, ttnn.float32 if kwargs.get("out32") else ttnn.bfloat16, addr + 1024)
    dev.calls.clear()
    fl.matmul(x, p, out=y, **kwargs)
    assert dev.calls
    return dev.calls[0][0]


def _audit(program, slots, p, free):
    """Rebuild every CB size independently from the arguments consumed by C++."""
    rd, wr, cp = program.kernels
    assert rd.core_ranges == wr.core_ranges == cp.core_ranges
    assert len(set(wr.core_ranges)) == len(slots) <= 110
    sizes = {}
    for cb in program.cbs:
        (fmt,) = cb.format_descriptors
        assert fmt.page_size == TILE_BYTES[fmt.data_format]
        assert cb.total_size % fmt.page_size == 0 and cb.total_size > 0
        assert fmt.buffer_index not in sizes
        sizes[fmt.buffer_index] = cb.total_size
    assert sum(sizes.values()) <= free - fl.L1_MARGIN
    kt, kw, sbw, mt = cp.compile_time_args[:4]
    assert kt % kw == 0 and 1 <= mt * sbw <= 8
    out = sbw // 2 if p["glu"] else sbw
    if 2 in sizes:
        _, _, _, _, subs, sg, glu, _, res, fp32 = cp.compile_time_args
        block = subs * mt
        assert rd.compile_time_args[:4] == [kt, kw, sg, block]
        assert wr.compile_time_args[:7] == [kt, kw, sbw, mt, subs, sg, p["tb"]]
        assert wr.compile_time_args[8:10] == [glu, res]
        assert kt // kw >= 2
        expected = {
            0: 2 * block * kw * 2048,
            1: 2 * sg * kw * sbw * p["tb"],
            2: sg * block * sbw * 4096,
            16: 2 * mt * out * (4096 if fp32 else 2048),
        }
        if res:
            expected[8] = 2 * mt * sbw * 2048
    else:
        _, _, _, _, tb, split, ring, wch, _, stream, _, xch, scale = rd.compile_time_args[:13]
        res, res2, _, _, _, fp32 = wr.compile_time_args[10:16]
        assert tb == p["tb"] and mt * sbw + res2 <= 8
        assert 1 <= ring <= 6 and wch == ring + 1
        count = max(s[9] for s in slots)
        depth = min(count, max(8, -(-(ring + 2) // (kt // kw)) + 4))
        expected = {
            0: (xch * mt * kw if stream else kt) * 2048,
            1: wch * kw * sbw * tb,
            16: depth * mt * out * (4096 if fp32 else 2048),
        }
        if split:
            expected[4] = expected[1]
        if scale:
            expected[5] = 2048
        if res:
            expected[8] = count * mt * sbw * 2048
        if res2:
            expected[9] = expected[8]
    assert sizes == expected


@pytest.mark.parametrize("m", [1, 32, 64, 128, 512, 513, 4096, 4097])
@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16])
@pytest.mark.parametrize(
    "k,n,sbw,mode",
    [
        (32, 1, 1, "plain"),
        (2048, 256, 1, "plain"),
        (2080, 3073, 2, "residual"),
        (4096, 14337, 4, "glu"),
        (4096, 256003, 4, "fp32"),
        (96, 8193, 2, "scale"),
        (6144, 2048, 2, "dual"),
    ],
)
def test_dispatch_coverage_and_bytes(host, m, dtype, k, n, sbw, mode):
    p = _metadata(host, dtype, k, n, sbw, mode in ("glu", "scale"))
    kwargs = {"out32": mode == "fp32"}
    if mode in ("residual", "dual"):
        kwargs["residual"] = host.tensor((1, 1, m, n), ttnn.bfloat16)
    if mode == "dual":
        kwargs["residual2"] = host.tensor((1, 1, m, n), ttnn.bfloat16)
    if mode == "scale":
        kwargs["scale_tensor"] = host.tensor((1, 1, 1, 32), ttnn.bfloat16)
    _launch(host, m, p, **kwargs)
    coverage = np.zeros(((m + 31) // 32, p["nt_out"]), dtype=np.int16)
    for program, slots in host.calls:
        _audit(program, slots, p, host.free)
        for _, nt, col, width, row, height, _, bank, off, count, *_ in slots:
            assert 0 < width <= count * sbw
            assert col + width <= nt == coverage.shape[1]
            assert 0 <= row < row + height <= coverage.shape[0]
            step = p["kt"] * sbw * TILE_BYTES[dtype]
            assert off % step == 0 and off // step + count <= p["bank_nsb"]
            assert col * (2 if p["glu"] else 1) == p["bank_t0"][bank] + off // step * sbw
            coverage[row : row + height, col : col + width] += 1
    assert np.all(coverage == 1)


def test_cpb_and_wave_count_are_grid_limited(host):
    p = _metadata(host, ttnn.bfloat8_b, 2048, 12288, 4, False)
    pf = fl._choose_prefill_config(host, p, 4, False, False)
    assert pf["cpb"] > 4
    dst = fl._choose_config(host, p, 128, False, False, None, None, None, 0.5)
    assert dst["cpb"] > 4
    p = _metadata(host, ttnn.bfloat8_b, 2048, 2048, 2, False)
    _launch(host, 4096, p)
    assert len(host.calls) >= 1
    host.compute_with_storage_grid_size = lambda: SimpleNamespace(x=4, y=4)
    _launch(host, 4096, p)
    assert all(len(slots) <= 16 for _, slots in host.calls)


@pytest.mark.parametrize("rows", [1, 512])
def test_cache_uses_descriptors_and_placement_but_refreshes_addresses(host, rows):
    p = _metadata(host, ttnn.bfloat8_b, 2048, 12288, 4, False)
    first = _launch(host, rows, p)
    assert len(fl._PROGRAMS if rows == 1 else fl._PF_PROGRAMS) == 1
    p["w"] = host.tensor((), ttnn.uint8, 0x5000)
    assert _launch(host, rows, p, addr=0x2000) is first
    assert _launch(host, rows, p, accessor=1) is not first
    assert _launch(host, rows, p, fidelity="hifi2") is not first
    assert _launch(host, rows, p, out32=True) is not first
    host.compute_with_storage_grid_size = lambda: SimpleNamespace(x=10, y=11)
    assert _launch(host, rows, p) is not first
    host.free = fl.L1_MARGIN + 192 * 1024
    tight = _launch(host, rows, p)
    assert tight is not first
    _audit(tight, host.calls[0][1], p, host.free)
    host.free = fl.L1_MARGIN
    with pytest.raises(ValueError, match="L1 overflow"):
        _launch(host, rows, p)
    assert not host.calls


def test_scale_tile_counted_at_limit(host):
    p = _metadata(host, ttnn.bfloat4_b, 32, 17, 2, True)
    kwargs = {"scale_tensor": host.tensor((1, 1, 1, 32), ttnn.bfloat16)}
    host.free = fl.L1_MARGIN + 3 * 2048 + 2 * 2 * 576 + 2048 + 2048
    _launch(host, 1, p, **kwargs)
    host.free -= 1
    with pytest.raises(ValueError, match="L1 overflow"):
        _launch(host, 1, p, **kwargs)
    assert not host.calls


@pytest.mark.parametrize("dtype", [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16])
def test_padded_k_and_partial_n_match_unblocked_integer_products(host, dtype):
    # Small integers are exactly representable in every format and order of accumulation.
    torch.manual_seed(71)
    x = torch.randint(-2, 3, (513, 95)).float()
    w = torch.randint(-2, 3, (1057, 95)).float()
    with pytest.raises(ValueError, match="in % 32"):
        fl.pack_weight(host, w, dtype)
    padded_x = torch.nn.functional.pad(x, (0, 1))
    p = fl.pack_weight(host, torch.nn.functional.pad(w, (0, 1)), dtype, sbw=2)
    raw = p["w"].data.reshape(-1, 8, 64).transpose(0, 1).reshape(8, -1)
    _launch(host, x.shape[0], p)
    y = torch.full((544, 1088), torch.nan)
    for program, slots in host.calls:
        kt, kw, sbw, *_ = program.kernels[2].compile_time_args
        assert len(program.kernels[2].compile_time_args) == 10  # K-chunked path
        for _, _, col, width, row, height, _, bank, off, count, *_ in slots:
            length = count * kt * sbw * TILE_BYTES[dtype]
            data = raw[bank, off : off + length].reshape(count, kt, sbw, -1)
            # Decode in the order the writer streams subblocks and K chunks to c1.
            if dtype == ttnn.bfloat16:
                vals = data.view(torch.bfloat16).float()
            else:
                body = data[..., 64:]
                if dtype == ttnn.bfloat4_b:
                    body = torch.stack((body & 15, body >> 4), -1).flatten(-2)
                    sign, bias = 8, 129
                else:
                    sign, bias = 128, 133
                vals = (body & (sign - 1)).float()
                vals[body >= sign] *= -1
                vals *= torch.exp2(data[..., :64].float() - bias).repeat_interleave(16, -1)
            w_block = (
                vals.reshape(count, kt, sbw, 2, 2, 16, 16)
                .permute(1, 3, 5, 0, 2, 4, 6)
                .reshape(kt * 32, count * sbw * 32)
            )
            rows = slice(row * 32, min(x.shape[0], (row + height) * 32))
            cols = slice(col * 32, (col + width) * 32)
            y[rows, cols] = 0
            for start in range(0, kt * 32, kw * 32):
                ks = slice(start, start + kw * 32)
                y[rows, cols] += padded_x[rows, ks] @ w_block[ks, : width * 32]
    assert torch.equal(y[: x.shape[0], : w.shape[0]], x @ w.T)


@pytest.mark.parametrize(
    "k,n,sbw,glu,min_workers",
    [
        (2048, 3072, 2, False, 48),
        (2048, 2048, 2, False, 48),
        (2048, 6144, 4, True, 64),
        (6144, 2048, 2, False, 48),
    ],
)
def test_prefill_projection_splits(host, k, n, sbw, glu, min_workers):
    p = _metadata(host, ttnn.bfloat8_b, k, n, sbw, glu)
    _launch(host, 512, p)
    ((program, slots),) = host.calls
    assert min_workers <= len(slots) <= 110
    _audit(program, slots, p, host.free)


@pytest.mark.parametrize("shape", [(1, 1, 1, 2048), (1, 1, 512, 1984), (1, 1, 512, 2080)])
def test_residual_must_cover_the_writer_range(host, shape):
    p = _metadata(host, ttnn.bfloat8_b, 2048, 2048, 2, False)
    full = host.tensor((1, 1, 512, 2048), ttnn.bfloat16)
    invalid = host.tensor(shape, ttnn.bfloat16)
    with pytest.raises(ValueError, match="tile stride"):
        _launch(host, 512, p, residual=invalid)
    with pytest.raises(ValueError, match="tile stride"):
        _launch(host, 512, p, residual=full, residual2=invalid)
    assert not host.calls


def test_scale_column_bounds(host):
    p = _metadata(host, ttnn.bfloat4_b, 32, 17, 2, True)
    scale = host.tensor((1, 1, 1, 5), ttnn.bfloat16)
    for col in (-1, 5):
        with pytest.raises(ValueError, match="scale_col"):
            _launch(host, 1, p, scale_tensor=scale, scale_col=col)
    assert not host.calls


@pytest.mark.parametrize("rows", [1, 512])
def test_lowest_free_region_limits_cached_programs(host, rows):
    p = _metadata(host, ttnn.bfloat8_b, 2048, 12288, 4, False)
    host.free = 4_000_000
    assert fl._l1_limit(host) == 1_499_136
    _launch(host, rows, p)
    host.free = 900_000
    host.blocks = [
        {"address": "1000000", "size": "900000", "allocated": "no"},
        {"address": "120000", "size": "880000", "allocated": "yes"},
        {"address": "0", "size": "120000", "allocated": "no"},
    ]
    with pytest.raises(ValueError, match="L1 overflow"):
        _launch(host, rows, p)
    assert not host.calls
    host.blocks.pop()
    assert fl._l1_limit(host) == 0
    del fl.ttnn.get_memory_view
    if rows > 32:
        with pytest.raises(ValueError, match="allocator view"):
            _launch(host, rows, p)
        assert not host.calls
    else:
        _launch(host, rows, p)
        assert len(host.calls) == 1


def test_wide_groups_and_l1_boundary(host):
    p = _metadata(host, ttnn.bfloat4_b, 3840, 15360, 4, True)
    cfg = fl._choose_prefill_config(host, p, 128, False, False)
    assert cfg["s_grp"] >= 6 and cfg["m_groups"] >= 6
    _launch(host, 4096, p)
    for program, slots in host.calls:
        _audit(program, slots, p, host.free)
    # MT_SUB=M_SUBS=S_GRP=KW=1, with one pair of gate/up tiles per output.
    minimum = 2 * 2048 + 2 * 4 * 576 + 4 * 4096 + 2 * 2 * 2048
    host.free = fl.L1_MARGIN + minimum
    cfg = fl._choose_prefill_config(host, p, 16, False, False)
    assert cfg["l1_bytes"] == minimum
    host.free -= 1
    assert fl._choose_prefill_config(host, p, 16, False, False) is None


def test_decode_preload_spreads_only_when_needed(host):
    p = _metadata(host, ttnn.bfloat16, 3840, 100001, 4, False)
    residual = host.tensor((1, 1, 1, p["n_out"]), ttnn.bfloat16)
    _launch(host, 1, p, residual=residual)
    assert len(host.calls[0][1]) == 8 * 6
    host.free = 500000
    with pytest.raises(ValueError, match="L1 overflow"):
        _launch(host, 1, p, residual=residual, cpb=6)
    _launch(host, 1, p, residual=residual)
    program, slots = host.calls[0]
    assert len(slots) == 8 * 7
    _audit(program, slots, p, host.free)


@pytest.mark.parametrize("rows", [1, 32])
def test_planned_decode_uses_the_same_tiles_without_allocator_reads(host, monkeypatch, rows):
    p = _metadata(host, ttnn.bfloat8_b, 2048, 3072, 4, False)
    reference = _launch(host, rows, p, out32=True)
    baseline = host.calls[0][1]

    def forbid(*args):
        pytest.fail("queried the allocator during decode")

    rng = np.random.default_rng(10)
    # Check complete, ordered tile products, including accumulation tails.
    x = rng.integers(-8, 8, size=(rows, p["kt"]))
    w = rng.integers(-8, 8, size=(p["kt"], p["nt_out"]))
    with monkeypatch.context() as mp:
        mp.setattr(fl.ttnn, "get_memory_view", forbid)
        for addr in (0x2000, 0x3000):
            with fl.dev_mod.decode_l1(host.free):
                assert fl.dev_mod.l1_free(host) == host.free
                assert _launch(host, rows, p, addr=addr, out32=True) is reference
                prog, slots = host.calls[0]
                _audit(prog, slots, p, host.free)
                assert [s[1:6] for s in slots] == [s[1:6] for s in baseline]
                y = np.zeros((rows, p["nt_out"]), dtype=np.int64)
                for _, _, col, width, *_ in slots:
                    y[:, col : col + width] += x @ w[:, col : col + width]
                np.testing.assert_array_equal(y, x @ w)
                with pytest.raises(ValueError, match="L1 overflow"), fl.dev_mod.decode_l1(fl.L1_MARGIN):
                    _launch(host, rows, p)
                assert fl.dev_mod.decode_span() == host.free
        assert fl.dev_mod.decode_span() is None
    host.free = 500_000
    assert fl.dev_mod.l1_free(host) == host.free
    with pytest.raises(ValueError, match="positive"), fl.dev_mod.decode_l1(0):
        pytest.fail("invalid span accepted")


@pytest.mark.parametrize("optimal", [False, True])
def test_decode_mesh_has_identical_placement_on_cold_and_cached_launches(host, monkeypatch, optimal):
    dev = fl.dev_mod
    monkeypatch.setattr(dev, "PLACE", "optimal")
    monkeypatch.setattr(fl.ttnn, "NOC", SimpleNamespace(NOC_1=1), raising=False)
    if optimal:
        host.get_optimal_dram_bank_to_logical_worker_assignment = lambda noc: [
            fl.ttnn.CoreCoord(10 - i, 9) for i in range(8)
        ]
    topology = dev.decode_topology(host)
    p = _metadata(host, ttnn.bfloat8_b, 2048, 3072, 4, False)
    original = _launch(host, 1, p, out32=True)
    ref = host.calls[0][1]
    monkeypatch.setattr(dev, "_PLACE", {})
    monkeypatch.setattr(fl, "_PROGRAMS", {})

    def forbidden(*args):
        pytest.fail("queried live mesh during decode")

    monkeypatch.setattr(host, "get_optimal_dram_bank_to_logical_worker_assignment", forbidden, raising=False)
    host.compute_with_storage_grid_size = host.dram_grid_size = forbidden
    monkeypatch.setattr(fl.ttnn, "get_memory_view", forbidden)
    with dev.decode_l1(host.free, topology=topology):
        assert dev.dram_banks(host) == 8 and dev.dram_banks(host, 4) == 4
        assert fl._l1_limit(host, launch=True) == host.free - fl.L1_MARGIN
        for _ in range(2):
            actual = _launch(host, 1, p, out32=True)
            assert host.calls[0][1] == ref
            for a, b in zip(actual.kernels, original.kernels, strict=True):
                assert a.core_ranges == b.core_ranges
                assert a.compile_time_args == b.compile_time_args
                assert a.runtime_args == b.runtime_args
            # Reconstruct output tile order from the real writer slots.
            x = np.arange(p["kt"], dtype=np.int64)
            w = np.arange(p["kt"] * p["nt_out"]).reshape(p["kt"], -1)
            y = np.zeros(p["nt_out"], dtype=np.int64)
            for _, _, col, width, *_ in host.calls[0][1]:
                y[col : col + width] += x @ w[:, col : col + width]
            np.testing.assert_array_equal(y, x @ w)
    assert dev._topology.get() is None
