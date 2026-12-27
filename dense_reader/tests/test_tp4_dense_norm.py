# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""TP4 dense layouts, exact reduction words and the producer's partial tile."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
import torch

ttnn = pytest.importorskip("ttnn")

from dense_reader import fast_linear, fast_rmsnorm as norm  # noqa: E402

BF16 = ttnn.bfloat16
L1 = ttnn.L1_MEMORY_CONFIG


@pytest.mark.parametrize("kt, workers", [(0, 110), (3553, 110)])
def test_impossible_dense_slices_fail(kt, workers):
    with pytest.raises(ValueError, match="positive width|packed tiles"):
        norm._partition_tp4(kt, workers)


def test_dense_slices_cover_every_row_once():
    slices = norm._partition_dense_slices(208, 110)
    assert [i for start, size in slices for i in range(start, start + size)] == list(range(208))
    assert all(start // 32 == (start + size - 1) // 32 for start, size in slices)


def test_program_arguments_are_owned_until_submission():
    entered, release, attempted, second = Event(), Event(), Event(), Event()
    submitted = []
    args = [None]

    @norm._serialized_tp4
    def launch(value):
        args[0] = value
        if value == 1:
            entered.set()
            assert release.wait(3)
        else:
            second.set()
        submitted.append(args[0])

    def other():
        attempted.set()
        launch(2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_job = pool.submit(launch, 1)
        assert entered.wait(3)
        second_job = pool.submit(other)
        try:
            assert attempted.wait(3)
            assert not second.wait(0.1)
        finally:
            release.set()
        first_job.result(timeout=3)
        second_job.result(timeout=3)
    assert submitted == [1, 2]


def test_stock_matmul_does_not_serialize_calls():
    entered, release, second = Event(), Event(), Event()

    class StopBeforeDispatch(Exception):
        pass

    def first_device():
        entered.set()
        assert release.wait(3)
        raise StopBeforeDispatch

    def second_device():
        second.set()
        raise StopBeforeDispatch

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(fast_linear.matmul, SimpleNamespace(device=first_device), {})
        assert entered.wait(3)
        other = pool.submit(fast_linear.matmul, SimpleNamespace(device=second_device), {})
        try:
            assert second.wait(1)
        finally:
            release.set()
        for job in (first, other):
            with pytest.raises(StopBeforeDispatch):
                job.result(timeout=3)


def test_only_admitted_scope_pins_linear_tuning(monkeypatch):
    grid = SimpleNamespace(x=11, y=10)
    dev = SimpleNamespace(compute_with_storage_grid_size=lambda: grid)
    packed = dict(bank_valid=(8,), sbw=2, kt=32, tb=576, glu=False, dtype=ttnn.bfloat4_b)

    def config():
        cfg = fast_linear._choose_config(dev, packed, 1, False, False, 1, 2, None, 0.5)
        return cfg["ring"], cfg["x_stream"]

    monkeypatch.setenv("TENSIX_FAST_LINEAR_RESIDENT_X", "0")
    monkeypatch.setenv("TENSIX_FAST_LINEAR_DECODE_RING", "1")
    admitted_scope = fast_linear.tp4_decode_scope()
    topology = fast_linear.dev_mod.DecodeTopology(grid, 1, None)
    with fast_linear.dev_mod.decode_l1(1_000_000, topology=topology):
        assert config() == (1, 1)
        monkeypatch.setenv("TENSIX_FAST_LINEAR_RESIDENT_X", "1")
        monkeypatch.setenv("TENSIX_FAST_LINEAR_DECODE_RING", "3")
        assert config() == (3, 0)
        with admitted_scope():
            assert config() == (1, 1)
        assert config() == (3, 0)


class TensorShape:
    dtype = BF16

    def __init__(self, dev, shape, layout=ttnn.TILE_LAYOUT):
        self.dev = dev
        self.shape = shape
        self.layout = layout

    def device(self):
        return self.dev

    def memory_config(self):
        return SimpleNamespace(buffer_type=ttnn.BufferType.L1, is_sharded=lambda: False)


@pytest.mark.parametrize("path", ["add", "post_pre"])
@pytest.mark.parametrize("invalid", ["batch", "rank", "width", "zero", "residual", "mesh"])
def test_rejects_invalid_tp4_layout_before_dispatch(path, invalid):
    dev = object()
    y = TensorShape(dev, (1, 1, 32, 128))
    x = TensorShape(dev, (1, 1, 1, 1024))
    w = TensorShape(dev, (1, 1, 32, 32), ttnn.ROW_MAJOR_LAYOUT)
    wp = TensorShape(dev, (1, 1, 32, 32))
    if invalid == "batch":
        y.shape = (2, 1, 32, 128)
    elif invalid == "rank":
        y.shape = (1, 32, 128)
    elif invalid == "width":
        y.shape = (1, 1, 32, 96)
    elif invalid == "zero":
        w.shape = (1, 1, 0, 32)
    elif invalid == "residual":
        x.shape = (1, 2, 1, 1024)
    else:
        w.dev = object()
    with pytest.raises(ValueError, match="shape|weight"):
        if path == "add":
            norm.reduce4_add_rmsnorm(y, x, w, 0)
        else:
            norm.reduce4_post_pre_rmsnorm(y, x, wp, 0, w, 0)


def upload(dev, values, layout=ttnn.TILE_LAYOUT, mc=L1):
    return ttnn.from_torch(values.bfloat16(), dtype=BF16, layout=layout, device=dev, memory_config=mc)


def pack(values, tail):
    k = values.numel()
    n = (k + 1023) // 1024
    padded = torch.full((n * 1024,), tail, dtype=torch.bfloat16)
    padded[:k] = values
    return padded.view(n, 32, 32).transpose(0, 1).reshape(1, 1, 32, n * 32)


def unpack(value):
    return ttnn.to_torch(value).reshape(32, -1, 32).transpose(0, 1).reshape(-1)


def words(x):
    return x.bfloat16().contiguous().view(torch.int16)


@pytest.mark.device
@pytest.mark.parametrize("k,post", [(5120, False), (6656, True)])
def test_tp4_norm_words_and_poisoned_tail(device, k, post):
    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("TP4 dense decode norms require Blackhole")
    v = torch.ones(k, dtype=torch.bfloat16)
    y = upload(device, torch.cat([pack(v * p, 99 + i) for i, p in enumerate((1, 2, 4, 9))], -1))
    w = upload(device, v.reshape(1, 1, k // 32, 32), ttnn.ROW_MAJOR_LAYOUT)
    x = upload(device, pack(v * 16, -89))
    if post:
        p = upload(device, pack(v, 77), mc=ttnn.DRAM_MEMORY_CONFIG)
        x = upload(device, pack(v, -89))
        out, h = norm.reduce4_post_pre_rmsnorm(y, x, p, 0, w, 0)
        expected = v * 2
    else:
        out, h = norm.reduce4_add_rmsnorm(y, x, w, 0, dense_x_out=True)
        expected = v * 32
    packed = unpack(out)
    assert tuple(out.shape) == (1, 1, 32, ((k + 1023) // 1024) * 32)
    assert tuple(h.shape) == (1, 1, 1, k)
    assert torch.equal(words(packed[:k]), words(expected))
    assert torch.equal(words(packed[k:]), torch.zeros_like(words(packed[k:])))
    assert torch.equal(words(ttnn.to_torch(h).flatten()), words(v))


@pytest.mark.device
def test_dense_producer_clears_reused_partial_tile(device):
    k, n = 64, 6656
    rng = torch.Generator().manual_seed(902)
    x = upload(device, torch.randn(1, 1, 1, k, generator=rng))
    packed = fast_linear.pack_weight(device, torch.randn(n, k, generator=rng), ttnn.bfloat4_b)
    reference = fast_linear.matmul(x, packed, memory_config=L1)
    known_nonzero = upload(device, torch.full((1, 1, 32, 7 * 32), 89.0))
    address = known_nonzero.buffer_address()
    ttnn.deallocate(known_nonzero)
    with fast_linear.tp4_decode_scope()():
        out = fast_linear.matmul(x, packed, memory_config=L1, dense_out=True)
    assert out.buffer_address() == address
    result = words(unpack(out))
    assert torch.equal(result[:n], words(ttnn.to_torch(reference).flatten()))
    assert torch.equal(result[n:], torch.zeros_like(result[n:]))


@pytest.mark.device
@pytest.mark.parametrize("x_shape", [(1, 64), (1, 1, 8, 64)])
def test_stock_dense_output_retains_rank_two_multirow_and_odd_width(device, x_shape):
    rng = torch.Generator().manual_seed(101)
    x = upload(device, torch.randn(*x_shape, generator=rng))
    packed = fast_linear.pack_weight(device, torch.randn(33, 64, generator=rng), ttnn.bfloat4_b)
    reference = fast_linear.matmul(x, packed, memory_config=L1)
    dense = fast_linear.matmul(x, packed, memory_config=L1, dense_out=True)
    assert tuple(dense.shape) == (1, 1, 32, 32)
    assert torch.equal(words(unpack(dense)[:33]), words(ttnn.to_torch(reference).reshape(-1, 33)[0]))
