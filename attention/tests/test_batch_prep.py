# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import math
import os

import pytest
import torch

ttnn = pytest.importorskip("ttnn")
from attention.batch_prep import batch_attention_prep, supports_shape  # noqa: E402
from common.device import worker_grid  # noqa: E402


def open_blackhole(trace=False):
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") == "1":
        pytest.skip("requires fast dispatch")
    if not ttnn.get_num_devices():
        pytest.skip("requires a device or simulator")
    dev = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 1), physical_device_ids=[0], trace_region_size=(8 << 20) if trace else 0
    )
    if dev.arch() != ttnn.Arch.BLACKHOLE:
        ttnn.close_device(dev)
        pytest.skip("batch attention preparation requires Blackhole")
    return dev


def sticks(t, dtype=ttnn.int32, device=None):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def words(t):
    return ttnn.to_torch(t).view(torch.int16)


class PrepCase:
    def __init__(self, dev, users, heads, kv_heads, dim, *, deep_table=False):
        self.dev, self.users, self.heads, self.kv_heads, self.dim = dev, users, heads, kv_heads, dim
        grid = worker_grid(dev)
        coords = [ttnn.CoreCoord(u % grid.x, u // grid.x) for u in range(users)]
        # Use the runner's full-row and partial-row layout for native QKV split and SDPA.
        full, rest = divmod(users, grid.x)
        ranges = []
        if full:
            ranges.append(ttnn.CoreRange(coords[0], coords[full * grid.x - 1]))
        if rest:
            ranges.append(ttnn.CoreRange(coords[full * grid.x], coords[-1]))
        grid = ttnn.CoreRangeSet(ranges)

        def shard(h):
            return ttnn.create_sharded_memory_config(
                (h, dim),
                grid,
                ttnn.ShardStrategy.HEIGHT,
                ttnn.ShardOrientation.ROW_MAJOR,
                use_height_and_width_as_shard_shape=True,
            )

        self.heads_mc = shard(32)
        self.q_mc = shard(math.ceil(heads / 32) * 32)
        self.gen = torch.Generator().manual_seed(4925 + users + dim)
        self.nt, self.blocks, self.eps = dim // 32, 5, 1e-6
        self.cache_shape = (
            max((users + 2) * self.blocks, 133 if deep_table else 0),
            kv_heads,
            32,
            dim,
        )
        self.k0 = self.rand(self.cache_shape)
        self.v0 = self.rand(self.cache_shape)
        self.k_ref, self.v_ref = self.tile(self.k0), self.tile(self.v0)
        self.k_new, self.v_new = self.tile(self.k0), self.tile(self.v0)
        self.weights = [
            sticks(self.rand((1, 1, self.nt, 32)), ttnn.bfloat16, dev) for _ in range(2)
        ]
        # Two unused physical slots. Reverse the user order and permute the pages within a slot.
        slots = torch.arange(users, 0, -1, dtype=torch.int32)
        table = slots[:, None] * self.blocks + torch.tensor([3, 0, 4, 2, 1], dtype=torch.int32)
        self.first_block = 15 if deep_table else 0
        if deep_table:
            wide = torch.full((users, 133), -1, dtype=torch.int32)
            wide[:, self.first_block : self.first_block + self.blocks] = table
            table = wide
        self.table = sticks(table, device=dev)
        freq = 1e-6 ** (torch.arange(dim // 2) * 2.0 / dim)
        phase = torch.arange((self.first_block + self.blocks) * 32)[:, None] * freq
        phase = torch.cat((phase, phase), dim=1)
        self.cos, self.sin = phase.cos(), phase.sin()

    def rand(self, shape):
        return torch.randn(shape, generator=self.gen).to(torch.bfloat16)

    def tile(self, x, *, device=True):
        return ttnn.from_torch(
            x.to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.dev if device else None,
        )

    def inputs(self, step):
        users, d = self.users, self.dim
        p = torch.tensor([31, 32, 63, 64, 95, 96, 15, 16], dtype=torch.int32)
        p = p.repeat(math.ceil(users / len(p)))[:users] + step + self.first_block * 32
        qkv = self.rand((1, 1, users, (self.heads + 2 * self.kv_heads) * d))
        trig = [x[p].reshape(1, 1, users, d) for x in (self.cos, self.sin)]
        return [self.tile(t, device=False) for t in (qkv, *trig)] + [sticks(p)]

    def ref(self, data):
        qkv, cos, sin, p = data
        q, k, v = ttnn.experimental.nlp_create_qkv_heads_decode(
            qkv, num_heads=self.heads, num_kv_heads=self.kv_heads, memory_config=self.heads_mc
        )
        sc, sn = [
            ttnn.interleaved_to_sharded(ttnn.transpose(t, 1, 2), self.heads_mc) for t in (cos, sin)
        ]
        config = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

        def prep(t, weight):
            mc, l1 = t.memory_config(), ttnn.L1_MEMORY_CONFIG
            t = ttnn.rms_norm(
                ttnn.to_memory_config(t, l1),
                epsilon=self.eps,
                weight=weight,
                compute_kernel_config=config,
                memory_config=l1,
            )
            return ttnn.experimental.rotary_embedding_hf(
                ttnn.to_memory_config(t, mc), sc, sn, is_decode_mode=True
            )

        q, k = prep(q, self.weights[0]), prep(k, self.weights[1])
        for cache, rows in ((self.k_ref, k), (self.v_ref, v)):
            ttnn.experimental.paged_update_cache(
                cache, rows, update_idxs_tensor=p, page_table=self.table
            )
        return q

    def new(self, data):
        qkv, cos, sin, p = data
        out = batch_attention_prep(
            qkv,
            cos,
            sin,
            *self.weights,
            self.k_new,
            self.v_new,
            p,
            self.table,
            heads=self.heads,
            kv_heads=self.kv_heads,
            head_dim=self.dim,
            eps=self.eps,
            output_memory_config=self.q_mc,
        )
        assert out is not None
        return out

    def compare(self, ref, new):
        assert tuple(ref.shape) == tuple(new.shape)
        assert ref.memory_config() == new.memory_config()
        for name, a, b in (
            ("Q", ref, new),
            ("K", self.k_ref, self.k_new),
            ("V", self.v_ref, self.v_new),
        ):
            a, b = words(a), words(b)
            bad = (a != b).nonzero()
            if len(bad):
                idx = tuple(bad[0].tolist())
                pytest.fail(
                    f"{name}: {len(bad)}/{a.numel()} words differ, first {idx}: "
                    f"{a[idx].item() & 0xFFFF:04x} != {b[idx].item() & 0xFFFF:04x}"
                )
        # Native split does not initialize all padded heads. Verify the new writer's
        # padding separately from the equality comparison of the logical Q tensor.
        if tuple(new.shape) != tuple(new.padded_shape):
            full = words(ttnn.reshape(new, new.padded_shape))
            assert not full[:, :, self.heads :, :].any()


@pytest.fixture(scope="module")
def blackhole(request):
    if request.config.getoption("--host-only", default=False):
        pytest.skip("requires a device (--host-only)")
    dev = open_blackhole(trace=True)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


@pytest.mark.parametrize("users", range(1, 33))
def test_batch_prep_words(blackhole, users):
    case = PrepCase(blackhole, users, 32, 8, 128)
    data = [ttnn.to_device(t, blackhole) for t in case.inputs(0)]
    case.compare(case.ref(data), case.new(data))


def test_batch_prep_wide_table(blackhole):
    case = PrepCase(blackhole, 8, 32, 8, 128, deep_table=True)
    for step in (0, 1):
        data = [ttnn.to_device(t, blackhole) for t in case.inputs(step)]
        case.compare(case.ref(data), case.new(data))


@pytest.mark.parametrize(
    ("users", "heads", "kv_heads", "dim"),
    [
        (1, 16, 8, 64),
        (8, 32, 8, 128),
        (32, 40, 8, 128),
        (8, 64, 8, 128),
        (8, 16, 4, 192),
        (8, 16, 4, 256),
    ],
)
def test_batch_prep_replay(blackhole, users, heads, kv_heads, dim):
    if not supports_shape(blackhole, heads, kv_heads, dim):
        pytest.skip("head geometry requires more workers")
    case = PrepCase(blackhole, users, heads, kv_heads, dim)
    data = [ttnn.to_device(t, blackhole) for t in case.inputs(0)]
    case.compare(case.ref(data), case.new(data))
    trace = ttnn.begin_trace_capture(blackhole, cq_id=0)
    result = case.new(data)
    ttnn.end_trace_capture(blackhole, trace, cq_id=0)
    try:
        for step in (1, 2):
            host = case.inputs(step)
            for h, d in zip(host, data, strict=True):
                ttnn.copy_host_to_device_tensor(h, d)
            ttnn.execute_trace(blackhole, trace, cq_id=0, blocking=True)
            case.compare(case.ref(data), result)
    finally:
        ttnn.release_trace(blackhole, trace)
