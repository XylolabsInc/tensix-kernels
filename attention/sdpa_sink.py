# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""sdpa_sink.py: single-dispatch paged GQA decode attention with optional per-head sinks.

  sinks_packed = pack_sinks(device, sinks_1d, kv_heads=G)
  o = paged_sdpa_sink_decode(
      q, k_cache, v_cache, cur_pos, page_table,
      heads=H, kv_heads=G, head_dim=D, scale=scale,
      sinks=sinks_packed, sliding_window=W, splits=S,
  )

Takes q [1, 1, H, D] (bfloat16 TILE, e.g. from attention_prep), unified paged caches
k_cache / v_cache [blocks, G, 32, D] (bfloat16 TILE in DRAM), on-device int32 cur_pos [1]
and page_table [1, blocks] (ROW_MAJOR), and optional pre-packed per-head attention sinks
[1, G, 32, 32] (float32 TILE). Returns the concatenated head output o [1, 1, 1, H * D]
(bfloat16 TILE, L1 by default), trace-safe across any decode position.

When splits == 1, one core per KV head computes online FP32 FlashAttention (initialized from
m0 = sink, l0 = 1 when sinks is given, or m0 = -1e30, l0 = 0 otherwise) and writes o directly.
When splits > 1, G * splits cores process disjoint block ranges into L1 partial records and
G cores merge those partials in FP32 and write o.
"""

import math
import struct
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as cdev  # noqa: E402
from common import source as src  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"
TILE = 32
TB = 2048
FB = 4096

# Stage 1 CB indices (matches sdpa_sink_{reader,compute,writer}.cpp)
S1_CB = {
    "q": 0, "k": 1, "v": 2, "m0": 3, "l0": 4, "mask": 5, "one": 6,
    "meta": 8, "scr": 9,
    "s": 10, "m_cur": 11, "m_a": 12, "m_b": 13, "alpha": 14, "p": 15,
    "out": 16,
    "l_a": 18, "l_b": 19, "acc_a": 20, "acc_b": 21, "inv_l": 23,
    "wscr": 24, "m_fpu": 26, "alpha_fpu": 27,
}
# Stage 2 merge CB indices (matches sdpa_sink_merge_{reader,compute}.cpp + sdpa_sink_writer.cpp)
S2_CB = {
    "m": 0, "l": 1, "acc": 2,
    "meta": 8, "scr": 9,
    "M": 10, "w": 11, "l_a": 12, "l_b": 13, "acc_a": 14,
    "out": 16, "inv_l": 17, "wscr": 24,
}

_S1_PROGS = {}
_S2_PROGS = {}


def _bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _source(name: str) -> str:
    return src.load(KERNELS, name)


B8 = 1088


def _tile_bytes(dtype):
    if dtype in (ttnn.float32, ttnn.uint32):
        return FB
    if dtype == ttnn.bfloat8_b:
        return B8
    return TB


def _make_cbs(specs, grid):
    out = []
    for idx, tiles, dtype in specs:
        pb = _tile_bytes(dtype)
        out.append(
            ttnn.CBDescriptor(
                total_size=tiles * pb,
                core_ranges=grid,
                format_descriptors=[ttnn.CBFormatDescriptor(idx, dtype, pb)],
            )
        )
    return out


def _check_fit(stage, needed, limit, *outputs):
    if limit is not None and needed > limit:
        for out in outputs:
            ttnn.deallocate(out)
        raise ValueError(f"sdpa_sink: stage-{stage} CBs {needed} B exceed device L1 {limit} B")


def _cores_list(device, n: int):
    g = cdev.worker_grid(device)
    cap = g.x * g.y
    if n > cap:
        raise ValueError(f"sdpa_sink: requested {n} cores, device grid has {cap}")
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(n)]
    ranges = []
    full_rows = n // g.x
    rem = n % g.x
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, full_rows - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return coords, ttnn.CoreRangeSet(set(ranges))


def pack_sinks(device, sinks_1d: torch.Tensor, kv_heads: int, *, memory_config=None, mesh_shard: bool = False):
    """Pack per-head attention sinks [H] into [1, G, 32, 32] float32 TILE tensor for sdpa_sink."""
    s = sinks_1d.detach().to(torch.float32).reshape(-1)
    heads = s.numel()
    if heads % kv_heads != 0:
        raise ValueError(f"pack_sinks: heads {heads} not divisible by kv_heads {kv_heads}")
    gqa = heads // kv_heads
    if gqa > TILE:
        raise ValueError(f"pack_sinks: gqa {gqa} exceeds tile height {TILE}")
    packed = torch.full((1, kv_heads, TILE, TILE), -1e30, dtype=torch.float32)
    for g in range(kv_heads):
        vals = s[g * gqa : (g + 1) * gqa].unsqueeze(1).expand(gqa, TILE)
        packed[0, g, :gqa, :] = vals
    mc = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
    kw = {}
    if getattr(device, "get_num_devices", lambda: 1)() > 1:
        kw["mesh_mapper"] = (
            ttnn.ShardTensorToMesh(device, dim=1) if mesh_shard else ttnn.ReplicateTensorToMesh(device)
        )
    return ttnn.from_torch(
        packed, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc, **kw
    )


def paged_sdpa_sink_decode(
    q,
    k_cache,
    v_cache,
    cur_pos,
    page_table,
    *,
    heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float,
    sinks=None,
    sliding_window: int = 0,
    splits: int = 1,
    memory_config=None,
):
    """Paged GQA decode attention with optional per-head sinks, returning concatenated [1, 1, 1, H * D]."""
    if heads <= 0 or kv_heads <= 0 or heads % kv_heads != 0:
        raise ValueError(f"sdpa_sink: invalid heads={heads} kv_heads={kv_heads}")
    gqa = heads // kv_heads
    if gqa > TILE:
        raise ValueError(f"sdpa_sink: gqa={gqa} exceeds {TILE}")
    if head_dim <= 0 or head_dim % TILE != 0:
        raise ValueError(f"sdpa_sink: head_dim={head_dim} must be a positive multiple of {TILE}")
    if splits < 1:
        raise ValueError(f"sdpa_sink: splits={splits} must be >= 1")
    if sliding_window < 0:
        raise ValueError(f"sdpa_sink: sliding_window={sliding_window} must be >= 0")

    dev = q.device()
    d_t = head_dim // TILE
    blocks = int(page_table.shape[-1])
    t_bytes = blocks * 4
    scr_tiles = d_t + math.ceil((192 + t_bytes) / TB)
    mc_out = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
    has_sinks = 1 if sinks is not None else 0
    if has_sinks and (sinks.dtype != ttnn.float32 or sinks.layout != ttnn.TILE_LAYOUT):
        raise ValueError(f"sdpa_sink: sinks must be float32 TILE, got {sinks.dtype} {sinks.layout}")
    sinks_t = sinks if sinks is not None else q
    split_out = 1 if splits > 1 else 0

    l1_limit = cdev.l1_free(dev)
    n_cores = kv_heads * splits
    if split_out:
        out1 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n_cores * TILE, (2 + d_t) * TILE]),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            dev,
            ttnn.L1_MEMORY_CONFIG,
        )
    else:
        out1 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, heads * head_dim]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            dev,
            mc_out,
        )

    io1 = [q, k_cache, v_cache, sinks_t, cur_pos, page_table, out1]
    q_a, k_a, v_a = q.buffer_address(), k_cache.buffer_address(), v_cache.buffer_address()
    s_a, p_a, t_a, o1_a = (
        sinks_t.buffer_address(),
        cur_pos.buffer_address(),
        page_table.buffer_address(),
        out1.buffer_address(),
    )

    k1 = (
        cdev.cache_device_id(dev),
        kv_heads,
        gqa,
        d_t,
        sliding_window,
        splits,
        has_sinks,
        blocks,
        _bits(scale),
        str(k_cache.dtype),
        str(v_cache.dtype),
        str(q.dtype),
        str(sinks_t.dtype),
        str(q.memory_config()),
        str(k_cache.memory_config()),
        str(v_cache.memory_config()),
        str(sinks_t.memory_config()),
        str(cur_pos.memory_config()),
        str(page_table.memory_config()),
        str(out1.memory_config()),
    )
    entry1 = _S1_PROGS.get(k1)
    if entry1 is None:
        s1_specs = [
            (S1_CB["q"], d_t, ttnn.bfloat16),
            (S1_CB["k"], 2 * d_t, k_cache.dtype),
            (S1_CB["v"], 2 * d_t, v_cache.dtype),
            (S1_CB["m0"], 1, ttnn.float32),
            (S1_CB["l0"], 1, ttnn.float32),
            (S1_CB["mask"], 2, ttnn.float32),
            (S1_CB["one"], 1, ttnn.float32),
            (S1_CB["meta"], 1, ttnn.uint32),
            (S1_CB["scr"], scr_tiles, ttnn.bfloat16),
            (S1_CB["s"], 1, ttnn.float32),
            (S1_CB["m_cur"], 1, ttnn.float32),
            (S1_CB["m_a"], 1, ttnn.float32),
            (S1_CB["m_b"], 1, ttnn.float32),
            (S1_CB["alpha"], 1, ttnn.float32),
            (S1_CB["p"], 1, ttnn.float32),
            (S1_CB["l_a"], 1, ttnn.float32),
            (S1_CB["l_b"], 1, ttnn.float32),
            (S1_CB["acc_a"], d_t, ttnn.float32),
            (S1_CB["acc_b"], d_t, ttnn.float32),
            (S1_CB["inv_l"], 1, ttnn.float32),
            (S1_CB["m_fpu"], 1, ttnn.float32),
            (S1_CB["alpha_fpu"], 1, ttnn.float32),
        ]
        if split_out:
            s1_specs.append((S1_CB["out"], 2 + d_t, ttnn.float32))
        else:
            s1_specs.append((S1_CB["out"], d_t, ttnn.bfloat16))
            s1_specs.append((S1_CB["wscr"], 4, ttnn.bfloat16))
        s1_bytes = sum(n * _tile_bytes(dt) for _, n, dt in s1_specs)
        _check_fit(1, s1_bytes, l1_limit, out1)

        coords, grid = _cores_list(dev, n_cores)
        r_cta = (
            list(ttnn.TensorAccessorArgs(q).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(k_cache).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(v_cache).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(sinks_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(cur_pos).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(page_table).get_compile_time_args())
            + [kv_heads, gqa, d_t, sliding_window, splits, has_sinks, t_bytes, blocks, _tile_bytes(k_cache.dtype)]
        )
        w_cta = list(ttnn.TensorAccessorArgs(out1).get_compile_time_args()) + [gqa, d_t, splits, split_out, d_t]
        c_cta = [d_t, _bits(scale), split_out, gqa]

        r_rta, w_rta = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(coords):
            r_rta[c.x][c.y] = [q_a, k_a, v_a, s_a, p_a, t_a, i // splits, i % splits]
            w_rta[c.x][c.y] = [o1_a, i // splits, i % splits]

        utd1 = [ttnn.UnpackToDestMode.Default] * 64
        for name in ("m0", "l0", "mask", "m_cur", "m_a", "m_b", "alpha", "l_a", "l_b", "acc_a", "acc_b"):
            utd1[S1_CB[name]] = ttnn.UnpackToDestMode.UnpackToDestFp32

        k_r1 = ttnn.KernelDescriptor(
            kernel_source=_source("sdpa_sink_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=grid,
            compile_time_args=r_cta,
            runtime_args=r_rta,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_w1 = ttnn.KernelDescriptor(
            kernel_source=_source("sdpa_sink_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=grid,
            compile_time_args=w_cta,
            runtime_args=w_rta,
            config=ttnn.WriterConfigDescriptor(),
        )
        ccfg1 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        ccfg1.unpack_to_dest_mode = utd1
        k_c1 = ttnn.KernelDescriptor(
            kernel_source=_source("sdpa_sink_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=grid,
            compile_time_args=c_cta,
            config=ccfg1,
        )
        prog1 = ttnn.ProgramDescriptor(kernels=[k_r1, k_w1, k_c1], semaphores=[], cbs=_make_cbs(s1_specs, grid))
        _S1_PROGS[k1] = (prog1, coords, s1_bytes)
    else:
        prog1, coords, s1_bytes = entry1
        _check_fit(1, s1_bytes, l1_limit, out1)
        r_rta, w_rta = prog1.kernels[0].runtime_args, prog1.kernels[1].runtime_args
        for c in coords:
            ra = r_rta[c.x][c.y]
            ra[0], ra[1], ra[2], ra[3], ra[4], ra[5] = q_a, k_a, v_a, s_a, p_a, t_a
            w_rta[c.x][c.y][0] = o1_a

    res1 = ttnn.generic_op(io1, prog1)
    if not split_out:
        return res1

    # Stage 2: G * d_splits cores merge S partial records and write concatenated o [1, 1, 1, H * D]
    out2 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, heads * head_dim]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        dev,
        mc_out,
    )
    g2 = cdev.worker_grid(dev)
    cap2 = min(g2.x * g2.y, 64)
    d_splits = 1
    for ds in range(d_t, 0, -1):
        if d_t % ds == 0 and kv_heads * ds <= cap2:
            d_splits = ds
            break
    d_cnt = d_t // d_splits
    io2 = [res1, cur_pos, out2]
    p_a2, o2_a = res1.buffer_address(), out2.buffer_address()
    k2 = (
        cdev.cache_device_id(dev),
        kv_heads,
        gqa,
        d_t,
        splits,
        d_splits,
        sliding_window,
        blocks,
        str(res1.memory_config()),
        str(cur_pos.memory_config()),
        str(out2.memory_config()),
    )
    entry2 = _S2_PROGS.get(k2)
    if entry2 is None:
        s2_specs = [
            (S2_CB["m"], splits, ttnn.float32),
            (S2_CB["l"], splits, ttnn.float32),
            (S2_CB["acc"], splits * d_cnt, ttnn.float32),
            (S2_CB["meta"], 1, ttnn.uint32),
            (S2_CB["scr"], 1, ttnn.bfloat16),
            (S2_CB["M"], 1, ttnn.float32),
            (S2_CB["w"], splits, ttnn.float32),
            (S2_CB["l_a"], 1, ttnn.float32),
            (S2_CB["l_b"], 1, ttnn.float32),
            (S2_CB["acc_a"], d_cnt, ttnn.float32),
            (S2_CB["out"], d_cnt, ttnn.bfloat16),
            (S2_CB["inv_l"], 1, ttnn.float32),
            (S2_CB["wscr"], 4, ttnn.bfloat16),
        ]
        s2_bytes = sum(n * _tile_bytes(dt) for _, n, dt in s2_specs)
        _check_fit(2, s2_bytes, l1_limit, res1, out2)

        coords2, grid2 = _cores_list(dev, kv_heads * d_splits)
        r2_cta = (
            list(ttnn.TensorAccessorArgs(res1).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(cur_pos).get_compile_time_args())
            + [d_t, splits, d_cnt, sliding_window, blocks]
        )
        w2_cta = list(ttnn.TensorAccessorArgs(out2).get_compile_time_args()) + [gqa, d_t, 1, 0, d_cnt]
        c2_cta = [d_cnt, splits, gqa]
        r2_rta, w2_rta = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for idx2, c in enumerate(coords2):
            g = idx2 // d_splits
            d_off = (idx2 % d_splits) * d_cnt
            r2_rta[c.x][c.y] = [p_a2, p_a, g, d_off]
            w2_rta[c.x][c.y] = [o2_a, g, d_off]
        utd2 = [ttnn.UnpackToDestMode.Default] * 64
        for name in ("m", "l", "M", "l_a", "l_b"):
            utd2[S2_CB[name]] = ttnn.UnpackToDestMode.UnpackToDestFp32

        k_r2 = ttnn.KernelDescriptor(
            kernel_source=_source("sdpa_sink_merge_reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=grid2,
            compile_time_args=r2_cta,
            runtime_args=r2_rta,
            config=ttnn.ReaderConfigDescriptor(),
        )
        k_w2 = ttnn.KernelDescriptor(
            kernel_source=_source("sdpa_sink_writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=grid2,
            compile_time_args=w2_cta,
            runtime_args=w2_rta,
            config=ttnn.WriterConfigDescriptor(),
        )
        ccfg2 = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        ccfg2.unpack_to_dest_mode = utd2
        k_c2 = ttnn.KernelDescriptor(
            kernel_source=_source("sdpa_sink_merge_compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=grid2,
            compile_time_args=c2_cta,
            config=ccfg2,
        )
        prog2 = ttnn.ProgramDescriptor(kernels=[k_r2, k_w2, k_c2], semaphores=[], cbs=_make_cbs(s2_specs, grid2))
        _S2_PROGS[k2] = (prog2, coords2, s2_bytes)
    else:
        prog2, coords2, s2_bytes = entry2
        _check_fit(2, s2_bytes, l1_limit, res1, out2)
        r2_rta, w2_rta = prog2.kernels[0].runtime_args, prog2.kernels[1].runtime_args
        for c in coords2:
            r2_rta[c.x][c.y][0] = p_a2
            r2_rta[c.x][c.y][1] = p_a
            w2_rta[c.x][c.y][0] = o2_a

    res2 = ttnn.generic_op(io2, prog2)
    ttnn.deallocate(res1)
    return res2
