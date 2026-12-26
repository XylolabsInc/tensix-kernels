# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

"""Pack batched Q and write normalized K and raw V directly into disjoint BF16 pages."""

from itertools import chain

import ttnn
from common import device as cdev

from .prep import FB, TB, TILE, _accessor, _bits, _cb, _cores, _crs, _kernel, _split


def supports_shape(device, heads, kv_heads, head_dim):
    """Check geometry for the paired normalization and rotation workers."""
    if device is None or device.get_num_devices() != 1 or device.arch() != ttnn.Arch.BLACKHOLE:
        return False
    grid = cdev.worker_grid(device)
    return (
        1 <= heads <= 64
        and 1 <= kv_heads <= min(32, heads)
        and heads % kv_heads == 0
        and head_dim in (64, 128, 192, 256)
        and heads + kv_heads <= grid.x * grid.y
    )


def batch_attention_prep(
    qkv,
    cos,
    sin,
    q_weight,
    k_weight,
    key,
    value,
    positions,
    page_table,
    *,
    heads,
    kv_heads,
    head_dim,
    eps,
    output_memory_config,
):
    """Return sharded Q [1,B,H,D] and update K/V, or return None for an unsupported layout.

    Each of the 1..32 projected rows uses the corresponding cos/sin row, position, and
    page-table row. The caller owns the table and must give each row disjoint physical
    pages. Negative or out-of-range positions and invalid page entries skip the write.
    """
    device = qkv.device()
    if not supports_shape(device, heads, kv_heads, head_dim):
        return None
    source_shape = tuple(qkv.shape)
    if len(source_shape) != 4:
        return None
    users = source_shape[2]
    width = (heads + 2 * kv_heads) * head_dim
    if not 1 <= users <= TILE or source_shape != (1, 1, users, width):
        return None
    nt = head_dim // TILE
    cache_shape = tuple(key.shape)
    table_shape = tuple(page_table.shape)
    q_rows = (heads + TILE - 1) // TILE * TILE
    out_spec = output_memory_config.shard_spec

    def is_interleaved(t, dtype, layout):
        return (
            t.dtype == dtype
            and t.layout == layout
            and t.is_allocated()
            and t.device() == device
            and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        )

    tiled, sticks = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    bf16, i32 = ttnn.bfloat16, ttnn.int32
    if (
        not all(is_interleaved(t, bf16, tiled) for t in (qkv, cos, sin, key, value))
        or not all(is_interleaved(t, bf16, sticks) for t in (q_weight, k_weight))
        or not all(is_interleaved(t, i32, sticks) for t in (positions, page_table))
        or tuple(qkv.padded_shape) != (1, 1, TILE, width)
        or any(
            tuple(t.shape) != (1, 1, users, head_dim)
            or tuple(t.padded_shape) != (1, 1, TILE, head_dim)
            for t in (cos, sin)
        )
        or any(
            tuple(t.shape) != (1, 1, nt, TILE) or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            for t in (q_weight, k_weight)
        )
        or len(cache_shape) != 4
        or cache_shape[1:] != (kv_heads, TILE, head_dim)
        or cache_shape[0] < 1
        or any(
            tuple(t.shape) != cache_shape
            or tuple(t.padded_shape) != cache_shape
            or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            for t in (key, value)
        )
        or key.buffer_address() == value.buffer_address()
        or tuple(positions.shape) != (users,)
        or len(table_shape) != 2
        or table_shape[0] != users
        or not 1 <= table_shape[1] <= cache_shape[0]
        or output_memory_config.memory_layout != ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        or output_memory_config.buffer_type != ttnn.BufferType.L1
        or out_spec is None
        or tuple(out_spec.shape) != (q_rows, head_dim)
        or out_spec.num_cores() != users
        or out_spec.orientation != ttnn.ShardOrientation.ROW_MAJOR
    ):
        return None

    grid = cdev.worker_grid(device)
    jobs = heads + kv_heads
    pairs = min(jobs, grid.x * grid.y // 2)
    per_pair = (jobs + pairs - 1) // pairs
    # Indices match batch_prep_buffers.h. Leave room for a shard of the output Q on
    # workers that also allocate circular buffers.
    scratch_bytes = TB + 2 * 64 + users * 64
    norm_bf16 = [(0, nt), (1, nt), (5, 1), (6, 1), (11, nt)]
    rope_bf16 = [(i, nt) for i in (2, 3, 4, 12, 13, 16, 17)] + [(7, 1)]
    fp32_buffers = [(8, nt), (9, 1), (10, 1), (14, nt)]
    norm_bytes = sum(n for _, n in norm_bf16) * TB + sum(n for _, n in fp32_buffers) * FB
    rope_bytes = sum(n for _, n in rope_bf16) * TB + scratch_bytes
    need = max(norm_bytes, rope_bytes) + nt * per_pair * TB + q_rows * head_dim * 2
    free = cdev.l1_free(device)
    if free is None or need > free:
        return None

    q = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, users, heads, head_dim]), bf16, tiled, device, output_memory_config
    )
    cores = _cores(device, 2 * pairs, "batch_attention_prep")
    crs = _crs(cores)
    norm_cores, rope_cores = cores[::2], cores[1::2]
    norms, ropes = _crs(norm_cores), _crs(rope_cores)
    norm_rt, rotate_rt, bridge_rt = (ttnn.RuntimeArgs() for _ in range(3))
    for start, (norm_core, rope_core) in enumerate(zip(norm_cores, rope_cores, strict=True)):
        count = 1 + (jobs - 1 - start) // pairs
        norm_rt[norm_core.x][norm_core.y] = [start, count]
        rotate_rt[rope_core.x][rope_core.y] = [start, count]
        remote = device.worker_core_from_logical_core(rope_core)
        bridge_rt[norm_core.x][norm_core.y] = [count, remote.x, remote.y]

    def accessors(*tensors):
        return list(chain.from_iterable(_accessor(t) for t in tensors))

    norm_reader = _kernel(
        "batch_prep_reader.cpp",
        norms,
        [nt, heads, pairs] + accessors(qkv, q_weight),
        norm_rt,
        ttnn.ReaderConfigDescriptor(),
    )
    norm_reader.common_runtime_args = [
        qkv.buffer_address(),
        q_weight.buffer_address(),
        k_weight.buffer_address(),
        _bits(eps),
    ]
    norm_compute = _kernel(
        "batch_prep_compute.cpp",
        norms,
        [nt, _bits(1.0 / head_dim)],
        norm_rt,
        ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        ),
    )
    bridge = _kernel(
        "batch_prep_bridge.cpp",
        norms,
        [nt],
        bridge_rt,
        ttnn.WriterConfigDescriptor(),
    )
    rotate_reader = _kernel(
        "batch_prep_rotate_reader.cpp",
        ropes,
        [nt, heads, kv_heads, pairs] + accessors(qkv, cos, sin),
        rotate_rt,
        ttnn.ReaderConfigDescriptor(),
    )
    rotate_reader.common_runtime_args = [
        qkv.buffer_address(),
        cos.buffer_address(),
        sin.buffer_address(),
    ]
    rotate_compute = _kernel(
        "batch_prep_rotate_compute.cpp",
        ropes,
        [nt],
        rotate_rt,
        ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=True, fp32_dest_acc_en=False
        ),
    )
    writer = _kernel(
        "batch_prep_writer.cpp",
        ropes,
        [nt, users, heads, kv_heads, pairs, table_shape[1], cache_shape[0]]
        + accessors(q, key, value, positions, page_table),
        rotate_rt,
        ttnn.WriterConfigDescriptor(),
    )
    writer.common_runtime_args = [
        q.buffer_address(),
        key.buffer_address(),
        value.buffer_address(),
        positions.buffer_address(),
        page_table.buffer_address(),
    ]
    # The bridge has the same address on both worker sets so the normalizer's writer
    # can address its peer's buffer. Each head gets a distinct slot until dispatch ends.
    cbs = (
        [_cb(18, bf16, TB, nt * per_pair, crs)]
        + [_cb(i, bf16, TB, n, norms) for i, n in norm_bf16]
        + [_cb(i, bf16, TB, n, ropes) for i, n in rope_bf16]
        + [_cb(i, ttnn.float32, FB, n, norms) for i, n in fp32_buffers]
        + [_cb(15, bf16, scratch_bytes, 1, ropes)]
    )
    ready = ttnn.SemaphoreDescriptor(
        id=0, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0
    )
    program = ttnn.ProgramDescriptor(
        kernels=[norm_reader, norm_compute, bridge, rotate_reader, rotate_compute, writer],
        semaphores=[ready],
        cbs=cbs,
    )
    io = [qkv, cos, sin, q_weight, k_weight, key, value, positions, page_table, q]
    ttnn.generic_op(io, program)
    return q


def batch_join_fits(q):
    """Check the join's L1 footprint. Native SDPA also checks its own workspace."""
    _, users, heads, head_dim = q.shape
    device = q.device()
    free = cdev.l1_free(device)
    if free is None:
        return False
    try:
        l1 = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    except (AttributeError, RuntimeError):
        return False
    banks = l1.num_banks
    if banks < 1:
        return False
    sdpa_tiles = users * (-(-heads // TILE)) * (head_dim // TILE)
    joined_tiles = heads * (head_dim // TILE)
    sdpa_tiles_per_bank = -(-sdpa_tiles // banks)
    joined_tiles_per_bank = -(-joined_tiles // banks)
    tiles_per_bank = sdpa_tiles_per_bank + joined_tiles_per_bank + 1
    return tiles_per_bank * TB <= min(free, l1.largest_contiguous_bytes_free_per_bank)


def batch_attention_join(attention, *, heads):
    """Copy BF16 SDPA heads [1, B, H, D] in L1 into one projection tile row [1, 1, B, H*D]."""
    shape = tuple(attention.shape)
    error = "batch_attention_join requires interleaved BF16 decode attention in L1 with 32x32 tiles"
    if (
        len(shape) != 4
        or shape[0] != 1
        or not ttnn.is_tensor_storage_on_device(attention)
        or not attention.is_allocated()
    ):
        raise ValueError(error)
    _, users, logical_heads, head_dim = shape
    padded_heads = -(-heads // TILE) * TILE
    device = attention.device()
    tile = attention.tile
    if (
        device is None
        or device.get_num_devices() != 1
        or device.arch() != ttnn.Arch.BLACKHOLE
        or not 2 <= users <= TILE
        or not 1 <= heads <= 64
        or head_dim not in (64, 128, 192, 256)
        or logical_heads not in (heads, padded_heads)
        or tuple(attention.padded_shape) != (1, users, padded_heads, head_dim)
        or attention.dtype != ttnn.bfloat16
        or attention.layout != ttnn.TILE_LAYOUT
        or tile.tile_shape != [TILE, TILE]
        or tile.transpose_of_faces
        or tile.transpose_within_face
        or attention.memory_config() != ttnn.L1_MEMORY_CONFIG
    ):
        raise ValueError(error)

    ntiles = heads * (head_dim // TILE)
    grid = cdev.worker_grid(device)
    cores = _cores(device, min(ntiles, grid.x * grid.y), "batch_attention_join")
    crs = _crs(cores)
    result = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, users, heads * head_dim]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.L1_MEMORY_CONFIG,
    )
    args = ttnn.RuntimeArgs()
    for core, (first, end) in zip(cores, _split(ntiles, len(cores)), strict=True):
        args[core.x][core.y] = [first, end]
    kernel = _kernel(
        "batch_prep_join.cpp",
        crs,
        [users, head_dim // TILE, padded_heads // TILE] + _accessor(attention) + _accessor(result),
        args,
        ttnn.ReaderConfigDescriptor(),
    )
    kernel.common_runtime_args = [attention.buffer_address(), result.buffer_address()]
    ttnn.generic_op(
        [attention, result],
        ttnn.ProgramDescriptor(
            kernels=[kernel], semaphores=[], cbs=[_cb(0, ttnn.bfloat16, TB, 1, crs)]
        ),
    )
    return result
