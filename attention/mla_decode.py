# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Decode MLA for a single sequence with identity-mapped, one-tile BF16 pages."""

from pathlib import Path

import ttnn

from common import device as dev
from common.source import load

TILE = 32
BYTES = 2048
KERNELS = Path(__file__).parent / "kernels"
_PROGRAMS = {}


def _range(coords):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])


def _cb(cores, index, pages):
    return ttnn.CBDescriptor(
        total_size=BYTES * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=index, data_format=ttnn.bfloat16, page_size=BYTES
            )
        ],
    )


def _accessors(*ts):
    return [arg for t in ts for arg in ttnn.TensorAccessorArgs(t).get_compile_time_args()]


def _kernel(cores, name, ct, rt, config):
    return ttnn.KernelDescriptor(
        kernel_source=load(KERNELS, name),
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=ct,
        runtime_args=rt,
        config=config,
    )


def _run(x, w, y, heads, subblock, cache_args, rotary_col=0):
    device = x.device()
    query = bool(cache_args)
    base = (x, w, y, *cache_args)
    # Cos and sin are shared by the head and cache kernels.
    if query:
        cos, sin, kv, latent, cache, pos = cache_args
    else:
        cos = sin = x
    src = [t.buffer_address() for t in (x, w, cos, sin)]
    dst = y.buffer_address()
    if query:
        cache_src = [t.buffer_address() for t in (kv, cos, sin)]
        cache_dst = [t.buffer_address() for t in (latent, cache, pos)]
    kt, nt = w.shape[-2] // TILE, w.shape[-1] // TILE
    strips = nt // subblock
    grid = dev.worker_grid(device)
    count = heads * strips + int(query)
    if nt % subblock or count > grid.x * grid.y:
        raise ValueError(f"MLA decode requires {count} workers for {heads} heads")
    if query and kt * TILE + 2 * TILE != x.shape[-1] // heads:
        raise ValueError("MLA query and weight widths disagree")
    key = (
        dev.cache_device_id(device), heads, kt, nt, subblock, query, rotary_col,
        tuple(str(t.memory_config()) for t in base),
        tuple(tuple(t.padded_shape) for t in base),
    )
    record = _PROGRAMS.get(key)
    if record is None:
        coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(count)]
        work = coords[:heads * strips]
        cr = _range(work)
        r, m, o = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(work):
            h, s = divmod(i, strips)
            r[c.x][c.y] = [*src, h, s]
            m[c.x][c.y] = [s]
            o[c.x][c.y] = [dst, h, s]
        math_config = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
        )
        geom = [kt, nt, subblock, int(query)]
        kernels = [
            _kernel(cr, "mla_decode_reader.cpp", geom + _accessors(x, w, cos, sin), r,
                    ttnn.ReaderConfigDescriptor()),
            _kernel(cr, "mla_decode_compute.cpp", geom, m, math_config),
            _kernel(cr, "mla_decode_writer.cpp", geom + [heads] + _accessors(y), o,
                    ttnn.WriterConfigDescriptor()),
        ]
        buffers = [_cb(cr, i, n) for i, n in ((0, kt), (1, kt * subblock), (16, subblock))]
        if query:
            buffers += [_cb(cr, i, 2) for i in (2, 3, 4, 5, 17)]
            c = coords[-1]
            kc = _range([c])
            kr, kw = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            kr[c.x][c.y] = cache_src
            kw[c.x][c.y] = cache_dst
            kernels += [
                _kernel(kc, "mla_cache_reader.cpp", [rotary_col // TILE] + _accessors(kv, cos, sin), kr,
                        ttnn.ReaderConfigDescriptor()),
                _kernel(kc, "mla_cache_compute.cpp", [], ttnn.RuntimeArgs(), math_config),
                _kernel(kc, "mla_cache_writer.cpp",
                        [nt, cache.shape[0]] + _accessors(latent, cache, pos), kw,
                        ttnn.WriterConfigDescriptor()),
            ]
            buffers += [_cb(kc, i, 2) for i in (2, 3, 4, 5, 17)]
            buffers += [_cb(kc, 6, nt), _cb(kc, 7, 1)]
        program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=buffers)
        _PROGRAMS[key] = program, coords
    else:
        program, coords = record
        r, o = program.kernels[0].runtime_args, program.kernels[2].runtime_args
        for c in coords[:heads * strips]:
            for i, value in enumerate(src):
                r[c.x][c.y][i] = value
            o[c.x][c.y][0] = dst
        if query:
            c = coords[-1]
            kr, kw = program.kernels[3].runtime_args, program.kernels[5].runtime_args
            for i, value in enumerate(cache_src):
                kr[c.x][c.y][i] = value
            for i, value in enumerate(cache_dst):
                kw[c.x][c.y][i] = value
    if query:
        ttnn.generic_op([x, w, cos, sin, kv, latent, pos, cache, y], program)
    else:
        ttnn.generic_op([x, w, y], program)
    return y


def prepare(q, w, cos, sin, kv, latent, cache, pos, *, heads, rotary_col):
    """Absorb W_UK, rotate Q and the raw key at rotary_col, and write the latent page."""
    if rotary_col % TILE or not 0 <= rotary_col <= kv.shape[-1] - 2 * TILE:
        raise ValueError("MLA rotary key must start at a tile boundary in the projection")
    dim = w.shape[-1] + 2 * TILE
    q_abs = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, heads, dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
        q.device(), ttnn.DRAM_MEMORY_CONFIG,
    )
    return _run(q, w, q_abs, heads, 4, (cos, sin, kv, latent, cache, pos), rotary_col)


def expand_value(a, w, *, heads):
    """Apply head-local W_UV and write row zero in output projection channel order."""
    # Moving an odd head's 32-byte face row to row zero requires an L1 source.
    if a.memory_config() != ttnn.L1_MEMORY_CONFIG:
        raise ValueError("MLA value expansion requires interleaved L1 input")
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, heads * w.shape[-1]]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
        a.device(), ttnn.L1_MEMORY_CONFIG,
    )
    return _run(a, w, y, heads, 2, ())
