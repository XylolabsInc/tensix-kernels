# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host launchers for FLUNG-8B semi-autoregressive denoising kernels via ttnn.generic_op.

Provides three device-grid-agnostic kernels:
- flung_kv_write: persistent KV tail writer copying active [B, H, sq, D] K/V tiles into rows
  [past_len : past_len + sq] of pre-allocated [B, H, sk, D] buffers without touching committed prefix rows.
- flung_swiglu_split: fused silu(gate) * up split over [B, C, sq, 2 * H] bfloat16 TILE inputs in FP32 dest.
- flung_mod_split6: direct ROW_MAJOR modulation LUT unpacker writing 6 pre-allocated [1, 1, 1, D] bfloat16 TILE
  modulation vectors in place for a device-resident uint32 step index.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev_util
from common import source as src
from common.device import TILE, cache_device_id

KERNELS = Path(__file__).resolve().parent / "kernels"
BF_TILE = 2048
L1_MARGIN = 32 * 1024
MOD_VECS = 6

_KV_PROGRAMS: dict = {}
_SWIGLU_PROGRAMS: dict = {}
_MOD_PROGRAMS: dict = {}


def _acc(*ts) -> list[int]:
    out: list[int] = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


def _ranges(cs) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])


def _split(total: int, parts: int) -> list[tuple[int, int]]:
    q, r = divmod(total, parts)
    out: list[tuple[int, int]] = []
    cur = 0
    for i in range(parts):
        cnt = q + (1 if i < r else 0)
        out.append((cur, cnt))
        cur += cnt
    return out


def _check_interleaved(op: str, name: str, t) -> None:
    if t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"{op}: {name} must be interleaved")


def _check_bf16_tile_4d(op: str, name: str, t) -> tuple[int, int, int, int]:
    if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{op}: {name} must be bfloat16 TILE, got {t.dtype} {t.layout}")
    _check_interleaved(op, name, t)
    s = tuple(int(v) for v in t.shape)
    if len(s) != 4:
        raise ValueError(f"{op}: {name} must be 4D, got {s}")
    return s


def flung_kv_write(kr, v, k_work, v_work, *, past_len: int) -> None:
    """Write active [B, H, sq, D] bfloat16 TILE (kr, v) into [past_len : past_len + sq] of (k_work, v_work)."""
    op = "flung_kv_write"
    b, heads, sq, hd = _check_bf16_tile_4d(op, "kr", kr)
    vs = _check_bf16_tile_4d(op, "v", v)
    b2, heads2, sk, hd2 = _check_bf16_tile_4d(op, "k_work", k_work)
    vws = _check_bf16_tile_4d(op, "v_work", v_work)

    if vs != (b, heads, sq, hd):
        raise ValueError(f"{op}: v shape {vs} != kr shape {(b, heads, sq, hd)}")
    if vws != (b2, heads2, sk, hd2):
        raise ValueError(f"{op}: v_work shape {vws} != k_work shape {(b2, heads2, sk, hd2)}")
    if b < 1 or heads < 1 or b != b2 or heads != heads2 or hd != hd2:
        raise ValueError(
            f"{op}: incompatible shapes kr={(b, heads, sq, hd)} and k_work={(b2, heads2, sk, hd2)}"
        )
    if sq <= 0 or sk <= 0 or hd <= 0 or sq % TILE or sk % TILE or hd % TILE:
        raise ValueError(f"{op}: sq={sq}, sk={sk}, head_dim={hd} must be positive multiples of {TILE}")
    if isinstance(past_len, bool) or not isinstance(past_len, int) or past_len < 0 or past_len % TILE:
        raise ValueError(f"{op}: past_len={past_len!r} must be a non-negative multiple of {TILE}")
    if past_len + sq > sk:
        raise ValueError(f"{op}: past_len ({past_len}) + sq ({sq}) exceeds sk ({sk})")

    dev = kr.device()
    qt = sq // TILE
    dt = hd // TILE
    kt = sk // TILE
    past_tiles = past_len // TILE
    total_tiles = b * heads * qt * dt

    grid = dev.compute_with_storage_grid_size()
    max_cores = int(grid.x) * int(grid.y)
    if max_cores < 1:
        raise ValueError(f"{op}: empty compute grid {grid}")
    ncores = min(max_cores, total_tiles)
    cores = [ttnn.CoreCoord(i % int(grid.x), i // int(grid.x)) for i in range(ncores)]
    splits = _split(total_tiles, ncores)

    key = (
        cache_device_id(dev),
        b,
        heads,
        qt,
        dt,
        kt,
        ncores,
        str(kr.memory_config()),
        str(v.memory_config()),
        str(k_work.memory_config()),
        str(v_work.memory_config()),
    )
    prog = _KV_PROGRAMS.get(key)
    kr_a = kr.buffer_address()
    v_a = v.buffer_address()
    kw_a = k_work.buffer_address()
    vw_a = v_work.buffer_address()

    if prog is None:
        rs = _ranges(cores)
        cbs = [
            ttnn.CBDescriptor(
                total_size=BF_TILE * 8,
                core_ranges=rs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=BF_TILE)
                ],
            )
        ]
        rd_args = ttnn.RuntimeArgs()
        wr_args = ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(cores, splits):
            rd_args[c.x][c.y] = [kr_a, v_a, t0, cnt]
            wr_args[c.x][c.y] = [kw_a, vw_a, t0, cnt, past_tiles]

        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=src.load(KERNELS, "flung_kv_write_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=rs,
                compile_time_args=_acc(kr, v),
                runtime_args=rd_args,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=src.load(KERNELS, "flung_kv_write_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=rs,
                compile_time_args=[qt, dt, kt] + _acc(k_work, v_work),
                runtime_args=wr_args,
                config=ttnn.WriterConfigDescriptor(),
            ),
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        _KV_PROGRAMS[key] = prog
    else:
        for c, (t0, cnt) in zip(cores, splits):
            ra = prog.kernels[0].runtime_args[c.x][c.y]
            ra[0], ra[1], ra[2], ra[3] = kr_a, v_a, t0, cnt
            wa = prog.kernels[1].runtime_args[c.x][c.y]
            wa[0], wa[1], wa[2], wa[3], wa[4] = kw_a, vw_a, t0, cnt, past_tiles

    ttnn.generic_op([kr, v, k_work, v_work], prog)


def flung_swiglu_split(m_gu, *, out=None):
    """Compute silu(m_gu[..., :H]) * m_gu[..., H:] in FP32 destination registers for [B, C, sq, 2 * H] bf16 TILE."""
    op = "flung_swiglu_split"
    b0, b1, sq, w2 = _check_bf16_tile_4d(op, "m_gu", m_gu)
    if b0 < 1 or b1 < 1 or sq <= 0 or sq % TILE or w2 <= 0 or w2 % (2 * TILE):
        raise ValueError(
            f"{op}: m_gu shape {(b0, b1, sq, w2)} must have sq % {TILE} == 0 and width % {2 * TILE} == 0"
        )
    half_w = w2 // 2
    nt = half_w // TILE
    qt = sq // TILE
    total_tiles = b0 * b1 * qt * nt

    dev = m_gu.device()
    if out is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([b0, b1, sq, half_w]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            dev,
            ttnn.DRAM_MEMORY_CONFIG,
        )
    else:
        os_ = _check_bf16_tile_4d(op, "out", out)
        if os_ != (b0, b1, sq, half_w):
            raise ValueError(f"{op}: out shape {os_} != expected {(b0, b1, sq, half_w)}")

    grid = dev.compute_with_storage_grid_size()
    max_cores = int(grid.x) * int(grid.y)
    if max_cores < 1:
        raise ValueError(f"{op}: empty compute grid {grid}")
    ncores = min(max_cores, total_tiles)
    cores = [ttnn.CoreCoord(i % int(grid.x), i // int(grid.x)) for i in range(ncores)]
    splits = _split(total_tiles, ncores)

    key = (
        cache_device_id(dev),
        b0,
        b1,
        qt,
        nt,
        ncores,
        str(m_gu.memory_config()),
        str(out.memory_config()),
    )
    prog = _SWIGLU_PROGRAMS.get(key)
    in_a = m_gu.buffer_address()
    out_a = out.buffer_address()

    if prog is None:
        rs = _ranges(cores)
        bf = ttnn.bfloat16
        cbs = [
            ttnn.CBDescriptor(
                total_size=BF_TILE * 4,
                core_ranges=rs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=bf, page_size=BF_TILE)],
            ),
            ttnn.CBDescriptor(
                total_size=BF_TILE * 4,
                core_ranges=rs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=1, data_format=bf, page_size=BF_TILE)],
            ),
            ttnn.CBDescriptor(
                total_size=BF_TILE * 4,
                core_ranges=rs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=16, data_format=bf, page_size=BF_TILE)],
            ),
        ]
        rd_args = ttnn.RuntimeArgs()
        wr_args = ttnn.RuntimeArgs()
        cp_args = ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(cores, splits):
            rd_args[c.x][c.y] = [in_a, t0, cnt]
            wr_args[c.x][c.y] = [out_a, t0, cnt]
            cp_args[c.x][c.y] = [cnt]

        ckc = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=src.load(KERNELS, "flung_swiglu_split_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=rs,
                compile_time_args=[nt] + _acc(m_gu),
                runtime_args=rd_args,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=src.load(KERNELS, "flung_swiglu_split_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=rs,
                compile_time_args=_acc(out),
                runtime_args=wr_args,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=src.load(KERNELS, "flung_swiglu_split_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=rs,
                compile_time_args=[],
                runtime_args=cp_args,
                config=ckc,
            ),
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        _SWIGLU_PROGRAMS[key] = prog
    else:
        for c, (t0, cnt) in zip(cores, splits):
            ra = prog.kernels[0].runtime_args[c.x][c.y]
            ra[0], ra[1], ra[2] = in_a, t0, cnt
            wa = prog.kernels[1].runtime_args[c.x][c.y]
            wa[0], wa[1], wa[2] = out_a, t0, cnt
            prog.kernels[2].runtime_args[c.x][c.y][0] = cnt

    ttnn.generic_op([m_gu, out], prog)
    return out


def flung_mod_split6(step_idx, mod_lut_rm, outs) -> None:
    """Unpack 6 modulation vectors [1, 1, 1, D] bf16 TILE in place from [S * 6, D] bf16 ROW_MAJOR LUT."""
    op = "flung_mod_split6"
    outs = tuple(outs)
    if len(outs) != MOD_VECS:
        raise ValueError(f"{op}: expected {MOD_VECS} output tensors, got {len(outs)}")
    if step_idx.dtype != ttnn.uint32 or step_idx.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"{op}: step_idx must be uint32 ROW_MAJOR, got {step_idx.dtype} {step_idx.layout}")
    _check_interleaved(op, "step_idx", step_idx)
    if math.prod(int(v) for v in step_idx.shape) < 1:
        raise ValueError(f"{op}: step_idx must be non-empty, got shape {tuple(int(v) for v in step_idx.shape)}")

    if mod_lut_rm.dtype != ttnn.bfloat16 or mod_lut_rm.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(
            f"{op}: mod_lut_rm must be bfloat16 ROW_MAJOR, got {mod_lut_rm.dtype} {mod_lut_rm.layout}"
        )
    _check_interleaved(op, "mod_lut_rm", mod_lut_rm)
    lut_shape = tuple(int(v) for v in mod_lut_rm.shape)
    if len(lut_shape) < 2:
        raise ValueError(f"{op}: mod_lut_rm must be at least 2D, got {lut_shape}")
    dim = lut_shape[-1]
    rows = math.prod(lut_shape[:-1])
    if dim <= 0 or dim % TILE or rows <= 0 or rows % MOD_VECS:
        raise ValueError(
            f"{op}: mod_lut_rm shape {lut_shape} must have width % {TILE} == 0 and rows % {MOD_VECS} == 0"
        )
    nt = dim // TILE

    for idx, o in enumerate(outs):
        os_ = _check_bf16_tile_4d(op, f"outs[{idx}]", o)
        if os_ != (1, 1, 1, dim):
            raise ValueError(f"{op}: outs[{idx}] shape {os_} != expected {(1, 1, 1, dim)}")

    dev = step_idx.device()
    grid = dev.compute_with_storage_grid_size()
    max_cores = int(grid.x) * int(grid.y)
    if max_cores < 1:
        raise ValueError(f"{op}: empty compute grid {grid}")

    work: list[tuple[int, int, int, int]] = []
    if max_cores >= MOD_VECS:
        cores_per_vec = min(max_cores // MOD_VECS, nt)
        per_vec_splits = _split(nt, cores_per_vec)
        for j in range(MOD_VECS):
            for t0, cnt in per_vec_splits:
                work.append((j, 1, t0, cnt))
    else:
        for v0, vcnt in _split(MOD_VECS, max_cores):
            work.append((v0, vcnt, 0, nt))

    ncores = len(work)
    cores = [ttnn.CoreCoord(i % int(grid.x), i // int(grid.x)) for i in range(ncores)]
    max_t_count = max(item[3] for item in work)
    row_buf_bytes = max_t_count * 64
    l1_need = 64 + row_buf_bytes + BF_TILE * 4
    free = dev_util.l1_free(dev)
    if free is not None and l1_need > free - L1_MARGIN:
        raise ValueError(f"{op}: circular buffers ({l1_need} B) exceed free L1 ({free} B)")

    out_accs = {tuple(_acc(o)) for o in outs}
    if len(out_accs) != 1:
        raise ValueError(f"{op}: all 6 outputs must share the same interleaved TensorAccessorArgs layout")

    step_a = step_idx.buffer_address()
    lut_a = mod_lut_rm.buffer_address()
    out_addrs = [o.buffer_address() for o in outs]

    key = (
        cache_device_id(dev),
        dim,
        ncores,
        max_t_count,
        str(step_idx.memory_config()),
        str(mod_lut_rm.memory_config()),
        tuple(str(o.memory_config()) for o in outs),
    )
    prog = _MOD_PROGRAMS.get(key)
    if prog is None:
        rs_all = _ranges(cores)
        cbs = [
            ttnn.CBDescriptor(
                total_size=64,
                core_ranges=rs_all,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
            ),
            ttnn.CBDescriptor(
                total_size=row_buf_bytes,
                core_ranges=rs_all,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=1, data_format=ttnn.bfloat16, page_size=row_buf_bytes)
                ],
            ),
            ttnn.CBDescriptor(
                total_size=BF_TILE * 4,
                core_ranges=rs_all,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=2, data_format=ttnn.bfloat16, page_size=BF_TILE)
                ],
            ),
        ]
        rt_args = ttnn.RuntimeArgs()
        for c, (v0, vcnt, t0, cnt) in zip(cores, work):
            rt_args[c.x][c.y] = [step_a, lut_a, *out_addrs, v0, vcnt, t0, cnt]
        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=src.load(KERNELS, "flung_mod_split6_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=rs_all,
                compile_time_args=[nt] + _acc(step_idx, mod_lut_rm, outs[0]),
                runtime_args=rt_args,
                config=ttnn.ReaderConfigDescriptor(),
            )
        ]
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        _MOD_PROGRAMS[key] = prog
    else:
        for c, (v0, vcnt, t0, cnt) in zip(cores, work):
            ra = prog.kernels[0].runtime_args[c.x][c.y]
            ra[0] = step_a
            ra[1] = lut_a
            for j in range(MOD_VECS):
                ra[2 + j] = out_addrs[j]
            ra[8], ra[9], ra[10], ra[11] = v0, vcnt, t0, cnt

    ttnn.generic_op([step_idx, mod_lut_rm, *outs], prog)
