# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device-side token-ring advance on CoreCoord(0, 0) for trace-safe decode loops."""

import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev
from common import source as src

KERNELS = Path(__file__).parent / "kernels"
HIST_COLS = 8
_PROGRAMS = {}


def _source(name):
    return src.load(KERNELS, name)


def _check_dram_rm(t, dtype, name):
    if t.dtype != dtype or t.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"{name} must be {dtype} ROW_MAJOR_LAYOUT, got ({t.dtype}, {t.layout})")
    mc = t.memory_config()
    if (
        mc.buffer_type != ttnn.BufferType.DRAM
        or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        raise ValueError(f"{name} must be interleaved DRAM, got {mc}")


def history(device, rows):
    """Allocate a zero-initialized ``[rows, 8]`` ``uint32`` ``ROW_MAJOR`` interleaved DRAM token history ring."""
    if not isinstance(rows, int) or rows < 1:
        raise ValueError(f"rows must be a positive integer, got {rows}")
    return ttnn.from_torch(
        torch.zeros((rows, HIST_COLS), dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def advance(pos, pos_u, tok, hist, limit, *, pick=None):
    """Advance device decode position and write the active token into the history ring on CoreCoord(0, 0).

    Reads ``p = pos[0]`` and ``t = (pick or tok)[0]``. When ``p < 0`` (``p & 0x80000000 != 0``) or ``p >= limit``,
    returns without modifying any tensor. Otherwise writes ``t`` to ``tok[0]`` (if ``pick`` is provided), writes ``t``
    to ``hist[(p + 1) % rows]``, and writes ``p + 1`` to both ``pos[0]`` and ``pos_u[0]``.
    """
    if not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative integer, got {limit}")

    _check_dram_rm(pos, ttnn.int32, "pos")
    _check_dram_rm(pos_u, ttnn.uint32, "pos_u")
    _check_dram_rm(tok, ttnn.uint32, "tok")
    _check_dram_rm(hist, ttnn.uint32, "hist")

    h_shape = tuple(hist.shape)
    if (
        len(h_shape) < 2
        or h_shape[-1] != HIST_COLS
        or h_shape[-2] < 1
        or any(d != 1 for d in h_shape[:-2])
    ):
        raise ValueError(f"hist must have shape [rows, {HIST_COLS}] (rows >= 1), got {h_shape}")
    rows = h_shape[-2]

    device = pos.device()
    for t, name in ((pos_u, "pos_u"), (tok, "tok"), (hist, "hist")):
        if t.device() is not device:
            raise ValueError(f"{name} is on a different device from pos")
    if pick is not None:
        _check_dram_rm(pick, ttnn.uint32, "pick")
        if pick.device() is not device:
            raise ValueError("pick is on a different device from pos")

    has_pick = pick is not None
    pick_t = pick if has_pick else tok
    key = (
        dev.cache_device_id(device),
        rows,
        has_pick,
        str(pos.memory_config()),
        str(pos_u.memory_config()),
        str(tok.memory_config()),
        str(hist.memory_config()),
        str(pick_t.memory_config()),
    )
    core = ttnn.CoreCoord(0, 0)
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(core, core)})

        def cb(idx, page_size, pages):
            return ttnn.CBDescriptor(
                total_size=page_size * pages,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=idx, data_format=ttnn.uint32, page_size=page_size
                    )
                ],
            )

        cbs = [cb(0, 64, 1), cb(1, 64, 1), cb(2, 64, 2)]
        ct = [rows, int(has_pick)]
        for t in (pos, pos_u, tok, hist, pick_t):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        rta = ttnn.RuntimeArgs()
        rta[core.x][core.y] = [
            pos.buffer_address(),
            pos_u.buffer_address(),
            tok.buffer_address(),
            hist.buffer_address(),
            pick_t.buffer_address(),
            int(limit),
        ]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("tok_advance_ring.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=rta,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        a = prog.kernels[0].runtime_args[core.x][core.y]
        a[0] = pos.buffer_address()
        a[1] = pos_u.buffer_address()
        a[2] = tok.buffer_address()
        a[3] = hist.buffer_address()
        a[4] = pick_t.buffer_address()
        a[5] = int(limit)

    io = [pos, pos_u, tok, hist] + ([pick] if has_pick else [])
    ttnn.generic_op(io, prog)


def merge_advance(pos, pos_u, tok, hist, limit, pick_all, shard_vocab, *, out=None, do_advance=True):
    """Merge multi-shard pick outputs on CoreCoord(0, 0) and optionally advance the token ring.

    ``pick_all`` is a ``[1, 1, 32, 32 * n_shards]`` ``uint32`` ``ROW_MAJOR`` interleaved DRAM tensor
    produced by ``ttnn.all_gather(local_pick, dim=3)``. Writes ``[win_tok, win_cand, total_cnt, win_key]``
    into ``out`` (``[1, 1, 32, 32]`` ``uint32`` ``ROW_MAJOR`` interleaved DRAM) matching
    ``head_pick.merge_shard_picks``. When ``do_advance`` is True and ``0 <= pos[0] < limit``, also updates
    ``tok[0]``, ``hist[(p + 1) % rows]``, ``pos[0]``, and ``pos_u[0]`` in place on every device.
    """
    if not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative integer, got {limit}")
    if not isinstance(shard_vocab, int) or shard_vocab < 1:
        raise ValueError(f"shard_vocab must be a positive integer, got {shard_vocab}")

    _check_dram_rm(pos, ttnn.int32, "pos")
    _check_dram_rm(pos_u, ttnn.uint32, "pos_u")
    _check_dram_rm(tok, ttnn.uint32, "tok")
    _check_dram_rm(hist, ttnn.uint32, "hist")
    _check_dram_rm(pick_all, ttnn.uint32, "pick_all")

    h_shape = tuple(hist.shape)
    if (
        len(h_shape) < 2
        or h_shape[-1] != HIST_COLS
        or h_shape[-2] < 1
        or any(d != 1 for d in h_shape[:-2])
    ):
        raise ValueError(f"hist must have shape [rows, {HIST_COLS}] (rows >= 1), got {h_shape}")
    rows = h_shape[-2]

    p_shape = tuple(pick_all.shape)
    if len(p_shape) < 2 or p_shape[-2] < 1 or p_shape[-1] % 32 != 0:
        raise ValueError(f"pick_all must have last dim divisible by 32, got {p_shape}")
    n_shards = p_shape[-1] // 32
    if not 1 <= n_shards <= 8:
        raise ValueError(f"pick_all shard count must be in 1..8, got {n_shards}")

    device = pos.device()
    for t, name in ((pos_u, "pos_u"), (tok, "tok"), (hist, "hist"), (pick_all, "pick_all")):
        if t.device() is not device:
            raise ValueError(f"{name} is on a different device from pos")

    if out is None:
        out = ttnn.from_torch(
            torch.zeros((1, 1, 32, 32), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    else:
        _check_dram_rm(out, ttnn.uint32, "out")
        if out.device() is not device:
            raise ValueError("out is on a different device from pos")
        o_shape = tuple(out.shape)
        if len(o_shape) < 2 or o_shape[-2] < 1 or o_shape[-1] != 32:
            raise ValueError(f"out must have last dim 32, got {o_shape}")

    adv_flag = bool(do_advance)
    key = (
        "merge_advance",
        dev.cache_device_id(device),
        rows,
        n_shards,
        shard_vocab,
        adv_flag,
        str(pos.memory_config()),
        str(pos_u.memory_config()),
        str(tok.memory_config()),
        str(hist.memory_config()),
        str(pick_all.memory_config()),
        str(out.memory_config()),
    )
    core = ttnn.CoreCoord(0, 0)
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(core, core)})

        def cb(idx, page_size, pages):
            return ttnn.CBDescriptor(
                total_size=page_size * pages,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(
                        buffer_index=idx, data_format=ttnn.uint32, page_size=page_size
                    )
                ],
            )

        cbs = [cb(0, 64, 1), cb(1, 128 * n_shards, 1), cb(2, 64, 3)]
        ct = [rows, n_shards, shard_vocab, int(adv_flag)]
        for t in (pos, pos_u, tok, hist, pick_all, out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        rta = ttnn.RuntimeArgs()
        rta[core.x][core.y] = [
            pos.buffer_address(),
            pos_u.buffer_address(),
            tok.buffer_address(),
            hist.buffer_address(),
            pick_all.buffer_address(),
            out.buffer_address(),
            int(limit),
        ]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("tok_merge_advance.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=rta,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        a = prog.kernels[0].runtime_args[core.x][core.y]
        a[0] = pos.buffer_address()
        a[1] = pos_u.buffer_address()
        a[2] = tok.buffer_address()
        a[3] = hist.buffer_address()
        a[4] = pick_all.buffer_address()
        a[5] = out.buffer_address()
        a[6] = int(limit)

    ttnn.generic_op([pos, pos_u, tok, hist, pick_all, out], prog)
    return out
