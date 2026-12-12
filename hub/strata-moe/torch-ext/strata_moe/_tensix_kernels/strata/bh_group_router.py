#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Python wrapper for ultra-fast Blackhole BRISC Group-Limited Top-K Router (1-row decode & multicore batched prefill)."""

from __future__ import annotations

from pathlib import Path
import struct
import ttnn

KERNELS = Path(__file__).resolve().parent / "kernels"
_KERNEL_SRC = (KERNELS / "bh_group_router.cpp").read_text()
_PROGRAMS: dict = {}


def sigmoid_group_router_fused(
    scores_f32_tile,
    choice_f32_tile,
    *,
    E: int,
    top_k: int = 8,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 2.5,
):
    """Fused 1-core BRISC group-limited top-k router -> (ids_u16 [1,1,1,32] L1 RM, w_bf16 [1,1,1,32] L1 RM)."""
    return sigmoid_group_router_batched(
        scores_f32_tile,
        choice_f32_tile,
        T=1,
        E=E,
        top_k=top_k,
        n_group=n_group,
        topk_group=topk_group,
        routed_scaling_factor=routed_scaling_factor,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )


def sigmoid_group_router_batched(
    scores_f32_tile,
    choice_f32_tile,
    *,
    T: int,
    E: int,
    top_k: int = 8,
    n_group: int = 1,
    topk_group: int = 1,
    routed_scaling_factor: float = 2.5,
    memory_config=None,
):
    """Multicore BRISC group-limited top-k router for T rows -> (ids_u16 [1,1,T,32] RM, w_bf16 [1,1,T,32] RM)."""
    assert E <= 512 and E % 32 == 0 and top_k <= 32 and T >= 1
    dev = scores_f32_tile.device()
    mc = memory_config or (ttnn.L1_MEMORY_CONFIG if T == 1 else ttnn.DRAM_MEMORY_CONFIG)
    out_ids = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, 32]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    out_w = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, T, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    ncores = min(T, min(64, g.x * g.y))
    all_cores = [ttnn.CoreCoord(x, y) for y in range(g.y) for x in range(g.x)][:ncores]
    q, rem = divmod(T, ncores)
    spans = []
    r0 = 0
    for i, c in enumerate(all_cores):
        rc = q + (1 if i < rem else 0)
        spans.append((c, r0, rc))
        r0 += rc

    scale_bits = struct.unpack("<I", struct.pack("<f", float(routed_scaling_factor)))[0]
    key = (
        "bh_group_router_v3",
        id(dev),
        int(T),
        int(E),
        int(top_k),
        int(n_group),
        int(topk_group),
        scale_bits,
        str(scores_f32_tile.memory_config()),
        str(choice_f32_tile.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    s_addr = scores_f32_tile.buffer_address()
    c_addr = choice_f32_tile.buffer_address()
    i_addr = out_ids.buffer_address()
    w_addr = out_w.buffer_address()
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in all_cores])
        cbs = [
            ttnn.CBDescriptor(
                total_size=2 * 4096,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.float32, page_size=4096)
                ],
            )
        ]
        ct = [int(E), int(top_k), int(n_group), int(topk_group), scale_bits]
        for t in (scores_f32_tile, choice_f32_tile, out_ids, out_w):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for c, rs, rc in spans:
            ra[c.x][c.y] = [s_addr, c_addr, i_addr, w_addr, rs, rc]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_KERNEL_SRC,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct,
                    runtime_args=ra,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        ra = prog.kernels[0].runtime_args
        for c, rs, rc in spans:
            ra[c.x][c.y] = [s_addr, c_addr, i_addr, w_addr, rs, rc]

    ttnn.generic_op([scores_f32_tile, choice_f32_tile, out_ids, out_w], prog)
    return out_ids, out_w
