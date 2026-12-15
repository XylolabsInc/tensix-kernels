# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Fused Per-Layer Embedding (PLE) gate and dilated-conv ring decode kernels.

Both kernels pick a dynamic rectangular compute grid ``G <= min(H // 32, grid.x * grid.y, 32)`` dividing
``WT = H // 32`` (``KA = WT // G``) and share a cached 3-tile FP32 reduction constant tensor
(``ones``, ``1 / H``, ``1 / sqrt(H)``).
"""

import math
import struct
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev
from common import source as src

KERNELS = Path(__file__).resolve().parent / "kernels"
TILE = 32
BF16_TILE_BYTES = 2048
FP32_TILE_BYTES = 4096

_CONST_CACHE = {}
_PROGRAMS = {}


def _source(name):
    return src.load(KERNELS, name)


def _float_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _select_grid(device, wt):
    """Pick the largest rectangular grid (gx, gy) with G = gx * gy <= min(wt, grid.x*grid.y, 32) dividing wt."""
    g = device.compute_with_storage_grid_size()
    cap = min(wt, g.x * g.y, 32)
    for n in range(cap, 0, -1):
        if wt % n != 0:
            continue
        best = None
        for gy in range(1, min(g.y, n) + 1):
            if n % gy != 0:
                continue
            gx = n // gy
            if gx <= g.x:
                score = abs(gx - gy)
                if best is None or score < best[0]:
                    best = (score, gx, gy)
        if best is not None:
            return best[1], best[2]
    return 1, 1


def _mcast_rect_noc0(device, gx, gy):
    lo = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    hi = device.worker_core_from_logical_core(ttnn.CoreCoord(gx - 1, gy - 1))
    return lo.x, lo.y, hi.x, hi.y


def _const_tensor(device, h):
    """Cached 3-tile FP32 constant tensor: [0] ones, [1] 1 / H, [2] 1 / sqrt(H) (in col 0)."""
    key = (dev.cache_device_id(device), h)
    t = _CONST_CACHE.get(key)
    if t is None:
        c = torch.zeros((1, 1, TILE, 3 * TILE), dtype=torch.float32)
        c[:, :, :, 0:TILE] = 1.0
        c[:, :, :, TILE : 2 * TILE] = 1.0 / float(h)
        c[:, :, :, 2 * TILE] = 1.0 / math.sqrt(float(h))
        t = ttnn.from_torch(
            c,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _CONST_CACHE[key] = t
    return t


def _check_bf16_tile(t, name):
    if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{name} must be bfloat16 TILE_LAYOUT, got ({t.dtype}, {t.layout})")
    mc = t.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"{name} must be interleaved, got {mc.memory_layout}")


def _check_eps(eps):
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError(f"eps must be a positive finite float, got {eps}")


def ple_gate_fused(key_flat, hyper, gamma_key, gamma_query, *, eps=1e-6, out_mem=None):
    """Fused dual-RMSNorm + scaled dot + signed-sqrt sigmoid PLE gate: ``[1, 1, 4, 1]`` BF16 TILE (default L1)."""
    _check_eps(eps)
    for t, name in (
        (key_flat, "key_flat"),
        (hyper, "hyper"),
        (gamma_key, "gamma_key"),
        (gamma_query, "gamma_query"),
    ):
        _check_bf16_tile(t, name)

    device = hyper.device()
    for t, name in ((key_flat, "key_flat"), (gamma_key, "gamma_key"), (gamma_query, "gamma_query")):
        if t.device() is not device:
            raise ValueError(f"{name} is on a different device from hyper")

    h_shape = tuple(hyper.shape)
    if len(h_shape) != 4 or h_shape[:3] != (1, 1, 4) or h_shape[3] < TILE or h_shape[3] % TILE != 0:
        raise ValueError(
            f"hyper must have shape [1, 1, 4, H] (H >= 32, H % 32 == 0), got {h_shape}"
        )
    h = h_shape[3]
    wt = h // TILE

    if tuple(key_flat.shape) != (1, 1, 1, 4 * h):
        raise ValueError(
            f"key_flat must have shape {(1, 1, 1, 4 * h)}, got {tuple(key_flat.shape)}"
        )
    gk_shape = tuple(gamma_key.shape)
    if gk_shape not in ((1, 1, 4, h), (1, 1, 1, h)):
        raise ValueError(
            f"gamma_key must have shape [1, 1, 4, {h}] or [1, 1, 1, {h}], got {gk_shape}"
        )
    gq_shape = tuple(gamma_query.shape)
    if gq_shape not in ((1, 1, 4, h), (1, 1, 1, h)):
        raise ValueError(
            f"gamma_query must have shape [1, 1, 4, {h}] or [1, 1, 1, {h}], got {gq_shape}"
        )

    gk_bcast = int(gk_shape[2] == 1)
    gq_bcast = int(gq_shape[2] == 1)

    gx, gy = _select_grid(device, wt)
    ncores = gx * gy
    ka = wt // ncores
    nsq = (ka + 3) // 4

    out_mc = ttnn.L1_MEMORY_CONFIG if out_mem is None else out_mem
    sig_g = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 4, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, out_mc
    )
    const_t = _const_tensor(device, h)
    eps_bits = _float_bits(eps)

    key = (
        "ple_gate",
        dev.cache_device_id(device),
        h,
        gx,
        gy,
        gk_bcast,
        gq_bcast,
        eps_bits,
        str(key_flat.memory_config()),
        str(hyper.memory_config()),
        str(gamma_key.memory_config()),
        str(gamma_query.memory_config()),
        str(sig_g.memory_config()),
    )
    cores = [ttnn.CoreCoord(x, y) for y in range(gy) for x in range(gx)]
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))}
        )
        root_phys = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        mx0, my0, mx1, my1 = _mcast_rect_noc0(device, gx, gy)

        def cb(idx, fmt, page_size, pages):
            return ttnn.CBDescriptor(
                total_size=page_size * pages,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_size)
                ],
            )

        raw_bytes = max(ncores * 32, 64)
        dot_raw_bytes = max(ncores * 16, 64)
        cbs = [
            cb(0, ttnn.float32, FP32_TILE_BYTES, 3),
            cb(1, ttnn.bfloat16, BF16_TILE_BYTES, ka),
            cb(2, ttnn.bfloat16, BF16_TILE_BYTES, ka),
            cb(3, ttnn.bfloat16, BF16_TILE_BYTES, ka),
            cb(4, ttnn.bfloat16, BF16_TILE_BYTES, ka),
            cb(5, ttnn.uint32, 64, 8),
            cb(6, ttnn.float32, FP32_TILE_BYTES, nsq),
            cb(7, ttnn.float32, FP32_TILE_BYTES, 2),
            cb(8, ttnn.float32, FP32_TILE_BYTES, 2),
            cb(9, ttnn.float32, FP32_TILE_BYTES, ka),
            cb(10, ttnn.float32, FP32_TILE_BYTES, ka),
            cb(11, ttnn.float32, FP32_TILE_BYTES, 2),
            cb(12, ttnn.float32, FP32_TILE_BYTES, 4),
            cb(13, ttnn.float32, FP32_TILE_BYTES, 4),
            cb(14, ttnn.float32, FP32_TILE_BYTES, 1),
            cb(15, ttnn.float32, FP32_TILE_BYTES, 1),
            cb(16, ttnn.bfloat16, BF16_TILE_BYTES, 1),
            cb(17, ttnn.uint32, 64, 1),
            cb(18, ttnn.uint32, raw_bytes, 1),
            cb(19, ttnn.uint32, dot_raw_bytes, 1),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_ranges=crs, initial_value=0),
        ]

        r_ct = [wt, ka, gk_bcast, gq_bcast]
        for t in (key_flat, hyper, gamma_key, gamma_query, const_t):
            r_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        w_ct = [ncores, 0, 1, 2]
        w_ct.extend(ttnn.TensorAccessorArgs(sig_g).get_compile_time_args())
        c_ct = [ka, eps_bits]

        r_rta, w_rta, c_rta = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ka_addr, qa_addr = key_flat.buffer_address(), hyper.buffer_address()
        gka, gqa, ca = (
            gamma_key.buffer_address(),
            gamma_query.buffer_address(),
            const_t.buffer_address(),
        )
        oa = sig_g.buffer_address()
        for cid, c in enumerate(cores):
            r_rta[c.x][c.y] = [ka_addr, qa_addr, gka, gqa, ca, cid * ka]
            w_rta[c.x][c.y] = [oa, cid, root_phys.x, root_phys.y, mx0, my0, mx1, my1]
            c_rta[c.x][c.y] = [cid]

        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("ple_gate_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=r_ct,
                    runtime_args=r_rta,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("ple_gate_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=w_ct,
                    runtime_args=w_rta,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("ple_gate_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=c_ct,
                    runtime_args=c_rta,
                    config=comp_cfg,
                ),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        r_rta = prog.kernels[0].runtime_args
        w_rta = prog.kernels[1].runtime_args
        ka_addr, qa_addr = key_flat.buffer_address(), hyper.buffer_address()
        gka, gqa, ca = (
            gamma_key.buffer_address(),
            gamma_query.buffer_address(),
            const_t.buffer_address(),
        )
        oa = sig_g.buffer_address()
        for c in cores:
            ra = r_rta[c.x][c.y]
            ra[0], ra[1], ra[2], ra[3], ra[4] = ka_addr, qa_addr, gka, gqa, ca
            w_rta[c.x][c.y][0] = oa

    ttnn.generic_op([key_flat, hyper, gamma_key, gamma_query, const_t, sig_g], prog)
    return sig_g


def ple_conv_ring_add_fused(
    hyper, val_row, sig_g, gamma_conv, conv_taps, conv_ring, *, eps=1e-6, out_mem=None
):
    """Fused PLE gated RMSNorm + 4-tap dilated conv + SiLU residual add + race-free in-place 9-slot ring shift."""
    _check_eps(eps)
    for t, name in (
        (hyper, "hyper"),
        (val_row, "val_row"),
        (sig_g, "sig_g"),
        (gamma_conv, "gamma_conv"),
    ):
        _check_bf16_tile(t, name)

    device = hyper.device()
    h_shape = tuple(hyper.shape)
    if len(h_shape) != 4 or h_shape[:3] != (1, 1, 4) or h_shape[3] < TILE or h_shape[3] % TILE != 0:
        raise ValueError(
            f"hyper must have shape [1, 1, 4, H] (H >= 32, H % 32 == 0), got {h_shape}"
        )
    h = h_shape[3]
    wt = h // TILE

    if tuple(val_row.shape) != (1, 1, 1, h):
        raise ValueError(f"val_row must have shape {(1, 1, 1, h)}, got {tuple(val_row.shape)}")
    if tuple(sig_g.shape) != (1, 1, 4, 1):
        raise ValueError(f"sig_g must have shape (1, 1, 4, 1), got {tuple(sig_g.shape)}")
    gc_shape = tuple(gamma_conv.shape)
    if gc_shape not in ((1, 1, 4, h), (1, 1, 1, h)):
        raise ValueError(
            f"gamma_conv must have shape [1, 1, 4, {h}] or [1, 1, 1, {h}], got {gc_shape}"
        )
    gconv_bcast = int(gc_shape[2] == 1)

    if len(conv_taps) != 4:
        raise ValueError(f"conv_taps must contain 4 tensors, got {len(conv_taps)}")
    if len(conv_ring) != 9:
        raise ValueError(f"conv_ring must contain 9 tensors, got {len(conv_ring)}")

    for i, t in enumerate(conv_taps):
        _check_bf16_tile(t, f"conv_taps[{i}]")
        if tuple(t.shape) != (1, 1, 4, h):
            raise ValueError(f"conv_taps[{i}] must have shape {(1, 1, 4, h)}, got {tuple(t.shape)}")
        if t.device() is not device:
            raise ValueError(f"conv_taps[{i}] is on a different device from hyper")

    ring_addrs = []
    ring_mc = None
    for i, r in enumerate(conv_ring):
        _check_bf16_tile(r, f"conv_ring[{i}]")
        if r.memory_config().buffer_type != ttnn.BufferType.DRAM:
            raise ValueError(f"conv_ring[{i}] must be in DRAM")
        if tuple(r.shape) != (1, 1, 4, h):
            raise ValueError(f"conv_ring[{i}] must have shape {(1, 1, 4, h)}, got {tuple(r.shape)}")
        if r.device() is not device:
            raise ValueError(f"conv_ring[{i}] is on a different device from hyper")
        if ring_mc is None:
            ring_mc = str(r.memory_config())
        elif str(r.memory_config()) != ring_mc:
            raise ValueError(f"conv_ring[{i}] has a different memory_config from conv_ring[0]")
        ring_addrs.append(r.buffer_address())
    if len(set(ring_addrs)) != 9:
        raise ValueError("conv_ring buffers must have 9 distinct buffer addresses")

    for t, name in ((val_row, "val_row"), (sig_g, "sig_g"), (gamma_conv, "gamma_conv")):
        if t.device() is not device:
            raise ValueError(f"{name} is on a different device from hyper")

    gx, gy = _select_grid(device, wt)
    ncores = gx * gy
    ka = wt // ncores
    nsq = (ka + 3) // 4

    out_mc = ttnn.L1_MEMORY_CONFIG if out_mem is None else out_mem
    hyper_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 4, h]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, out_mc
    )
    const_t = _const_tensor(device, h)
    eps_bits = _float_bits(eps)

    key = (
        "ple_conv_ring",
        dev.cache_device_id(device),
        h,
        gx,
        gy,
        gconv_bcast,
        eps_bits,
        str(hyper.memory_config()),
        str(val_row.memory_config()),
        str(sig_g.memory_config()),
        str(gamma_conv.memory_config()),
        tuple(str(t.memory_config()) for t in conv_taps),
        ring_mc,
        str(hyper_out.memory_config()),
    )
    cores = [ttnn.CoreCoord(x, y) for y in range(gy) for x in range(gx)]
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))}
        )
        root_phys = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        mx0, my0, mx1, my1 = _mcast_rect_noc0(device, gx, gy)

        def cb(idx, fmt, page_size, pages):
            return ttnn.CBDescriptor(
                total_size=page_size * pages,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_size)
                ],
            )

        raw_bytes = max(ncores * 16, 64)
        cbs = [
            cb(0, ttnn.float32, FP32_TILE_BYTES, 3),
            cb(1, ttnn.bfloat16, BF16_TILE_BYTES, 1),
            cb(2, ttnn.bfloat16, BF16_TILE_BYTES, ka),
            cb(3, ttnn.bfloat16, BF16_TILE_BYTES, ka),
            cb(4, ttnn.bfloat16, BF16_TILE_BYTES, ka),
            cb(5, ttnn.bfloat16, BF16_TILE_BYTES, 8),
            cb(6, ttnn.float32, FP32_TILE_BYTES, ka),
            cb(7, ttnn.float32, FP32_TILE_BYTES, nsq),
            cb(8, ttnn.float32, FP32_TILE_BYTES, 1),
            cb(9, ttnn.float32, FP32_TILE_BYTES, 1),
            cb(10, ttnn.float32, FP32_TILE_BYTES, ka),
            cb(11, ttnn.float32, FP32_TILE_BYTES, 1),
            cb(12, ttnn.float32, FP32_TILE_BYTES, 1),
            cb(13, ttnn.bfloat16, BF16_TILE_BYTES, 6),
            cb(14, ttnn.bfloat16, BF16_TILE_BYTES, 2),
            cb(16, ttnn.bfloat16, BF16_TILE_BYTES, 2),
            cb(17, ttnn.uint32, 64, 1),
            cb(18, ttnn.uint32, raw_bytes, 1),
            cb(19, ttnn.bfloat16, BF16_TILE_BYTES, 2),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
        ]

        r_ct = [ka, gconv_bcast]
        for t in (hyper, val_row, sig_g, gamma_conv, *conv_taps, const_t):
            r_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        w_ct = [ncores, ka, 0, 1]
        for t in (hyper_out, conv_ring[0]):
            w_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        c_ct = [ka, eps_bits]

        r_rta, w_rta, c_rta = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ha, va, sa, ga = (
            hyper.buffer_address(),
            val_row.buffer_address(),
            sig_g.buffer_address(),
            gamma_conv.buffer_address(),
        )
        tap_addrs = [t.buffer_address() for t in conv_taps]
        ca, oa = const_t.buffer_address(), hyper_out.buffer_address()
        for cid, c in enumerate(cores):
            r_rta[c.x][c.y] = [ha, va, sa, ga, *tap_addrs, ca, cid * ka]
            w_rta[c.x][c.y] = [
                oa,
                *ring_addrs,
                cid * ka,
                cid,
                root_phys.x,
                root_phys.y,
                mx0,
                my0,
                mx1,
                my1,
            ]
            c_rta[c.x][c.y] = []

        fp32_copy_cbs = {6, 12}
        unpack_modes = [
            ttnn.UnpackToDestMode.UnpackToDestFp32
            if idx in fp32_copy_cbs
            else ttnn.UnpackToDestMode.Default
            for idx in range(64)
        ]
        comp_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        comp_cfg.unpack_to_dest_mode = unpack_modes
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("ple_conv_ring_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=r_ct,
                    runtime_args=r_rta,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("ple_conv_ring_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=w_ct,
                    runtime_args=w_rta,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("ple_conv_ring_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=c_ct,
                    runtime_args=c_rta,
                    config=comp_cfg,
                ),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        r_rta = prog.kernels[0].runtime_args
        w_rta = prog.kernels[1].runtime_args
        ha, va, sa, ga = (
            hyper.buffer_address(),
            val_row.buffer_address(),
            sig_g.buffer_address(),
            gamma_conv.buffer_address(),
        )
        tap_addrs = [t.buffer_address() for t in conv_taps]
        ca, oa = const_t.buffer_address(), hyper_out.buffer_address()
        for c in cores:
            ra = r_rta[c.x][c.y]
            ra[0], ra[1], ra[2], ra[3] = ha, va, sa, ga
            ra[4], ra[5], ra[6], ra[7], ra[8] = (
                tap_addrs[0],
                tap_addrs[1],
                tap_addrs[2],
                tap_addrs[3],
                ca,
            )
            wa = w_rta[c.x][c.y]
            wa[0] = oa
            for i in range(9):
                wa[1 + i] = ring_addrs[i]

    ttnn.generic_op(
        [hyper, val_row, sig_g, gamma_conv, *conv_taps, *conv_ring, const_t, hyper_out], prog
    )
    return hyper_out
