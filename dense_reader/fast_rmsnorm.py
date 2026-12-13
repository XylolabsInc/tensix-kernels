# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""fast_rmsnorm.py: single-dispatch multi-core decode RMSNorm for [1, 1, 1, K] BF16 TILE tensors.

Multi-core single-row decode RMSNorm without inter-core synchronization: each core packs row 0 of
all KT tiles (64 B/tile) into NP = ceil(KT / 32) dense 32x32 tiles, reduces sum(x^2) in FP32 with
two HiFi4 matmuls, computes rsqrt(mean(x^2) + eps) in FP32 SFPU, and scales its assigned output
tiles by inv_rms (* gamma).
"""

import math
import struct
import sys
from pathlib import Path

import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev_mod  # noqa: E402
from common import source as src_mod  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"
TILE = dev_mod.TILE
BF_TILE = 2048
FP32_TILE = 4096

_PROGRAMS = {}


def _source(name):
    return src_mod.load(KERNELS, name)


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _cb(cores, index, dtype, page_size, pages):
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def rms_norm(x, weight, eps, *, memory_config=None, out=None, cores=None, residual=None, scalar=1.0, out_dtype=None, split_read=True, one_read=None):
    """Single-row decode RMSNorm on [..., 1, K] BF16 TILE interleaved x, optional [1, 1, KT, 32]
    BF16 ROW_MAJOR weight sticks (ops.norm_weight format). Returns BF16 TILE tensor in memory_config."""
    device = x.device()
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"fast_rmsnorm: x must be bfloat16 TILE, got {x.dtype} {x.layout}")
    if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("fast_rmsnorm: x must be INTERLEAVED")
    shape = list(x.shape)
    k_dim = int(shape[-1])
    rows = math.prod(shape[:-1])
    if rows != 1 or k_dim <= 0 or k_dim % TILE:
        raise ValueError(f"fast_rmsnorm: requires 1 logical row and K % 32 == 0, got {shape}")

    kt = k_dim // TILE
    use_split = bool(split_read and kt >= 2)
    kt0 = (kt // 2) if use_split else kt
    kt1 = kt - kt0
    np0 = math.ceil(kt0 / TILE)
    np1 = math.ceil(kt1 / TILE) if kt1 > 0 else 0
    np_tot = np0 + np1
    x_dram = x.memory_config().buffer_type == ttnn.BufferType.DRAM
    use_one_read = (k_dim <= 3072) if one_read is None else bool(one_read)
    has_w = weight is not None
    if has_w:
        if weight.dtype != ttnn.bfloat16 or weight.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError(f"fast_rmsnorm: weight must be bfloat16 ROW_MAJOR, got {weight.dtype} {weight.layout}")
        if tuple(weight.shape) != (1, 1, kt, TILE):
            raise ValueError(f"fast_rmsnorm: weight shape {tuple(weight.shape)} != (1, 1, {kt}, {TILE})")

    has_res = residual is not None
    res_fp32 = False
    if has_res:
        if residual.layout != ttnn.TILE_LAYOUT or residual.dtype not in (ttnn.bfloat16, ttnn.float32):
            raise ValueError(f"fast_rmsnorm: residual must be bf16/fp32 TILE, got {residual.dtype} {residual.layout}")
        if residual.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError("fast_rmsnorm: residual must be INTERLEAVED")
        if list(residual.shape) != shape:
            raise ValueError(f"fast_rmsnorm: residual shape {list(residual.shape)} != {shape}")
        res_fp32 = residual.dtype == ttnn.float32

    scalar_f = float(scalar)
    has_scalar = scalar_f != 1.0
    if out_dtype is None:
        out_dtype = residual.dtype if has_res else ttnn.bfloat16
    if out_dtype not in (ttnn.bfloat16, ttnn.float32):
        raise ValueError(f"fast_rmsnorm: out_dtype must be bf16 or fp32, got {out_dtype}")
    out_fp32 = out_dtype == ttnn.float32
    out_tb = FP32_TILE if out_fp32 else BF_TILE

    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    y = out
    if y is None:
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), out_dtype, ttnn.TILE_LAYOUT, device, mc
        )

    g = device.compute_with_storage_grid_size()
    use_cores = (8 if k_dim <= 3072 else 16) if cores is None else int(cores)
    nc = max(1, min(use_cores, kt, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    base, rem = divmod(kt, nc)
    max_own = base + (1 if rem else 0)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / k_dim)
    scalar_b = _bits(scalar_f)
    x_addr = x.buffer_address()
    w_addr = weight.buffer_address() if has_w else 0
    res_addr = residual.buffer_address() if has_res else 0
    y_addr = y.buffer_address()
    w_t = weight if has_w else x
    res_t = residual if has_res else x

    key = (
        dev_mod.cache_device_id(device),
        kt,
        kt0,
        kt1,
        int(x_dram),
        int(use_one_read),
        int(has_w),
        int(has_res),
        int(res_fp32),
        int(has_scalar),
        int(out_fp32),
        nc,
        str(x.memory_config()),
        str(w_t.memory_config()) if has_w else "",
        str(res_t.memory_config()) if has_res else "",
        str(y.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        nd_max = math.ceil(max_own / TILE)
        stride = 576 if use_one_read else 128
        scr_bytes = -(-((kt0 + max_own) * stride + (max_own * 64 if has_w else 0) + (max_own * 128 if has_res else 0)) // 64) * 64
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np0),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, nd_max),
            _cb(crs, 3, ttnn.uint32, scr_bytes, 1),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 5, ttnn.float32, FP32_TILE, np_tot),
            _cb(crs, 6, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 16, out_dtype, out_tb, nd_max),
            _cb(crs, 17, out_dtype, out_tb, max_own),
        ]
        if kt1 > 0:
            scr1_bytes = -(-(kt1 * stride) // 64) * 64
            cbs.append(_cb(crs, 9, ttnn.bfloat16, BF_TILE, np1))
            cbs.append(_cb(crs, 10, ttnn.uint32, scr1_bytes, 1))
        if has_w:
            cbs.append(_cb(crs, 2, ttnn.bfloat16, BF_TILE, nd_max))
        if has_res:
            cbs.append(_cb(crs, 8, residual.dtype, FP32_TILE if res_fp32 else BF_TILE, nd_max))

        ct_r = (
            [kt, kt0, np0, int(has_w), int(has_res), int(res_fp32), int(x_dram), int(use_one_read)]
            + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(w_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(res_t).get_compile_time_args())
        )
        ct_c = [np0, np1, int(has_w), int(has_res), int(has_scalar), int(out_fp32)]
        ct_w = [int(out_fp32), kt0, kt1, np1, int(x_dram), int(use_one_read)] + list(ttnn.TensorAccessorArgs(y).get_compile_time_args())

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, n_own) in zip(coords, splits):
            rd[c.x][c.y] = [x_addr, w_addr, res_addr, t0, n_own]
            cp[c.x][c.y] = [n_own, eps_b, inv_k_b, scalar_b]
            wr[c.x][c.y] = [y_addr, t0, n_own, x_addr]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        unpack[7] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if res_fp32:
            unpack[8] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = unpack

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_rmsnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_rmsnorm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_c,
                    runtime_args=cp,
                    config=ccfg,
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        cp = prog.kernels[2].runtime_args
        for c in coords:
            rd[c.x][c.y][0] = x_addr
            rd[c.x][c.y][1] = w_addr
            rd[c.x][c.y][2] = res_addr
            wr[c.x][c.y][0] = y_addr
            wr[c.x][c.y][3] = x_addr
            cp[c.x][c.y][1] = eps_b
            cp[c.x][c.y][2] = inv_k_b
            cp[c.x][c.y][3] = scalar_b

    ios = [x, y] + ([weight] if has_w else []) + ([residual] if has_res else [])
    ttnn.generic_op(ios, prog)
    return y


def gated_group_rmsnorm(y, z, weight, groups, eps=1e-5, *, memory_config=None):
    """Single-row decode gated group RMSNorm: bf16(rmsnorm_g(y * silu(z), eps) * weight).

    Splits the K columns across `groups` independent compute cores (one group of TG tiles per core,
    no inter-core synchronization). Supports interleaved L1 or DRAM [1, 1, 1, K] / [1, 1, K] BF16
    TILE tensors with K divisible by groups * 32.
    """
    device = y.device()
    y_shape = tuple(int(d) for d in y.shape)
    K = y_shape[-1]
    if y_shape[-2] != 1 or int(z.shape[-2]) != 1 or int(z.shape[-1]) < K or int(z.shape[-1]) % TILE != 0:
        raise ValueError(f"gated_group_rmsnorm: mismatched shapes y={y.shape}, z={z.shape}")
    if int(weight.shape[-1]) != K:
        raise ValueError(f"gated_group_rmsnorm: weight width {weight.shape[-1]} != K={K}")
    if groups < 1 or K % (groups * TILE) != 0:
        raise ValueError(f"gated_group_rmsnorm: K={K} must be divisible by groups*32={groups * TILE}")
    for name, t in (("y", y), ("z", z), ("weight", weight)):
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"gated_group_rmsnorm: {name} must be BF16 TILE, got {t.dtype} {t.layout}")
        if t.memory_config().is_sharded():
            raise ValueError(f"gated_group_rmsnorm: {name} must be interleaved")

    gsize = K // groups
    tg = gsize // TILE
    np_tiles = (tg + TILE - 1) // TILE
    grid = device.compute_with_storage_grid_size()
    if groups > grid.x * grid.y:
        raise ValueError(f"gated_group_rmsnorm: groups={groups} exceeds grid cores {grid.x * grid.y}")

    # Device-queried L1 budget check (read/write scratch + packed CBs)
    l1_need = (4 * np_tiles + 1) * BF_TILE + (2 * np_tiles + 2) * 4096 + 3 * tg * 128 + tg * BF_TILE
    free = dev_mod.l1_free(device)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"gated_group_rmsnorm: L1 need {l1_need} exceeds free L1 {free}")

    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
    )

    coords = [ttnn.CoreCoord(g // grid.y, g % grid.y) for g in range(groups)]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])

    y_addr = y.buffer_address()
    z_addr = z.buffer_address()
    w_addr = weight.buffer_address()
    out_addr = out.buffer_address()
    eps_b = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    inv_g_b = struct.unpack("<I", struct.pack("<f", 1.0 / float(gsize)))[0]

    key = (
        "fast_gated_gnorm",
        dev_mod.cache_device_id(device),
        K,
        groups,
        str(y.memory_config()),
        int(z.shape[-1]),
        str(z.memory_config()),
        str(weight.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        rscr_bytes = ((3 * tg * 128 + 63) // 64) * 64
        wscr_bytes = tg * BF_TILE
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 2, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 3, ttnn.bfloat16, rscr_bytes, 1),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 5, ttnn.float32, 4096, np_tiles),
            _cb(crs, 6, ttnn.float32, 4096, np_tiles),
            _cb(crs, 7, ttnn.float32, 4096, 1),
            _cb(crs, 8, ttnn.float32, 4096, 1),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 17, ttnn.bfloat16, wscr_bytes, 1),
        ]
        ct_r = (
            [tg, np_tiles]
            + list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(z).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(weight).get_compile_time_args())
        )
        ct_c = [np_tiles]
        ct_w = [tg, np_tiles] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for g, c in enumerate(coords):
            base_t = g * tg
            rd[c.x][c.y] = [y_addr, z_addr, w_addr, base_t]
            cp[c.x][c.y] = [eps_b, inv_g_b]
            wr[c.x][c.y] = [out_addr, base_t]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        unpack[5] = ttnn.UnpackToDestMode.UnpackToDestFp32
        unpack[8] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = unpack

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_gated_gnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_gated_gnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_gated_gnorm_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_c,
                    runtime_args=cp,
                    config=ccfg,
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        cp = prog.kernels[2].runtime_args
        for c in coords:
            rd[c.x][c.y][0] = y_addr
            rd[c.x][c.y][1] = z_addr
            rd[c.x][c.y][2] = w_addr
            wr[c.x][c.y][0] = out_addr
            cp[c.x][c.y][0] = eps_b
            cp[c.x][c.y][1] = inv_g_b

    ttnn.generic_op([y, z, weight, out], prog)
    return out
