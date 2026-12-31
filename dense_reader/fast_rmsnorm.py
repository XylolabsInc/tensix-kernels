# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""fast_rmsnorm.py: single-dispatch multi-core decode RMSNorm for [1, 1, 1, K] BF16 TILE tensors.

Multi-core single-row decode RMSNorm without inter-core synchronization: each core packs row 0 of
all KT tiles (64 B/tile) into NP = ceil(KT / 32) dense 32x32 tiles, reduces sum(x^2) in FP32 with
two HiFi4 matmuls, computes rsqrt(mean(x^2) + eps) in FP32 SFPU, and scales its assigned output
tiles by inv_rms (* gamma). Supports 1 to 3 output branches sharing one input reduction via
rms_norm_multi, and gated group RMSNorm via gated_group_rmsnorm.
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


def _rms_norm_impl(
    x,
    weights,
    eps,
    scalars,
    *,
    memory_config=None,
    outs=None,
    cores=None,
    residual=None,
    out_dtype=None,
    split_read=True,
    one_read=None,
    pre_add=False,
):
    device = x.device()
    if x.dtype not in (ttnn.bfloat16, ttnn.float32) or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"fast_rmsnorm: x must be bfloat16 or float32 TILE, got {x.dtype} {x.layout}")
    x_fp32 = x.dtype == ttnn.float32
    if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("fast_rmsnorm: x must be INTERLEAVED")
    shape = list(x.shape)
    k_dim = int(shape[-1])
    rows = math.prod(shape[:-1])
    if rows != 1 or k_dim <= 0 or k_dim % TILE:
        raise ValueError(f"fast_rmsnorm: requires 1 logical row and K % 32 == 0, got {shape}")

    pre_add = bool(pre_add)
    nout = 2 if pre_add else len(weights)
    if pre_add:
        if len(weights) != 1 or len(scalars) != 1:
            raise ValueError("fast_rmsnorm: pre_add expects 1 weight and 1 scalar")
        if x_fp32:
            raise ValueError("fast_rmsnorm: pre_add requires BF16 x")
    else:
        if nout < 1 or nout > 3:
            raise ValueError(f"fast_rmsnorm: nout must be 1..3, got {nout}")
        if len(scalars) != nout:
            raise ValueError(f"fast_rmsnorm: scalars length {len(scalars)} != nout {nout}")

    kt = k_dim // TILE
    use_split = bool(split_read and kt >= 2)
    kt0 = (kt // 2) if use_split else kt
    kt1 = kt - kt0
    np0 = math.ceil(kt0 / TILE)
    np1 = math.ceil(kt1 / TILE) if kt1 > 0 else 0
    np_tot = np0 + np1
    x_dram = x.memory_config().buffer_type == ttnn.BufferType.DRAM

    has_w = weights[0] is not None
    if (not pre_add and nout > 1) and any(w is None for w in weights):
        raise ValueError("fast_rmsnorm: rms_norm_multi requires all weights to be non-None")
    if has_w:
        for idx, w in enumerate(weights):
            if w.dtype != ttnn.bfloat16 or w.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise ValueError(
                    f"fast_rmsnorm: weight[{idx}] must be bfloat16 ROW_MAJOR, got {w.dtype} {w.layout}"
                )
            if tuple(w.shape) != (1, 1, kt, TILE):
                raise ValueError(
                    f"fast_rmsnorm: weight[{idx}] shape {tuple(w.shape)} != (1, 1, {kt}, {TILE})"
                )

    has_res = residual is not None
    if pre_add:
        if not has_res or residual.dtype != ttnn.bfloat16:
            raise ValueError("fast_rmsnorm: pre_add requires BF16 residual/add_in")
    elif has_res and nout > 1:
        raise ValueError("fast_rmsnorm: residual is only supported for single output")
    res_fp32 = False
    res_dram = False
    if has_res:
        if residual.layout != ttnn.TILE_LAYOUT or residual.dtype not in (ttnn.bfloat16, ttnn.float32):
            raise ValueError(f"fast_rmsnorm: residual must be bf16/fp32 TILE, got {residual.dtype} {residual.layout}")
        if residual.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError("fast_rmsnorm: residual must be INTERLEAVED")
        if list(residual.shape) != shape:
            raise ValueError(f"fast_rmsnorm: residual shape {list(residual.shape)} != {shape}")
        res_fp32 = residual.dtype == ttnn.float32
        res_dram = residual.memory_config().buffer_type == ttnn.BufferType.DRAM

    sc_f = [float(v) for v in scalars]
    has_sc = [v != 1.0 for v in sc_f]
    if outs is not None:
        ys = list(outs)
        if len(ys) != nout:
            raise ValueError(f"fast_rmsnorm: outs length {len(ys)} != nout {nout}")
        if out_dtype is None:
            out_dtype = ys[0].dtype
        if out_dtype not in (ttnn.bfloat16, ttnn.float32):
            raise ValueError(f"fast_rmsnorm: out_dtype must be bf16 or fp32, got {out_dtype}")
        for i, yt in enumerate(ys):
            if yt.layout != ttnn.TILE_LAYOUT or yt.dtype != out_dtype:
                raise ValueError(f"fast_rmsnorm: outs[{i}] must be {out_dtype} TILE, got {yt.dtype} {yt.layout}")
            if yt.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
                raise ValueError(f"fast_rmsnorm: outs[{i}] must be INTERLEAVED")
            if list(yt.shape) != shape:
                raise ValueError(f"fast_rmsnorm: outs[{i}] shape {list(yt.shape)} != {shape}")
            if yt.memory_config().buffer_type != ys[0].memory_config().buffer_type:
                raise ValueError("fast_rmsnorm: all outs must share the same buffer_type")
    else:
        if out_dtype is None:
            out_dtype = residual.dtype if has_res else ttnn.bfloat16
        if out_dtype not in (ttnn.bfloat16, ttnn.float32):
            raise ValueError(f"fast_rmsnorm: out_dtype must be bf16 or fp32, got {out_dtype}")
        mc = memory_config or ttnn.L1_MEMORY_CONFIG
        if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError("fast_rmsnorm: memory_config must be INTERLEAVED")
        ys = [
            ttnn.allocate_tensor_on_device(ttnn.Shape(shape), out_dtype, ttnn.TILE_LAYOUT, device, mc)
            for _ in range(nout)
        ]
    out_fp32 = out_dtype == ttnn.float32
    out_tb = FP32_TILE if out_fp32 else BF_TILE

    g = dev_mod.worker_grid(device)
    use_cores = 32 if cores is None else int(cores)
    nc = max(1, min(use_cores, kt, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    base, rem = divmod(kt, nc)
    max_own = base + (1 if rem else 0)
    nd_max = math.ceil(max_own / TILE)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]

    x_cb_dt = ttnn.float32 if x_fp32 else ttnn.bfloat16
    x_cb_tb = FP32_TILE if x_fp32 else BF_TILE
    free = dev_mod.l1_free(device)

    res_direct = (not res_dram) or res_fp32
    add_direct = not res_dram
    nw = 1 if pre_add else nout
    out_dram = ys[0].memory_config().buffer_type == ttnn.BufferType.DRAM

    def _l1_calc(one_r):
        x_direct = (not one_r) and ((not x_dram) or x_fp32)
        st = (1152 if x_fp32 else 576) if one_r else 128
        sb = (
            (0 if x_direct else (kt0 + max_own) * st)
            + (nw * max_own * 64 if has_w else 0)
            + (max_own * 128 if (has_res and not res_direct) else 0)
            + (kt0 * 128 if (pre_add and not add_direct) else 0)
        )
        sb = max(64, -(-sb // 64) * 64)
        sb1_raw = (0 if x_direct else kt1 * st) + (kt1 * 128 if (pre_add and not add_direct) else 0)
        sb1 = 0 if (kt1 == 0 or sb1_raw == 0) else -(-sb1_raw // 64) * 64
        need = (
            (np0 + np1 + nd_max) * x_cb_tb
            + ((np0 + np1) * BF_TILE if pre_add else 0)
            + (1 + (nw * nd_max if has_w else 0)) * BF_TILE
            + (np_tot + 2) * FP32_TILE
            + (nd_max * (FP32_TILE if res_fp32 else BF_TILE) if has_res else 0)
            + nout * (nd_max + max_own) * out_tb
            + sb
            + sb1
        )
        return sb, sb1, need

    use_one_read = bool(x_dram and not x_fp32) if one_read is None else bool(one_read)
    scr_bytes, scr1_bytes, l1_need = _l1_calc(use_one_read)
    if use_one_read and free is not None and l1_need + 65536 > free:
        use_one_read = False
        scr_bytes, scr1_bytes, l1_need = _l1_calc(False)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"fast_rmsnorm: L1 need {l1_need} exceeds free L1 {free}")

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / k_dim)
    sc0_b = _bits(sc_f[0])
    sc1_b = _bits(sc_f[1]) if (not pre_add and nout >= 2) else _bits(1.0)
    sc2_b = _bits(sc_f[2]) if (not pre_add and nout >= 3) else _bits(1.0)
    x_addr = x.buffer_address()
    w0_addr = weights[0].buffer_address() if has_w else 0
    w1_addr = weights[1].buffer_address() if (has_w and nw >= 2) else 0
    w2_addr = weights[2].buffer_address() if (has_w and nw >= 3) else 0
    res_addr = residual.buffer_address() if has_res else 0
    y0_addr = ys[0].buffer_address()
    y1_addr = ys[1].buffer_address() if nout >= 2 else 0
    y2_addr = ys[2].buffer_address() if nout >= 3 else 0

    w0_t = weights[0] if has_w else x
    w1_t = weights[1] if (has_w and nw >= 2) else w0_t
    w2_t = weights[2] if (has_w and nw >= 3) else w0_t
    res_t = residual if has_res else x
    y1_t = ys[1] if nout >= 2 else ys[0]
    y2_t = ys[2] if nout >= 3 else ys[0]

    key = (
        "fast_rmsnorm_v4",
        pre_add,
        out_dram,
        dev_mod.cache_device_id(device),
        kt,
        kt0,
        nc,
        nout,
        has_w,
        has_res,
        res_fp32,
        tuple(has_sc),
        out_fp32,
        x_dram,
        x_fp32,
        use_one_read,
        str(x.memory_config()),
        tuple(str(w.memory_config()) for w in weights) if has_w else None,
        str(residual.memory_config()) if has_res else None,
        tuple(str(y.memory_config()) for y in ys),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, x_cb_dt, x_cb_tb, np0),
            _cb(crs, 1, x_cb_dt, x_cb_tb, nd_max),
            _cb(crs, 3, ttnn.uint32, scr_bytes, 1),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 5, ttnn.float32, FP32_TILE, np_tot),
            _cb(crs, 6, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 16, out_dtype, out_tb, nout * nd_max),
            _cb(crs, 17, out_dtype, out_tb, nout * max_own),
        ]
        if kt1 > 0:
            cbs.append(_cb(crs, 9, x_cb_dt, x_cb_tb, np1))
            if scr1_bytes > 0:
                cbs.append(_cb(crs, 10, ttnn.uint32, scr1_bytes, 1))
        if has_w:
            cbs.append(_cb(crs, 2, ttnn.bfloat16, BF_TILE, nw * nd_max))
        if pre_add:
            cbs.append(_cb(crs, 12, ttnn.bfloat16, BF_TILE, np0))
            if kt1 > 0:
                cbs.append(_cb(crs, 13, ttnn.bfloat16, BF_TILE, np1))
        if has_res:
            cbs.append(_cb(crs, 8, residual.dtype, FP32_TILE if res_fp32 else BF_TILE, nd_max))

        ct_r = (
            [kt, kt0, np0, int(has_w), int(has_res), int(res_fp32), int(x_dram), int(use_one_read), nout, int(x_fp32), int(res_dram), int(pre_add)]
            + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(w0_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(res_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(w1_t).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(w2_t).get_compile_time_args())
        )
        ct_c = [
            np0,
            np1,
            int(has_w),
            int(has_res),
            int(has_sc[0]),
            int(out_fp32),
            nout,
            int(has_sc[1]) if (not pre_add and nout >= 2) else 0,
            int(has_sc[2]) if (not pre_add and nout >= 3) else 0,
            int(pre_add),
        ]
        ct_w = [int(out_fp32), kt0, kt1, np1, int(x_dram), int(use_one_read), nout, int(x_fp32), int(pre_add), int(res_dram), int(out_dram)]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, n_own) in zip(coords, splits):
            rd[c.x][c.y] = [x_addr, w0_addr, res_addr, t0, n_own, w1_addr, w2_addr]
            cp[c.x][c.y] = [n_own, eps_b, inv_k_b, sc0_b, sc1_b, sc2_b]
            wr[c.x][c.y] = [y0_addr, t0, n_own, x_addr, y1_addr, y2_addr, res_addr]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        if x_fp32:
            unpack[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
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
            rd[c.x][c.y][1] = w0_addr
            rd[c.x][c.y][2] = res_addr
            rd[c.x][c.y][5] = w1_addr
            rd[c.x][c.y][6] = w2_addr
            wr[c.x][c.y][0] = y0_addr
            wr[c.x][c.y][3] = x_addr
            wr[c.x][c.y][4] = y1_addr
            wr[c.x][c.y][5] = y2_addr
            wr[c.x][c.y][6] = res_addr
            cp[c.x][c.y][1] = eps_b
            cp[c.x][c.y][2] = inv_k_b
            cp[c.x][c.y][3] = sc0_b
            cp[c.x][c.y][4] = sc1_b
            cp[c.x][c.y][5] = sc2_b

    ios = [x] + ys + (list(weights) if has_w else []) + ([residual] if has_res else [])
    ttnn.generic_op(ios, prog)
    return ys


def rms_norm(
    x,
    weight,
    eps,
    *,
    memory_config=None,
    out=None,
    cores=None,
    residual=None,
    scalar=1.0,
    out_dtype=None,
    split_read=True,
    one_read=None,
):
    """Single-row decode RMSNorm on [..., 1, K] BF16 TILE interleaved x, optional [1, 1, KT, 32]
    BF16 ROW_MAJOR weight sticks (ops.norm_weight format). Returns BF16 TILE tensor in memory_config."""
    outs = [out] if out is not None else None
    return _rms_norm_impl(
        x,
        [weight],
        eps,
        [scalar],
        memory_config=memory_config,
        outs=outs,
        cores=cores,
        residual=residual,
        out_dtype=out_dtype,
        split_read=split_read,
        one_read=one_read,
    )[0]




def add_rms_norm(
    x,
    add_in,
    weight,
    eps,
    *,
    memory_config=None,
    out=None,
    out_sum=None,
    cores=None,
    scalar=1.0,
    split_read=True,
    one_read=None,
):
    """Fused decode residual-add + RMSNorm: returns (rmsnorm(bf16(x + add_in), weight, eps), bf16(x + add_in))."""
    outs = [out, out_sum] if (out is not None and out_sum is not None) else None
    ys = _rms_norm_impl(
        x,
        [weight],
        eps,
        [scalar],
        memory_config=memory_config,
        outs=outs,
        cores=cores,
        residual=add_in,
        out_dtype=ttnn.bfloat16,
        split_read=split_read,
        one_read=one_read,
        pre_add=True,
    )
    return ys[0], ys[1]


def rms_norm_multi(
    x,
    weights,
    eps,
    *,
    scalars=None,
    memory_config=None,
    outs=None,
    cores=None,
    split_read=True,
    one_read=None,
):
    """Fused multi-output decode RMSNorm sharing one reduction of x across 2 or 3 gamma weights."""
    ws = list(weights)
    if len(ws) not in (2, 3):
        raise ValueError(f"rms_norm_multi: expected 2 or 3 weights, got {len(ws)}")
    scs = [1.0] * len(ws) if scalars is None else list(scalars)
    return tuple(
        _rms_norm_impl(
            x,
            ws,
            eps,
            scs,
            memory_config=memory_config,
            outs=outs,
            cores=cores,
            residual=None,
            out_dtype=ttnn.bfloat16,
            split_read=split_read,
            one_read=one_read,
        )
    )


def gated_group_rmsnorm(y, z, weight, groups, eps=1e-5, *, memory_config=None, one_read=True, z_col=0):
    """Single-row decode gated group RMSNorm: bf16(rmsnorm_g(y * silu(z), eps) * weight).

    Splits the K columns across `groups` independent compute cores (one group of TG tiles per core,
    no inter-core synchronization). Supports interleaved L1 or DRAM [1, 1, 1, K] / [1, 1, K] BF16
    TILE tensors with K divisible by groups * 32.
    """
    device = y.device()
    y_shape = tuple(int(d) for d in y.shape)
    K = y_shape[-1]
    z_col = int(z_col)
    if z_col < 0:
        raise ValueError(f"gated_group_rmsnorm: z_col must be >= 0, got {z_col}")
    if y_shape[-2] != 1 or int(z.shape[-2]) != 1 or int(z.shape[-1]) < z_col * TILE + K or int(z.shape[-1]) % TILE != 0:
        raise ValueError(f"gated_group_rmsnorm: mismatched shapes y={y.shape}, z={z.shape}, z_col={z_col}")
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
    grid = dev_mod.worker_grid(device)
    if groups > grid.x * grid.y:
        raise ValueError(f"gated_group_rmsnorm: groups={groups} exceeds grid cores {grid.x * grid.y}")

    use_one_read = bool(one_read)
    stride = 576 if use_one_read else 128
    rscr_bytes = ((2 * tg * stride + 63) // 64) * 64
    wscr_bytes = tg * BF_TILE

    # Device-queried L1 budget check (read/write scratch + packed CBs)
    l1_need = (4 * np_tiles + 1) * BF_TILE + (2 * np_tiles + 2) * 4096 + rscr_bytes + wscr_bytes
    free = dev_mod.l1_free(device)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"gated_group_rmsnorm: L1 need {l1_need} exceeds free L1 {free}")

    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
    )

    y_dram = y.memory_config().buffer_type == ttnn.BufferType.DRAM
    z_dram = z.memory_config().buffer_type == ttnn.BufferType.DRAM
    w_dram = weight.memory_config().buffer_type == ttnn.BufferType.DRAM
    out_dram = out.memory_config().buffer_type == ttnn.BufferType.DRAM

    coords = [ttnn.CoreCoord(g // grid.y, g % grid.y) for g in range(groups)]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])

    y_addr = y.buffer_address()
    z_addr = z.buffer_address()
    w_addr = weight.buffer_address()
    out_addr = out.buffer_address()
    eps_b = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    inv_g_b = struct.unpack("<I", struct.pack("<f", 1.0 / float(gsize)))[0]

    key = (
        "fast_gated_gnorm_v2",
        dev_mod.cache_device_id(device),
        K,
        groups,
        y_dram,
        z_dram,
        w_dram,
        out_dram,
        use_one_read,
        int(z.shape[-1]),
        z_col,
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 2, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 3, ttnn.uint32, rscr_bytes, 1),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 5, ttnn.float32, 4096, np_tiles),
            _cb(crs, 6, ttnn.float32, 4096, np_tiles),
            _cb(crs, 7, ttnn.float32, 4096, 1),
            _cb(crs, 8, ttnn.float32, 4096, 1),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 17, ttnn.bfloat16, wscr_bytes, 1),
        ]
        ct_r = [tg, np_tiles, int(y_dram), int(z_dram), int(use_one_read)]
        ct_c = [np_tiles]
        ct_w = [tg, np_tiles, int(w_dram), int(out_dram), int(use_one_read)]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for g, c in enumerate(coords):
            base_t = g * tg
            rd[c.x][c.y] = [y_addr, z_addr, base_t, base_t + z_col]
            cp[c.x][c.y] = [eps_b, inv_g_b]
            wr[c.x][c.y] = [out_addr, base_t, w_addr]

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
            wr[c.x][c.y][0] = out_addr
            wr[c.x][c.y][2] = w_addr
            cp[c.x][c.y][0] = eps_b
            cp[c.x][c.y][1] = inv_g_b

    ttnn.generic_op([y, z, weight, out], prog)
    return out


def _partition_dense_slices(kt: int, max_cores: int, target_cores: int | None = None):
    """Partition KT tiles across cores so every core stays inside one 32-tile dense tile."""
    np_cnt = (kt + 31) // 32
    if target_cores is None:
        nc_target = min(kt, max_cores, 16 if kt <= 64 else 32)
    else:
        nc_target = max(np_cnt, min(int(target_cores), kt, max_cores))
    groups = [min(32, kt - pt * 32) for pt in range(np_cnt)]
    # Allocate cores across dense-tile groups proportionally, guaranteeing >= 1 per group.
    alloc = [max(1, min(g, (nc_target * g) // kt)) for g in groups]
    rem = nc_target - sum(alloc)
    while rem > 0:
        progressed = False
        for idx in sorted(range(np_cnt), key=lambda j: groups[j] / alloc[j], reverse=True):
            if alloc[idx] < groups[idx] and rem > 0:
                alloc[idx] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break
    while sum(alloc) > max_cores:
        for idx in sorted(range(np_cnt), key=lambda j: alloc[j], reverse=True):
            if alloc[idx] > 1 and sum(alloc) > max_cores:
                alloc[idx] -= 1
    slices = []
    for pt, (glen, nc_g) in enumerate(zip(groups, alloc)):
        g0 = pt * 32
        base, extra = divmod(glen, nc_g)
        pos = g0
        for j in range(nc_g):
            cnt = base + (1 if j < extra else 0)
            slices.append((pos, cnt))
            pos += cnt
    return slices


def dense_add_rmsnorm(
    y,
    residual,
    weight,
    eps: float,
    *,
    cores: int | None = None,
    memory_config=None,
    dense_x_out: bool = False,
):
    """Single-rank fused dense-L1 residual add and decode RMSNorm.

    Expects dense-packed y [1, 1, 32, NP*32] (BF16 TILE, L1 interleaved), optional residual
    (sparse [1, 1, 1, K] or dense [1, 1, 32, NP*32], BF16 TILE, L1 interleaved), and standard
    ROW_MAJOR BF16 weight (..., K/32, 32). Returns (x_new, h_norm).
    """
    return reduce2_add_rmsnorm(
        y,
        residual,
        weight,
        eps,
        cores=cores,
        memory_config=memory_config,
        dense_in=True,
        dense_x_out=dense_x_out,
        two_ranks=False,
    )


def reduce2_add_rmsnorm(
    y_all,
    residual,
    weight,
    eps: float,
    *,
    cores: int | None = None,
    memory_config=None,
    dense_in: bool = False,
    dense_x_out: bool = False,
    two_ranks: bool = True,
):
    """Fused 2-rank partial reduction, optional residual add, and decode RMSNorm.

    When dense_in=False, expects y_all of shape [1, 1, 1, 2*K] (BF16 TILE, L1 interleaved).
    When dense_in=True, expects y_all of shape [1, 1, 32, 2*NP*32] holding rank-0 and rank-1
    dense-packed partials (NP = ceil((K/32)/32) tiles each).
    residual may be None, sparse [1, 1, 1, K], or dense-packed [1, 1, 32, NP*32] (auto-detected).
    weight is standard ROW_MAJOR BF16 (..., K/32, 32) in DRAM or L1.
    Returns (x_new, h_norm) in L1_MEMORY_CONFIG, with x_new dense-packed if dense_x_out=True.
    """
    device = y_all.device()
    if y_all.dtype != ttnn.bfloat16 or y_all.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"reduce2_add_rmsnorm: y_all must be BF16 TILE, got {y_all.dtype} {y_all.layout}")
    if y_all.memory_config().buffer_type != ttnn.BufferType.L1 or y_all.memory_config().is_sharded():
        raise ValueError("reduce2_add_rmsnorm: y_all must be L1 interleaved")
    if weight.dtype != ttnn.bfloat16 or weight.layout != ttnn.ROW_MAJOR_LAYOUT or int(weight.shape[-1]) != TILE:
        raise ValueError(
            f"reduce2_add_rmsnorm: weight must be BF16 ROW_MAJOR (..., K/32, {TILE}), "
            f"got {weight.dtype} {weight.layout} {tuple(weight.shape)}"
        )
    kt = int(weight.shape[-2])
    K = kt * TILE
    np_cnt = (kt + 31) // 32
    use_dense_in = bool(dense_in)
    use_dense_x_out = bool(dense_x_out)
    use_two_ranks = bool(two_ranks)
    r_mult = 2 if use_two_ranks else 1
    if use_dense_in:
        if int(y_all.shape[-2]) != TILE or int(y_all.shape[-1]) != r_mult * np_cnt * TILE:
            raise ValueError(
                f"reduce2_add_rmsnorm: dense y_all shape {tuple(y_all.shape)} != (..., {TILE}, {r_mult * np_cnt * TILE})"
            )
    else:
        if int(y_all.shape[-2]) != 1 or int(y_all.shape[-1]) != r_mult * K:
            raise ValueError(
                f"reduce2_add_rmsnorm: sparse y_all shape {tuple(y_all.shape)} != (..., 1, {r_mult * K})"
            )

    has_res = residual is not None
    use_dense_x_in = False
    if has_res:
        if residual.dtype != ttnn.bfloat16 or residual.layout != ttnn.TILE_LAYOUT:
            raise ValueError("reduce2_add_rmsnorm: residual must be BF16 TILE")
        if residual.memory_config().buffer_type != ttnn.BufferType.L1 or residual.memory_config().is_sharded():
            raise ValueError("reduce2_add_rmsnorm: residual must be L1 interleaved")
        if int(residual.shape[-2]) == TILE and int(residual.shape[-1]) == np_cnt * TILE:
            use_dense_x_in = True
        elif int(residual.shape[-2]) == 1 and int(residual.shape[-1]) == K:
            use_dense_x_in = False
        else:
            raise ValueError(
                f"reduce2_add_rmsnorm: residual shape {tuple(residual.shape)} incompatible with K={K}"
            )

    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    if mc.buffer_type != ttnn.BufferType.L1 or mc.is_sharded():
        raise ValueError("reduce2_add_rmsnorm: output memory_config must be L1 interleaved")

    grid = dev_mod.worker_grid(device)
    max_cores = grid.x * grid.y
    slices = _partition_dense_slices(kt, max_cores, cores)
    max_own = max(cnt for _, cnt in slices)
    w_pages = max(1, (max_own * 64 + BF_TILE - 1) // BF_TILE)
    wscr_pages = (max_own if use_dense_x_out else (2 * max_own)) + w_pages

    # Device-queried L1 budget check
    l1_need = (
        (((1 if use_two_ranks else 0) + (2 if has_res else 1)) * np_cnt + 5 + wscr_pages) * BF_TILE
        + (np_cnt + 2) * FP32_TILE
    )
    free = dev_mod.l1_free(device)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"reduce2_add_rmsnorm: L1 need {l1_need} exceeds free L1 {free}")

    nc = len(slices)
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(nc)]
    x_shape = ttnn.Shape([1, 1, TILE, np_cnt * TILE]) if use_dense_x_out else ttnn.Shape([1, 1, 1, K])
    out_x = ttnn.allocate_tensor_on_device(x_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
    out_h = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / float(K))
    ya = y_all.buffer_address()
    xa = residual.buffer_address() if has_res else 0
    wa = weight.buffer_address()
    oxa = out_x.buffer_address()
    oha = out_h.buffer_address()

    w_dram = weight.memory_config().buffer_type == ttnn.BufferType.DRAM
    key = (
        "reduce2_add_rmsnorm_v3",
        dev_mod.cache_device_id(device),
        K,
        has_res,
        use_dense_in,
        use_dense_x_in,
        use_dense_x_out,
        use_two_ranks,
        w_dram,
        tuple(slices),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 3, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 5, ttnn.float32, FP32_TILE, np_cnt),
            _cb(crs, 6, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 8, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 17, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 18, ttnn.bfloat16, BF_TILE, wscr_pages),
        ]
        if use_two_ranks:
            cbs.append(_cb(crs, 2, ttnn.bfloat16, BF_TILE, np_cnt))
        if has_res:
            cbs.append(_cb(crs, 1, ttnn.bfloat16, BF_TILE, np_cnt))

        ct_r = [kt, np_cnt, int(has_res), int(use_dense_in), int(use_dense_x_in)]
        ct_w = [kt, np_cnt, int(use_dense_in), int(use_dense_x_out), int(use_two_ranks)] + list(
            ttnn.TensorAccessorArgs(weight).get_compile_time_args()
        )
        ct_c = [np_cnt, int(has_res), int(use_two_ranks)]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(coords, slices):
            rd[c.x][c.y] = [ya, xa, t0]
            wr[c.x][c.y] = [ya, wa, oxa, oha, t0, cnt]
            cp[c.x][c.y] = [t0 >> 5, eps_b, inv_k_b]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        unpack[7] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = unpack

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_add_rmsnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_add_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_add_rmsnorm_compute.cpp"),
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
        for c, (t0, cnt) in zip(coords, slices):
            rd[c.x][c.y][0] = ya
            rd[c.x][c.y][1] = xa
            wr[c.x][c.y][0] = ya
            wr[c.x][c.y][1] = wa
            wr[c.x][c.y][2] = oxa
            wr[c.x][c.y][3] = oha
            cp[c.x][c.y][1] = eps_b
            cp[c.x][c.y][2] = inv_k_b

    tensors = [y_all, residual, weight, out_x, out_h] if has_res else [y_all, weight, out_x, out_h]
    ttnn.generic_op(tensors, prog)
    return out_x, out_h


def reduce2_unpack(
    y_all,
    *,
    kt: int,
    cores: int | None = None,
    memory_config=None,
):
    """Sum rank-0 and rank-1 dense-packed partials [1, 1, 32, 2*NP*32] -> [1, 1, 1, kt*32] BF16 L1."""
    device = y_all.device()
    if y_all.dtype != ttnn.bfloat16 or y_all.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"reduce2_unpack: y_all must be BF16 TILE, got {y_all.dtype} {y_all.layout}")
    if y_all.memory_config().buffer_type != ttnn.BufferType.L1 or y_all.memory_config().is_sharded():
        raise ValueError("reduce2_unpack: y_all must be L1 interleaved")
    kt = int(kt)
    K = kt * TILE
    np_cnt = (kt + 31) // 32
    if int(y_all.shape[-2]) != TILE or int(y_all.shape[-1]) != 2 * np_cnt * TILE:
        raise ValueError(
            f"reduce2_unpack: y_all shape {tuple(y_all.shape)} != (..., {TILE}, {2 * np_cnt * TILE})"
        )
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    if mc.buffer_type != ttnn.BufferType.L1 or mc.is_sharded():
        raise ValueError("reduce2_unpack: output memory_config must be L1 interleaved")

    grid = dev_mod.worker_grid(device)
    max_cores = grid.x * grid.y
    nc_target = min(kt, max_cores) if cores is None else max(1, min(int(cores), kt, max_cores))
    base, extra = divmod(kt, nc_target)
    slices = []
    pos = 0
    for i in range(nc_target):
        cnt = base + (1 if i < extra else 0)
        slices.append((pos, cnt))
        pos += cnt
    max_own = max(cnt for _, cnt in slices)
    l1_need = 3 * max_own * BF_TILE
    free = dev_mod.l1_free(device)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"reduce2_unpack: L1 need {l1_need} exceeds free L1 {free}")

    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(nc_target)]
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
    ya, oa = y_all.buffer_address(), out.buffer_address()

    key = ("reduce2_unpack_v1", dev_mod.cache_device_id(device), kt, tuple(slices))
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, max_own),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, max_own),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, max_own),
        ]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(coords, slices):
            rd[c.x][c.y] = [ya, t0, cnt]
            wr[c.x][c.y] = [ya, oa, t0, cnt]
            cp[c.x][c.y] = [cnt]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_unpack_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=[],
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_unpack_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=[np_cnt],
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_unpack_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=[],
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
        for c in coords:
            rd[c.x][c.y][0] = ya
            wr[c.x][c.y][0] = ya
            wr[c.x][c.y][1] = oa

    ttnn.generic_op([y_all, out], prog)
    return out


def dense_rmsnorm(
    y,
    weight,
    eps: float,
    *,
    residual=None,
    scalar: float = 1.0,
    cores: int | None = None,
    memory_config=None,
    dense_out: bool = False,
):
    """Single-rank fused dense-L1 post-RMSNorm, optional BF16/FP32 residual add, and optional scalar.

    Expects dense-packed y [1, 1, 32, NP*32] (BF16 TILE, L1 interleaved), standard ROW_MAJOR
    BF16 weight (..., K/32, 32), and optional residual (sparse [1, 1, 1, K] BF16/FP32 or dense
    [1, 1, 32, NP*32] BF16 L1 interleaved). Computes (rms_norm(y, weight, eps) + residual) * scalar.
    """
    return reduce2_rmsnorm(
        y,
        weight,
        eps,
        residual=residual,
        scalar=scalar,
        cores=cores,
        memory_config=memory_config,
        dense_out=dense_out,
        two_ranks=False,
    )


def reduce2_rmsnorm(
    y_all,
    weight,
    eps: float,
    *,
    residual=None,
    scalar: float = 1.0,
    cores: int | None = None,
    memory_config=None,
    dense_out: bool = False,
    two_ranks: bool = True,
):
    """Fused 2-rank dense partial reduction, post-RMSNorm, and optional BF16/FP32 residual add.

    Expects dense-packed y_all [1, 1, 32, 2*NP*32] (BF16 TILE, L1 interleaved), standard ROW_MAJOR
    BF16 weight (..., K/32, 32), and optional residual [1, 1, 1, K] (BF16 or FP32 TILE, L1 or DRAM).
    Returns rms_norm(bf16(y0 + y1), weight, eps) (+ residual), preserving FP32 output when residual is FP32.
    """
    device = y_all.device()
    if y_all.dtype != ttnn.bfloat16 or y_all.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"reduce2_rmsnorm: y_all must be BF16 TILE, got {y_all.dtype} {y_all.layout}")
    if y_all.memory_config().buffer_type != ttnn.BufferType.L1 or y_all.memory_config().is_sharded():
        raise ValueError("reduce2_rmsnorm: y_all must be L1 interleaved")
    if weight.dtype != ttnn.bfloat16 or weight.layout != ttnn.ROW_MAJOR_LAYOUT or int(weight.shape[-1]) != TILE:
        raise ValueError(
            f"reduce2_rmsnorm: weight must be BF16 ROW_MAJOR (..., K/32, {TILE}), "
            f"got {weight.dtype} {weight.layout} {tuple(weight.shape)}"
        )
    kt = int(weight.shape[-2])
    K = kt * TILE
    np_cnt = (kt + 31) // 32
    use_two_ranks = bool(two_ranks)
    r_mult = 2 if use_two_ranks else 1
    if int(y_all.shape[-2]) != TILE or int(y_all.shape[-1]) != r_mult * np_cnt * TILE:
        raise ValueError(
            f"reduce2_rmsnorm: y_all shape {tuple(y_all.shape)} != (..., {TILE}, {r_mult * np_cnt * TILE})"
        )
    has_res = residual is not None
    res_fp32 = False
    dense_res_in = False
    if has_res:
        if residual.dtype not in (ttnn.bfloat16, ttnn.float32) or residual.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"reduce2_rmsnorm: residual must be BF16/FP32 TILE, got {residual.dtype} {residual.layout}")
        if (
            residual.dtype == ttnn.bfloat16
            and residual.memory_config().buffer_type == ttnn.BufferType.L1
            and not residual.memory_config().is_sharded()
            and int(residual.shape[-2]) == TILE
            and int(residual.shape[-1]) == np_cnt * TILE
        ):
            dense_res_in = True
        elif int(residual.shape[-2]) == 1 and int(residual.shape[-1]) == K:
            dense_res_in = False
        else:
            raise ValueError(f"reduce2_rmsnorm: residual shape {tuple(residual.shape)} incompatible with K={K}")
        res_fp32 = residual.dtype == ttnn.float32

    sc_f = float(scalar)
    has_scalar = sc_f != 1.0
    use_dense_out = bool(dense_out)
    out_fp32 = res_fp32
    out_dt = ttnn.float32 if out_fp32 else ttnn.bfloat16
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    if mc.is_sharded():
        raise ValueError("reduce2_rmsnorm: output memory_config must be interleaved")
    if use_dense_out and (out_fp32 or mc.buffer_type != ttnn.BufferType.L1):
        raise ValueError("reduce2_rmsnorm: dense_out requires BF16 L1 interleaved output")
    out_dram = mc.buffer_type == ttnn.BufferType.DRAM

    grid = dev_mod.worker_grid(device)
    max_cores = grid.x * grid.y
    slices = _partition_dense_slices(kt, max_cores, cores)
    max_own = max(cnt for _, cnt in slices)
    o_pages = 0 if use_dense_out else ((2 * max_own) if out_fp32 else max_own)
    w_pages = max(1, (max_own * 64 + BF_TILE - 1) // BF_TILE)
    wscr_pages = o_pages + w_pages
    rscr_pages = 0 if (not has_res or dense_res_in) else max(1, (max_own * 128 + BF_TILE - 1) // BF_TILE)

    l1_need = (
        ((2 if use_two_ranks else 1) * np_cnt + 3 + wscr_pages + rscr_pages) * BF_TILE
        + (np_cnt + 2 + (1 if out_fp32 else 0) + (1 if res_fp32 else 0)) * FP32_TILE
    )
    free = dev_mod.l1_free(device)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"reduce2_rmsnorm: L1 need {l1_need} exceeds free L1 {free}")

    nc = len(slices)
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(nc)]
    out_shape = ttnn.Shape([1, 1, TILE, np_cnt * TILE]) if use_dense_out else ttnn.Shape([1, 1, 1, K])
    out = ttnn.allocate_tensor_on_device(out_shape, out_dt, ttnn.TILE_LAYOUT, device, mc)

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / float(K))
    sc_b = _bits(sc_f)
    ya = y_all.buffer_address()
    ra = residual.buffer_address() if has_res else 0
    wa = weight.buffer_address()
    oa = out.buffer_address()

    w_dram = weight.memory_config().buffer_type == ttnn.BufferType.DRAM
    r_dram = residual.memory_config().buffer_type == ttnn.BufferType.DRAM if has_res else False
    res_t = residual if has_res else y_all

    key = (
        "reduce2_post_rmsnorm_v3",
        dev_mod.cache_device_id(device),
        K,
        has_res,
        res_fp32,
        dense_res_in,
        has_scalar,
        use_dense_out,
        use_two_ranks,
        r_dram,
        w_dram,
        out_dram,
        tuple(slices),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 3, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 5, ttnn.float32, FP32_TILE, np_cnt),
            _cb(crs, 6, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 8, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 16, out_dt, FP32_TILE if out_fp32 else BF_TILE, 1),
            _cb(crs, 18, ttnn.bfloat16, BF_TILE, wscr_pages),
        ]
        if use_two_ranks:
            cbs.append(_cb(crs, 2, ttnn.bfloat16, BF_TILE, np_cnt))
        if has_res:
            cbs.append(_cb(crs, 1, ttnn.float32 if res_fp32 else ttnn.bfloat16, FP32_TILE if res_fp32 else BF_TILE, 1))
            if not dense_res_in:
                cbs.append(_cb(crs, 10, ttnn.bfloat16, BF_TILE, rscr_pages))

        ct_r = [kt, np_cnt, int(has_res), int(res_fp32), int(dense_res_in)] + list(
            ttnn.TensorAccessorArgs(res_t).get_compile_time_args()
        )
        ct_w = [kt, np_cnt, int(out_fp32), int(out_dram), int(use_two_ranks), int(use_dense_out)] + list(
            ttnn.TensorAccessorArgs(weight).get_compile_time_args()
        )
        ct_c = [np_cnt, int(has_res), int(out_fp32), int(use_two_ranks), int(has_scalar)]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(coords, slices):
            rd[c.x][c.y] = [ya, ra, t0, cnt]
            wr[c.x][c.y] = [ya, wa, oa, t0, cnt]
            cp[c.x][c.y] = [t0 >> 5, eps_b, inv_k_b, sc_b]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        unpack[7] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if res_fp32:
            unpack[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = unpack

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_post_rmsnorm_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_post_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("reduce2_post_rmsnorm_compute.cpp"),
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
            rd[c.x][c.y][0] = ya
            rd[c.x][c.y][1] = ra
            wr[c.x][c.y][0] = ya
            wr[c.x][c.y][1] = wa
            wr[c.x][c.y][2] = oa
            cp[c.x][c.y][1] = eps_b
            cp[c.x][c.y][2] = inv_k_b
            cp[c.x][c.y][3] = sc_b

    tensors = [y_all, residual, weight, out] if has_res else [y_all, weight, out]
    ttnn.generic_op(tensors, prog)
    return out


# Four-rank dense decode.


def _partition_tp4(kt, workers, cores=None):
    if kt <= 0:
        raise ValueError("TP4 dense norm requires a positive width")
    groups = (kt + 31) // 32
    if groups > workers:
        raise ValueError(f"TP4 dense norm has {groups} packed tiles for {workers} workers")
    return _partition_dense_slices(kt, workers, cores)


def _reduce4_norm_cb_bytes(np_cnt, wscr_pages, *, post_pre=False, has_res=True):
    streams = 7 if post_pre else 4 + int(has_res)
    return (streams * np_cnt + 5 + wscr_pages) * BF_TILE + (np_cnt + 2) * FP32_TILE


def tp4_dense_decode_l1_bytes(hidden, workers, cores=None, *, post_pre=False):
    """Per-worker L1 span for a chained TP4 decode norm, including its allocator margin."""
    if hidden <= 0 or hidden % TILE:
        raise ValueError("TP4 norm requires a positive tile-aligned width")
    kt = hidden // TILE
    slices = _partition_tp4(kt, workers, cores)
    max_own = max(count for _, count in slices)
    weight_pages = max(1, (max_own * 64 + BF_TILE - 1) // BF_TILE)
    return _reduce4_norm_cb_bytes((kt + 31) // 32, max_own + weight_pages, post_pre=post_pre) + 65536


def pack_dense_norm_weight(device, weight, *, offset: float = 0.0, memory_config=None):
    """Pack a 1D PyTorch RMSNorm gamma vector of length K (multiple of 32) into dense
    [1, 1, 32, NP*32] BF16 TILE layout (NP = ceil((K/32)/32)) matching fast_linear dense_out.

    Logical element [0, 0, r, pt*32 + c] holds bf16(weight[(pt*32 + r)*32 + c] + offset) for
    tile t = pt*32 + r < K/32, and 0.0 in padding rows t >= K/32.
    """
    import torch

    if weight.ndim != 1 or not weight.numel() or weight.numel() % TILE:
        raise ValueError(
            f"pack_dense_norm_weight: expected 1D weight with length % {TILE} == 0, "
            f"got {tuple(weight.shape)}"
        )
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if mc.is_sharded():
        raise ValueError("pack_dense_norm_weight: memory_config must be interleaved")
    kt = int(weight.numel()) // TILE
    np_cnt = (kt + 31) // 32
    eff = (weight.float() + float(offset)).to(torch.bfloat16).reshape(kt, TILE)
    padded = torch.zeros((np_cnt * TILE, TILE), dtype=torch.bfloat16)
    padded[:kt] = eff
    dense = (
        padded.reshape(np_cnt, TILE, TILE)
        .permute(1, 0, 2)
        .reshape(1, 1, TILE, np_cnt * TILE)
        .contiguous()
    )
    return ttnn.as_tensor(
        dense,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )


def _tp4_weight_width(weight, device):
    shape = tuple(weight.shape)
    if (
        weight.device() is not device or weight.dtype != ttnn.bfloat16
        or weight.layout != ttnn.ROW_MAJOR_LAYOUT or weight.memory_config().is_sharded()
        or len(shape) != 4 or shape[:2] != (1, 1) or shape[2] <= 0 or shape[3] != TILE
    ):
        raise ValueError("TP4 norm weight must be interleaved BF16 ROW_MAJOR [1, 1, K/32, 32] on the input device")
    return shape[2]


def _tp4_source(name, prepare):
    if not prepare:
        return _source(name)
    path = KERNELS / name
    return src_mod._inline(path.read_text(), (KERNELS, src_mod.COMMON), set())


def _serialized_tp4(launch):
    """Keep a TP4 descriptor's runtime arguments stable through submission."""
    from functools import wraps
    from threading import Lock

    lock = Lock()

    @wraps(launch)
    def submit(*args, **kwargs):
        with lock:
            return launch(*args, **kwargs)

    return submit


@_serialized_tp4
def reduce4_add_rmsnorm(
    y_all,
    residual,
    weight,
    eps: float,
    *,
    cores: int | None = None,
    memory_config=None,
    dense_in: bool = True,
    dense_x_out: bool = False,
    _prepare=None,
):
    """Fused 4-rank dual-NOC partial reduction, optional residual add, and decode RMSNorm.

    When dense_in=True, expects y_all of shape [1, 1, 32, 4*NP*32] (BF16 TILE, L1 interleaved)
    holding 4 rank-local dense-packed partials from fast_linear(..., dense_out=True) + all_gather.
    When dense_in=False, expects sparse y_all [1, 1, 1, 4*K] (BF16 TILE, L1 interleaved).
    residual may be None, sparse [1, 1, 1, K], or dense-packed [1, 1, 32, NP*32] (auto-detected).
    weight is standard ROW_MAJOR BF16 [1, 1, K/32, 32] in DRAM or L1.
    Returns (x_new, h_norm) in L1_MEMORY_CONFIG, with x_new dense-packed if dense_x_out=True.
    """
    device = y_all.device()
    if y_all.dtype != ttnn.bfloat16 or y_all.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"reduce4_add_rmsnorm: y_all must be BF16 TILE, got {y_all.dtype} {y_all.layout}")
    if y_all.memory_config().buffer_type != ttnn.BufferType.L1 or y_all.memory_config().is_sharded():
        raise ValueError("reduce4_add_rmsnorm: y_all must be L1 interleaved")
    kt = _tp4_weight_width(weight, device)
    K = kt * TILE
    np_cnt = (kt + 31) // 32
    use_dense_in = bool(dense_in)
    use_dense_x_out = bool(dense_x_out)
    want = (1, 1, TILE, 4 * np_cnt * TILE) if use_dense_in else (1, 1, 1, 4 * K)
    if tuple(y_all.shape) != want:
        raise ValueError(f"reduce4_add_rmsnorm: y_all shape {tuple(y_all.shape)} != {want}")

    has_res = residual is not None
    use_dense_x_in = False
    if has_res:
        if residual.device() is not device:
            raise ValueError("reduce4_add_rmsnorm: residual must be on the input device")
        if residual.dtype != ttnn.bfloat16 or residual.layout != ttnn.TILE_LAYOUT:
            raise ValueError("reduce4_add_rmsnorm: residual must be BF16 TILE")
        if residual.memory_config().buffer_type != ttnn.BufferType.L1 or residual.memory_config().is_sharded():
            raise ValueError("reduce4_add_rmsnorm: residual must be L1 interleaved")
        if tuple(residual.shape) == (1, 1, TILE, np_cnt * TILE):
            use_dense_x_in = True
        elif tuple(residual.shape) == (1, 1, 1, K):
            use_dense_x_in = False
        else:
            raise ValueError(
                f"reduce4_add_rmsnorm: residual shape {tuple(residual.shape)} incompatible with K={K}"
            )

    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    if mc.buffer_type != ttnn.BufferType.L1 or mc.is_sharded():
        raise ValueError("reduce4_add_rmsnorm: output memory_config must be L1 interleaved")

    grid = dev_mod.worker_grid(device)
    max_cores = grid.x * grid.y
    slices = _partition_tp4(kt, max_cores, cores)
    max_own = max(cnt for _, cnt in slices)
    w_pages = max(1, (max_own * 64 + BF_TILE - 1) // BF_TILE)
    wscr_pages = (max_own if use_dense_x_out else (2 * max_own)) + w_pages

    l1_need = _reduce4_norm_cb_bytes(np_cnt, wscr_pages, has_res=has_res)
    free = dev_mod.l1_free(device)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"reduce4_add_rmsnorm: L1 need {l1_need} exceeds free L1 {free}")

    nc = len(slices)
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(nc)]
    x_shape = ttnn.Shape([1, 1, TILE, np_cnt * TILE]) if use_dense_x_out else ttnn.Shape([1, 1, 1, K])
    allocate, launch = _prepare or (ttnn.allocate_tensor_on_device, ttnn.generic_op)
    out_x = allocate(x_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
    out_h = allocate(ttnn.Shape([1, 1, 1, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / float(K))
    ya = y_all.buffer_address()
    xa = residual.buffer_address() if has_res else 0
    wa = weight.buffer_address()
    oxa = out_x.buffer_address()
    oha = out_h.buffer_address()

    w_dram = weight.memory_config().buffer_type == ttnn.BufferType.DRAM
    w_acc_args = tuple(ttnn.TensorAccessorArgs(weight).get_compile_time_args())
    key = (
        "reduce4_add_rmsnorm_v1",
        id(device) if _prepare else dev_mod.cache_device_id(device),
        grid.x,
        grid.y,
        K,
        has_res,
        use_dense_in,
        use_dense_x_in,
        use_dense_x_out,
        w_dram,
        w_acc_args,
        tuple(slices),
    )
    prog = None if _prepare else _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 3, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 5, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 6, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, np_cnt),
            _cb(crs, 8, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 9, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 10, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 17, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 18, ttnn.bfloat16, BF_TILE, wscr_pages),
        ]
        if has_res:
            cbs.append(_cb(crs, 2, ttnn.bfloat16, BF_TILE, np_cnt))

        ct_r = [kt, np_cnt, int(has_res), int(use_dense_in), int(use_dense_x_in)]
        ct_w = [kt, np_cnt, int(use_dense_in), int(use_dense_x_out)] + list(w_acc_args)
        ct_c = [np_cnt, int(has_res)]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(coords, slices):
            rd[c.x][c.y] = [ya, xa, t0]
            wr[c.x][c.y] = [ya, wa, oxa, oha, t0, cnt]
            cp[c.x][c.y] = [t0 >> 5, eps_b, inv_k_b]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        unpack[9] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = unpack

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_add_rmsnorm_reader.cpp", _prepare),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_add_rmsnorm_writer.cpp", _prepare),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_add_rmsnorm_compute.cpp", _prepare),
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
        if not _prepare:
            _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        cp = prog.kernels[2].runtime_args
        for c in coords:
            rd[c.x][c.y][0] = ya
            rd[c.x][c.y][1] = xa
            wr[c.x][c.y][0] = ya
            wr[c.x][c.y][1] = wa
            wr[c.x][c.y][2] = oxa
            wr[c.x][c.y][3] = oha
            cp[c.x][c.y][1] = eps_b
            cp[c.x][c.y][2] = inv_k_b

    tensors = [y_all, residual, weight, out_x, out_h] if has_res else [y_all, weight, out_x, out_h]
    launch(tensors, prog)
    return out_x, out_h


@_serialized_tp4
def reduce4_post_pre_rmsnorm(
    y_all,
    residual,
    post_weight_dense,
    post_eps: float,
    pre_weight,
    pre_eps: float,
    *,
    cores: int | None = None,
    memory_config=None,
    dense_x_out: bool = True,
    _prepare=None,
):
    """Fused 4-rank dense partial reduction + post-RMSNorm + residual add + next pre-RMSNorm.

    Collapses reduce4, post-norm+residual, and next pre-norm into one 0-semaphore dual-NOC dispatch:
      s = bf16(y0 + y1 + y2 + y3)
      x_new = bf16(residual + bf16(rms_norm(s, post_weight_dense, post_eps)))
      h_next = bf16(rms_norm(x_new, pre_weight, pre_eps))
    Expects dense-packed y_all [1, 1, 32, 4*NP*32] (L1 BF16 TILE), residual (sparse [1, 1, 1, K] or
    dense [1, 1, 32, NP*32] L1 BF16 TILE), post_weight_dense from pack_dense_norm_weight
    [1, 1, 32, NP*32] (BF16 TILE), and standard ROW_MAJOR pre_weight (..., K/32, 32).
    Returns (x_new, h_next) in L1_MEMORY_CONFIG, with x_new dense-packed if dense_x_out=True.
    """
    device = y_all.device()
    if y_all.dtype != ttnn.bfloat16 or y_all.layout != ttnn.TILE_LAYOUT:
        raise ValueError("reduce4_post_pre_rmsnorm: y_all must be BF16 TILE")
    if y_all.memory_config().buffer_type != ttnn.BufferType.L1 or y_all.memory_config().is_sharded():
        raise ValueError("reduce4_post_pre_rmsnorm: y_all must be L1 interleaved")

    kt = _tp4_weight_width(pre_weight, device)
    K = kt * TILE
    np_cnt = (kt + 31) // 32
    packed_shape = (1, 1, TILE, np_cnt * TILE)
    if (
        post_weight_dense.device() is not device
        or post_weight_dense.dtype != ttnn.bfloat16
        or post_weight_dense.layout != ttnn.TILE_LAYOUT
        or post_weight_dense.memory_config().is_sharded()
        or tuple(post_weight_dense.shape) != packed_shape
    ):
        raise ValueError(f"reduce4_post_pre_rmsnorm: post weight must be BF16 TILE {packed_shape} on the input device")
    want = (1, 1, TILE, 4 * np_cnt * TILE)
    if tuple(y_all.shape) != want:
        raise ValueError(f"reduce4_post_pre_rmsnorm: y_all shape {tuple(y_all.shape)} != {want}")
    if residual is None or residual.device() is not device:
        raise ValueError("reduce4_post_pre_rmsnorm: residual must be on the input device")
    if residual.dtype != ttnn.bfloat16 or residual.layout != ttnn.TILE_LAYOUT:
        raise ValueError("reduce4_post_pre_rmsnorm: residual must be BF16 TILE")
    if residual.memory_config().buffer_type != ttnn.BufferType.L1 or residual.memory_config().is_sharded():
        raise ValueError("reduce4_post_pre_rmsnorm: residual must be L1 interleaved")
    res_shape = tuple(residual.shape)
    if res_shape not in (packed_shape, (1, 1, 1, K)):
        raise ValueError(f"reduce4_post_pre_rmsnorm: residual shape {res_shape} incompatible with K={K}")
    dense_res_in = res_shape == packed_shape
    dense_x_out = bool(dense_x_out)
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    if mc.buffer_type != ttnn.BufferType.L1 or mc.is_sharded():
        raise ValueError("reduce4_post_pre_rmsnorm: output memory_config must be L1 interleaved")

    grid = dev_mod.worker_grid(device)
    slices = _partition_tp4(kt, grid.x * grid.y, cores)
    max_own = max(cnt for _, cnt in slices)
    w_pages = max(1, (max_own * 64 + BF_TILE - 1) // BF_TILE)
    wscr_pages = (max_own if dense_x_out else (2 * max_own)) + w_pages
    l1_need = _reduce4_norm_cb_bytes(np_cnt, wscr_pages, post_pre=True)
    free = dev_mod.l1_free(device)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"reduce4_post_pre_rmsnorm: L1 need {l1_need} exceeds free L1 {free}")

    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(len(slices))]
    x_shape = ttnn.Shape(packed_shape if dense_x_out else (1, 1, 1, K))
    allocate, launch = _prepare or (ttnn.allocate_tensor_on_device, ttnn.generic_op)
    out_x = allocate(x_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
    out_h = allocate(ttnn.Shape([1, 1, 1, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)

    post_eps_b, pre_eps_b = _bits(post_eps), _bits(pre_eps)
    inv_k_b = _bits(1.0 / float(K))
    ya = y_all.buffer_address()
    ra = residual.buffer_address()
    wposta = post_weight_dense.buffer_address()
    wprea = pre_weight.buffer_address()
    oxa = out_x.buffer_address()
    oha = out_h.buffer_address()
    wpost_acc_args = tuple(ttnn.TensorAccessorArgs(post_weight_dense).get_compile_time_args())
    wpre_acc_args = tuple(ttnn.TensorAccessorArgs(pre_weight).get_compile_time_args())
    key = (
        "reduce4_post_pre_rmsnorm",
        id(device) if _prepare else dev_mod.cache_device_id(device),
        grid.x,
        grid.y,
        K,
        dense_res_in,
        dense_x_out,
        wpost_acc_args,
        wpre_acc_args,
        tuple(slices),
    )
    prog = None if _prepare else _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 3, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 5, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 6, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, np_cnt),
            _cb(crs, 8, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 9, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 10, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 18, ttnn.bfloat16, BF_TILE, wscr_pages),
            _cb(crs, 2, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 11, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 12, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 17, ttnn.bfloat16, BF_TILE, 1),
        ]
        ct_r = [kt, np_cnt, int(dense_res_in)]
        ct_w = [kt, np_cnt, int(dense_x_out), *wpost_acc_args, *wpre_acc_args]
        ct_c = [np_cnt]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(coords, slices):
            rd[c.x][c.y] = [ya, ra, t0]
            wr[c.x][c.y] = [ya, wposta, oxa, oha, wprea, t0, cnt]
            cp[c.x][c.y] = [t0 >> 5, post_eps_b, inv_k_b, pre_eps_b]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        unpack[9] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = unpack

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_post_rmsnorm_reader.cpp", _prepare),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_post_rmsnorm_writer.cpp", _prepare),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_post_rmsnorm_compute.cpp", _prepare),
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
        if not _prepare:
            _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        cp = prog.kernels[2].runtime_args
        for c in coords:
            rd[c.x][c.y][0] = ya
            rd[c.x][c.y][1] = ra
            wr[c.x][c.y][0] = ya
            wr[c.x][c.y][1] = wposta
            wr[c.x][c.y][2] = oxa
            wr[c.x][c.y][3] = oha
            wr[c.x][c.y][4] = wprea
            cp[c.x][c.y][1] = post_eps_b
            cp[c.x][c.y][2] = inv_k_b
            cp[c.x][c.y][3] = pre_eps_b

    launch([y_all, residual, post_weight_dense, pre_weight, out_x, out_h], prog)
    return out_x, out_h


def _reduce4_post_pre_fp32_cb_bytes(np_cnt, wscr_pages):
    return (6 * np_cnt + 3 + wscr_pages) * BF_TILE + (2 * np_cnt + 4) * FP32_TILE


def reduce4_post_pre_fp32_l1_bytes(hidden, workers, cores=None, *, dense_x_out: bool = True):
    """Per-worker L1 CB span for reduce4_post_pre_rmsnorm_fp32 (without allocator margin)."""
    if hidden <= 0 or hidden % TILE:
        raise ValueError("reduce4_post_pre_fp32_l1_bytes requires a positive tile-aligned width")
    kt = hidden // TILE
    slices = _partition_tp4(kt, workers, cores)
    max_own = max(cnt for _, cnt in slices)
    w_pages = max(1, (max_own * 64 + BF_TILE - 1) // BF_TILE)
    wscr_pages = (max_own if dense_x_out else (3 * max_own)) + w_pages
    return _reduce4_post_pre_fp32_cb_bytes((kt + 31) // 32, wscr_pages)


@_serialized_tp4
def reduce4_post_pre_rmsnorm_fp32(
    y_all,
    residual,
    post_weight_dense,
    post_eps: float,
    pre_weight,
    pre_eps: float,
    *,
    scalar: float = 1.0,
    cores: int | None = None,
    memory_config=None,
    dense_x_out: bool = True,
    _prepare=None,
):
    """Fused 4-rank dense reduction + post-RMSNorm + FP32 residual + optional FP32 scalar + pre-RMSNorm.

    Computes in one 0-semaphore dual-NoC dispatch, matching stock bh_fast_aux.reduce4 + fast_rmsnorm(OUT_FP32=1):
      s = bf16((y0 + y1) + (y2 + y3))
      x_new = fp32((rms_norm_fp32(s, post_weight_dense, post_eps) + residual_fp32) * scalar)
      h_next = bf16(rms_norm_fp32(x_new, pre_weight, pre_eps))
    """
    device = y_all.device()
    if y_all.dtype != ttnn.bfloat16 or y_all.layout != ttnn.TILE_LAYOUT:
        raise ValueError("reduce4_post_pre_rmsnorm_fp32: y_all must be BF16 TILE")
    if y_all.memory_config().buffer_type != ttnn.BufferType.L1 or y_all.memory_config().is_sharded():
        raise ValueError("reduce4_post_pre_rmsnorm_fp32: y_all must be L1 interleaved")

    kt = _tp4_weight_width(pre_weight, device)
    K = kt * TILE
    np_cnt = (kt + 31) // 32
    packed_shape = (1, 1, TILE, np_cnt * TILE)
    if (
        post_weight_dense.device() is not device
        or post_weight_dense.dtype != ttnn.bfloat16
        or post_weight_dense.layout != ttnn.TILE_LAYOUT
        or post_weight_dense.memory_config().is_sharded()
        or tuple(post_weight_dense.shape) != packed_shape
    ):
        raise ValueError(
            f"reduce4_post_pre_rmsnorm_fp32: post weight must be BF16 TILE {packed_shape} on the input device"
        )
    want = (1, 1, TILE, 4 * np_cnt * TILE)
    if tuple(y_all.shape) != want:
        raise ValueError(f"reduce4_post_pre_rmsnorm_fp32: y_all shape {tuple(y_all.shape)} != {want}")
    if residual is None or residual.device() is not device:
        raise ValueError("reduce4_post_pre_rmsnorm_fp32: residual must be on the input device")
    if residual.dtype != ttnn.float32 or residual.layout != ttnn.TILE_LAYOUT:
        raise ValueError("reduce4_post_pre_rmsnorm_fp32: residual must be FP32 TILE")
    if residual.memory_config().buffer_type != ttnn.BufferType.L1 or residual.memory_config().is_sharded():
        raise ValueError("reduce4_post_pre_rmsnorm_fp32: residual must be L1 interleaved")
    res_shape = tuple(residual.shape)
    if res_shape not in (packed_shape, (1, 1, 1, K)):
        raise ValueError(
            f"reduce4_post_pre_rmsnorm_fp32: residual shape {res_shape} incompatible with K={K}"
        )
    dense_res_in = res_shape == packed_shape
    dense_x_out = bool(dense_x_out)
    sc_f = float(scalar)
    has_scalar = sc_f != 1.0
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    if mc.buffer_type != ttnn.BufferType.L1 or mc.is_sharded():
        raise ValueError("reduce4_post_pre_rmsnorm_fp32: output memory_config must be L1 interleaved")

    grid = dev_mod.worker_grid(device)
    slices = _partition_tp4(kt, grid.x * grid.y, cores)
    max_own = max(cnt for _, cnt in slices)
    w_pages = max(1, (max_own * 64 + BF_TILE - 1) // BF_TILE)
    wscr_pages = (max_own if dense_x_out else (3 * max_own)) + w_pages
    l1_need = _reduce4_post_pre_fp32_cb_bytes(np_cnt, wscr_pages)
    free = dev_mod.l1_free(device)
    if free is not None and l1_need + 65536 > free:
        raise ValueError(f"reduce4_post_pre_rmsnorm_fp32: L1 need {l1_need} exceeds free L1 {free}")

    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(len(slices))]
    x_shape = ttnn.Shape(packed_shape if dense_x_out else (1, 1, 1, K))
    allocate, launch = _prepare or (ttnn.allocate_tensor_on_device, ttnn.generic_op)
    out_x = allocate(x_shape, ttnn.float32, ttnn.TILE_LAYOUT, device, mc)
    out_h = allocate(ttnn.Shape([1, 1, 1, K]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)

    post_eps_b, pre_eps_b = _bits(post_eps), _bits(pre_eps)
    inv_k_b = _bits(1.0 / float(K))
    sc_b = _bits(sc_f)
    ya = y_all.buffer_address()
    ra = residual.buffer_address()
    wposta = post_weight_dense.buffer_address()
    wprea = pre_weight.buffer_address()
    oxa = out_x.buffer_address()
    oha = out_h.buffer_address()
    wpost_acc_args = tuple(ttnn.TensorAccessorArgs(post_weight_dense).get_compile_time_args())
    wpre_acc_args = tuple(ttnn.TensorAccessorArgs(pre_weight).get_compile_time_args())
    key = (
        "reduce4_post_pre_rmsnorm_fp32_v1",
        id(device) if _prepare else dev_mod.cache_device_id(device),
        grid.x,
        grid.y,
        K,
        dense_res_in,
        dense_x_out,
        has_scalar,
        wpost_acc_args,
        wpre_acc_args,
        tuple(slices),
    )
    prog = None if _prepare else _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 2, ttnn.float32, FP32_TILE, np_cnt),
            _cb(crs, 3, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 5, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 6, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, np_cnt),
            _cb(crs, 8, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 9, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 10, ttnn.bfloat16, BF_TILE, np_cnt),
            _cb(crs, 11, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 12, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 16, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 17, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 18, ttnn.bfloat16, BF_TILE, wscr_pages),
        ]
        ct_r = [kt, np_cnt, int(dense_res_in)]
        ct_w = [kt, np_cnt, int(dense_x_out), *wpost_acc_args, *wpre_acc_args]
        ct_c = [np_cnt, int(has_scalar)]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, cnt) in zip(coords, slices):
            rd[c.x][c.y] = [ya, ra, t0]
            wr[c.x][c.y] = [ya, wposta, oxa, oha, wprea, t0, cnt]
            cp[c.x][c.y] = [t0 >> 5, post_eps_b, inv_k_b, pre_eps_b, sc_b]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        unpack = [ttnn.UnpackToDestMode.Default] * 64
        unpack[2] = ttnn.UnpackToDestMode.UnpackToDestFp32
        unpack[9] = ttnn.UnpackToDestMode.UnpackToDestFp32
        unpack[12] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = unpack

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_post_pre_fp32_reader.cpp", _prepare),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_post_pre_fp32_writer.cpp", _prepare),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_tp4_source("reduce4_post_pre_fp32_compute.cpp", _prepare),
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
        if not _prepare:
            _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        cp = prog.kernels[2].runtime_args
        for c in coords:
            rd[c.x][c.y][0] = ya
            rd[c.x][c.y][1] = ra
            wr[c.x][c.y][0] = ya
            wr[c.x][c.y][1] = wposta
            wr[c.x][c.y][2] = oxa
            wr[c.x][c.y][3] = oha
            wr[c.x][c.y][4] = wprea
            cp[c.x][c.y][1] = post_eps_b
            cp[c.x][c.y][2] = inv_k_b
            cp[c.x][c.y][3] = pre_eps_b
            cp[c.x][c.y][4] = sc_b

    launch([y_all, residual, post_weight_dense, pre_weight, out_x, out_h], prog)
    return out_x, out_h
