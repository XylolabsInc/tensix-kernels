# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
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
    if out_dtype is None:
        out_dtype = residual.dtype if has_res else ttnn.bfloat16
    if out_dtype not in (ttnn.bfloat16, ttnn.float32):
        raise ValueError(f"fast_rmsnorm: out_dtype must be bf16 or fp32, got {out_dtype}")
    out_fp32 = out_dtype == ttnn.float32
    out_tb = FP32_TILE if out_fp32 else BF_TILE

    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    if outs is None:
        ys = [
            ttnn.allocate_tensor_on_device(ttnn.Shape(shape), out_dtype, ttnn.TILE_LAYOUT, device, mc)
            for _ in range(nout)
        ]
    else:
        ys = list(outs)
        if len(ys) != nout:
            raise ValueError(f"fast_rmsnorm: outs length {len(ys)} != nout {nout}")

    g = device.compute_with_storage_grid_size()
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
    out_dram = mc.buffer_type == ttnn.BufferType.DRAM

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
    grid = device.compute_with_storage_grid_size()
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
