#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Clean-room 0-semaphore Blackhole auxiliary fused kernels for 4-chip Strata models.

All kernels have semaphores=[] and zero NOC multicast:
  1. softmax_topk_router:   [1,1,R,E] FP32 logits -> (ids_u16 [1,1,R,32], w_bf16 [1,1,R,32]) in L1/DRAM
                            (replaces 13 router ops on Qwen3.8-Flash-Next x 48L = 624 ops eliminated!)
  2. gdn_gates_fused:       (ab_bf16, dt_bias_rm, a_neg_rm) -> (gdec_f32, beta_f32)
                            (replaces 8 GDN gate ops on Qwen3.8-Flash-Next x 36L = 288 ops eliminated!)
  3. kda_fscale_concat:     (conv_3d, f_raw, dt_rm, ea_rm) -> x_kda [1, 1, 4*QL] BF16 TILE
                            (replaces 5 KDA f-scale+concat ops on Ling-3.2/GLM-5.3 x 35L/34L!)
  4. mhc_rms_flat:          hyper_4xh [1,1,4,H] -> flat_n [1,1,1,4*H] BF16 TILE
                            (reuses wave4 fast_rmsnorm_compute + writer; replaces 12 ops x 90 = 1,080 ops on GLM-5.3!)
  5. mhc_collapse:          (pre_row [1,1,1,4], hyper_4xh [1,1,4,H]) -> [1,1,1,H] BF16 TILE (32-core FPU)
  6. mhc_inject:            (hyper_4xh, branch, post, comb_t) -> [1,1,4,H] BF16 TILE (32-core FPU fused!)
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
KERNELS = Path(__file__).resolve().parent / "kernels"

TILE = 32
BF_TILE = 2048
FP32_TILE = 4096

_SRCS: dict[str, str] = {}
_PROGRAMS: dict = {}


def _src(name: str) -> str:
    if name not in _SRCS:
        _SRCS[name] = (KERNELS / name).read_text()
    return _SRCS[name]


def _wave4_src(name: str) -> str:
    k = "w4:" + name
    if k not in _SRCS:
        from common import source as src_mod
        from dense_reader import __file__ as dr_file
        _SRCS[k] = src_mod.load(Path(dr_file).resolve().parent / "kernels", name)
    return _SRCS[k]


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _dev_key(dev) -> int:
    return int(dev.id()) if hasattr(dev, "id") else id(dev)


def _cb(cores, index: int, dtype, page_size: int, pages: int):
    import ttnn
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def softmax_topk_router(logits_f32_tile, *, E: int, top_k: int, real_n: int = 1, memory_config=None):
    """Fused 0-semaphore BRISC Softmax-TopK router: logits [1,1,R,E] FP32 TILE -> (ids_u16, w_bf16) [1,1,real_n,32] RM."""
    import ttnn

    dev = logits_f32_tile.device()
    mc = memory_config if memory_config is not None else (ttnn.L1_MEMORY_CONFIG if real_n == 1 else ttnn.DRAM_MEMORY_CONFIG)
    ids_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, real_n, 32]), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)
    w_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, real_n, 32]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    ncores = 1 if real_n == 1 else min(real_n, g.x * g.y, 64)
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(ncores)]
    base_r, rem_r = divmod(real_n, ncores)
    splits = [(i * base_r + min(i, rem_r), base_r + (1 if i < rem_r else 0)) for i in range(ncores)]

    key = (
        "bh_softmax_topk",
        _dev_key(dev),
        int(E),
        int(top_k),
        int(real_n),
        int(ncores),
        str(logits_f32_tile.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    la, ia, wa = logits_f32_tile.buffer_address(), ids_out.buffer_address(), w_out.buffer_address()
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [_cb(crs, 0, ttnn.float32, FP32_TILE, 2)]
        ct = [int(E), int(top_k)]
        for t in (logits_f32_tile, ids_out, w_out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for c, (r0, rc) in zip(coords, splits):
            ra[c.x][c.y] = [la, ia, wa, r0, rc]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_softmax_topk.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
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
        for c, (r0, rc) in zip(coords, splits):
            r = ra[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4] = la, ia, wa, r0, rc

    ttnn.generic_op([logits_f32_tile, ids_out, w_out], prog)
    return ids_out, w_out


def gdn_gates_fused(ab_bf16_tile, dt_bias_f32_rm, a_neg_f32_rm, *, nv: int):
    """Fused 0-semaphore 1-core BRISC GDN gates: (ab [1,1,1,64], dt_rm, an_rm) -> (gdec [1,1,1,32], beta [1,1,1,32]) FP32 TILE."""
    import ttnn

    dev = ab_bf16_tile.device()
    mc = ttnn.DRAM_MEMORY_CONFIG
    gdec_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    beta_out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)

    key = (
        "bh_gdn_gates",
        _dev_key(dev),
        int(nv),
        str(ab_bf16_tile.memory_config()),
        str(dt_bias_f32_rm.memory_config()),
        str(a_neg_f32_rm.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    rt = [
        ab_bf16_tile.buffer_address(),
        dt_bias_f32_rm.buffer_address(),
        a_neg_f32_rm.buffer_address(),
        gdec_out.buffer_address(),
        beta_out.buffer_address(),
    ]
    if prog is None:
        c0 = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
        cbs = [_cb(crs, 0, ttnn.float32, FP32_TILE, 3)]
        ct = [int(nv)]
        for t in (ab_bf16_tile, dt_bias_f32_rm, a_neg_f32_rm, gdec_out, beta_out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        ra[0][0] = rt
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gdn_gates.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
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
        prog.kernels[0].runtime_args[0][0] = rt

    ttnn.generic_op([ab_bf16_tile, dt_bias_f32_rm, a_neg_f32_rm, gdec_out, beta_out], prog)
    return gdec_out, beta_out


def kda_fscale_concat(conv_3d, f_raw, dt_rm, ea_rm, *, ql: int, cores: int = 32):
    """Fused 0-semaphore multicore KDA f-scale + concat: (conv [1,1,3*ql], f_raw [1,1,1,ql], dt_rm, ea_rm) -> x_kda [1,1,4*ql] BF16 TILE."""
    import ttnn

    dev = conv_3d.device()
    qt = ql // TILE
    tot_t = 4 * qt
    mc = ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4 * ql]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    nc = max(1, min(int(cores), tot_t, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    base, rem = divmod(tot_t, nc)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]

    key = (
        "bh_kda_fscale_concat",
        _dev_key(dev),
        int(qt),
        int(nc),
        str(conv_3d.memory_config()),
        str(f_raw.memory_config()),
        str(dt_rm.memory_config()),
        str(ea_rm.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    addrs = [
        conv_3d.buffer_address(),
        f_raw.buffer_address(),
        dt_rm.buffer_address(),
        ea_rm.buffer_address(),
        out.buffer_address(),
    ]
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [_cb(crs, 0, ttnn.bfloat16, BF_TILE, 2)]
        ct = [int(qt)]
        for t in (conv_3d, f_raw, dt_rm, ea_rm, out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ra = ttnn.RuntimeArgs()
        for c, (t0, nt) in zip(coords, splits):
            ra[c.x][c.y] = addrs + [t0, nt]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_kda_fscale_concat.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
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
        for c, (t0, nt) in zip(coords, splits):
            r = ra[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4], r[5], r[6] = addrs[0], addrs[1], addrs[2], addrs[3], addrs[4], t0, nt

    ttnn.generic_op([conv_3d, f_raw, dt_rm, ea_rm, out], prog)
    return out


def mhc_rms_flat(hyper_4xh, eps: float, *, hc: int = 4, cores: int = 32, memory_config=None):
    """Fused 0-semaphore multicore 4-stream RMSNorm + Flatten: [1,1,4,H] -> [1,1,1,4*H] BF16 TILE.

    Reuses wave4 fast_rmsnorm_compute.cpp + fast_rmsnorm_writer.cpp verbatim (FP32 FPU sum-of-squares + SFPU rsqrt).
    """
    import ttnn

    dev = hyper_4xh.device()
    h_dim = int(hyper_4xh.shape[-1])
    kt_h = h_dim // TILE
    kt_flat = hc * kt_h
    np_tiles = math.ceil(kt_flat / TILE)
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, hc * h_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    nc = max(1, min(int(cores), kt_flat, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    base, rem = divmod(kt_flat, nc)
    max_own = base + (1 if rem else 0)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]

    eps_b = _bits(eps)
    inv_k_b = _bits(1.0 / (hc * h_dim))
    one_b = _bits(1.0)
    x_addr, y_addr = hyper_4xh.buffer_address(), y.buffer_address()

    key = (
        "bh_mhc_rms_flat",
        _dev_key(dev),
        int(kt_h),
        int(hc),
        int(nc),
        str(hyper_4xh.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        scr_bytes = kt_h * (2 * hc * 32)
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, np_tiles),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, max_own),
            _cb(crs, 3, ttnn.uint8, scr_bytes, 1),
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),
            _cb(crs, 5, ttnn.float32, FP32_TILE, np_tiles),
            _cb(crs, 6, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 7, ttnn.float32, FP32_TILE, 1),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, max_own),
        ]
        ct_r = [int(kt_h), int(hc), int(np_tiles)] + list(ttnn.TensorAccessorArgs(hyper_4xh).get_compile_time_args())
        ct_w = list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
        ct_c = [int(np_tiles), 0, 0, 0, 0]  # NP, HAS_W=0, HAS_RES=0, HAS_SCALAR=0, OUT_FP32=0

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, n_own) in zip(coords, splits):
            rd[c.x][c.y] = [x_addr, t0, n_own]
            wr[c.x][c.y] = [y_addr, t0, n_own]
            cp[c.x][c.y] = [n_own, eps_b, inv_k_b, one_b]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_rms_flat_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_wave4_src("fast_rmsnorm_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_wave4_src("fast_rmsnorm_compute.cpp"),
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
        for c, (t0, n_own) in zip(coords, splits):
            r = rd[c.x][c.y]
            r[0], r[1], r[2] = x_addr, t0, n_own
            w = wr[c.x][c.y]
            w[0], w[1], w[2] = y_addr, t0, n_own
            k = cp[c.x][c.y]
            k[0], k[1], k[2], k[3] = n_own, eps_b, inv_k_b, one_b

    ttnn.generic_op([hyper_4xh, y], prog)
    return y


def _mhc_mix_op(a_tile, hyper_4xh, *, post_tile=None, branch_1xh=None, out_rows: int = 1, cores: int = 32, memory_config=None):
    import ttnn

    dev = hyper_4xh.device()
    has_branch = (post_tile is not None and branch_1xh is not None)
    h_dim = int(hyper_4xh.shape[-1])
    kt = h_dim // TILE
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, out_rows, h_dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)

    g = dev.compute_with_storage_grid_size()
    nc = max(1, min(int(cores), kt, g.x * g.y))
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(nc)]
    base, rem = divmod(kt, nc)
    splits = [(i * base + min(i, rem), base + (1 if i < rem else 0)) for i in range(nc)]

    p_t = post_tile if has_branch else a_tile
    b_t = branch_1xh if has_branch else hyper_4xh
    a_addr, h_addr = a_tile.buffer_address(), hyper_4xh.buffer_address()
    p_addr, b_addr = p_t.buffer_address(), b_t.buffer_address()
    o_addr = out.buffer_address()

    key = (
        "bh_mhc_mix",
        _dev_key(dev),
        int(has_branch),
        int(kt),
        int(nc),
        str(a_tile.memory_config()),
        str(hyper_4xh.memory_config()),
        str(p_t.memory_config()),
        str(b_t.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        na = 2 if has_branch else 1
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, na),
            _cb(crs, 1, ttnn.bfloat16, BF_TILE, 2 * na),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, 2),
        ]
        ct_r = [int(has_branch)]
        for t in (a_tile, hyper_4xh, p_t, b_t):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        ct_c = [int(has_branch)]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for c, (t0, n_own) in zip(coords, splits):
            rd[c.x][c.y] = [a_addr, h_addr, p_addr, b_addr, t0, n_own]
            wr[c.x][c.y] = [o_addr, t0, n_own]
            cp[c.x][c.y] = [n_own]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_mix_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_mix_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_mix_compute.cpp"),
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
        for c, (t0, n_own) in zip(coords, splits):
            r = rd[c.x][c.y]
            r[0], r[1], r[2], r[3], r[4], r[5] = a_addr, h_addr, p_addr, b_addr, t0, n_own
            w = wr[c.x][c.y]
            w[0], w[1], w[2] = o_addr, t0, n_own
            cp[c.x][c.y][0] = n_own

    ios = [a_tile, hyper_4xh, post_tile, branch_1xh, out] if has_branch else [a_tile, hyper_4xh, out]
    ttnn.generic_op(ios, prog)
    return out


def mhc_collapse(pre_row, hyper_4xh, *, cores: int = 32, memory_config=None):
    """32-core 0-semaphore FPU collapse: pre_row [1,1,1,4] @ hyper_4xh [1,1,4,H] -> [1,1,1,H] BF16 TILE."""
    return _mhc_mix_op(pre_row, hyper_4xh, out_rows=1, cores=cores, memory_config=memory_config)


def mhc_inject(hyper_4xh, branch_1xh, post_col, comb_t, *, cores: int = 32, memory_config=None):
    """32-core 0-semaphore FPU fused inject: comb_t @ hyper_4xh + post_col @ branch_1xh -> [1,1,4,H] BF16 TILE."""
    return _mhc_mix_op(
        comb_t, hyper_4xh, post_tile=post_col, branch_1xh=branch_1xh,
        out_rows=int(hyper_4xh.shape[-2]), cores=cores, memory_config=memory_config,
    )


def mhc_proj_sinkhorn(hyper_4xh, fn_t, params_rm, *, iters: int = 20, rms_eps: float = 1e-5, hc: int = 4):
    """Algebraic 2-kernel 0-semaphore MHC collapse:
      1) 16-core FPU bh_mhc_proj_partial: computes partial (hyper @ W_fn^T) and partial sum(hyper^2)
      2) 1-core BRISC bh_sinkhorn_reduce_4x4: reduces 16 partials, scales by inv_rms, runs Q3.29 Sinkhorn (20 iters)
    Returns (pre_row [1,1,1,4], post_bf [1,1,4,1], comb_t [1,1,4,4]) BF16 TILE.
    """
    import struct
    import ttnn

    dev = hyper_4xh.device()
    H = int(hyper_4xh.shape[-1])
    kt_h = H // TILE
    assert hc == 4 and kt_h % 16 == 0 and (kt_h // 16) * hc == 32, f"mhc_proj_sinkhorn requires H=4096/hc=4, got H={H}"
    n_cores = 16
    k_per = kt_h // n_cores  # 8
    n_tiles = hc * k_per     # 32

    part_buf = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n_cores, 32]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG,
    )
    w_dt = fn_t.dtype
    w_tb = 1088 if w_dt == ttnn.bfloat8_b else BF_TILE

    grid = dev.compute_with_storage_grid_size()
    coords = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(n_cores)]
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])

    h_addr = hyper_4xh.buffer_address()
    w_addr = fn_t.buffer_address()
    o_addr = part_buf.buffer_address()

    key1 = (
        "bh_mhc_proj_partial", _dev_key(dev), kt_h, hc, w_tb,
        str(hyper_4xh.memory_config()), str(fn_t.memory_config()), str(part_buf.memory_config()),
    )
    prog1 = _PROGRAMS.get(key1)
    if prog1 is None:
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, 8),     # cb_h
            _cb(crs, 1, w_dt, w_tb, 8),                 # cb_w
            _cb(crs, 2, ttnn.bfloat16, BF_TILE, 1),     # cb_hpack
            _cb(crs, 3, ttnn.bfloat16, BF_TILE, 1),     # cb_one
            _cb(crs, 4, ttnn.bfloat16, BF_TILE, 1),     # cb_scr (2 KB = 1 BF16 tile)
            _cb(crs, 5, ttnn.float32, FP32_TILE, 1),    # cb_sq
            _cb(crs, 6, ttnn.float32, FP32_TILE, 1),    # cb_rsum
            _cb(crs, 16, ttnn.float32, FP32_TILE, 1),   # cb_proj
            _cb(crs, 17, ttnn.float32, FP32_TILE, 1),   # cb_ssq
            _cb(crs, 18, ttnn.float32, 128, 1),         # cb_out
        ]
        ct_r = (
            [kt_h, hc, k_per, w_tb]
            + list(ttnn.TensorAccessorArgs(hyper_4xh).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(fn_t).get_compile_time_args())
        )
        ct_w = list(ttnn.TensorAccessorArgs(part_buf).get_compile_time_args())
        ct_c = [n_tiles]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for ci, c in enumerate(coords):
            rd[c.x][c.y] = [h_addr, w_addr, ci * k_per]
            wr[c.x][c.y] = [o_addr, ci]
            cp[c.x][c.y] = []
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        prog1 = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_proj_partial_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_r, runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_proj_partial_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_w, runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_mhc_proj_partial_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=ct_c, runtime_args=cp,
                    config=ccfg,
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key1] = prog1
    else:
        rd = prog1.kernels[0].runtime_args
        wr = prog1.kernels[1].runtime_args
        for ci, c in enumerate(coords):
            r = rd[c.x][c.y]
            r[0], r[1], r[2] = h_addr, w_addr, ci * k_per
            wr[c.x][c.y][0] = o_addr

    ttnn.generic_op([hyper_4xh, fn_t, part_buf], prog1)

    # Kernel 2: 1-core reduce + inv_rms + Q3.29 Sinkhorn
    pre_row = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 4]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    post_bf = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
    comb_t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 4, 4]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)

    c0 = ttnn.CoreCoord(0, 0)
    crs0 = ttnn.CoreRangeSet([ttnn.CoreRange(c0, c0)])
    inv_n_bits = struct.unpack("<I", struct.pack("<f", 1.0 / float(hc * H)))[0]
    eps_bits = struct.unpack("<I", struct.pack("<f", float(rms_eps)))[0]

    key2 = (
        "bh_sinkhorn_reduce_4x4", _dev_key(dev), n_cores, int(iters),
        str(part_buf.memory_config()), str(params_rm.memory_config()),
    )
    prog2 = _PROGRAMS.get(key2)
    ra2 = [
        part_buf.buffer_address(), params_rm.buffer_address(),
        pre_row.buffer_address(), post_bf.buffer_address(), comb_t.buffer_address(),
        inv_n_bits, eps_bits,
    ]
    if prog2 is None:
        ct2 = (
            [n_cores, int(iters)]
            + list(ttnn.TensorAccessorArgs(part_buf).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(params_rm).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(pre_row).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(post_bf).get_compile_time_args())
            + list(ttnn.TensorAccessorArgs(comb_t).get_compile_time_args())
        )
        rt2 = ttnn.RuntimeArgs()
        rt2[0][0] = ra2
        prog2 = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_sinkhorn_reduce_4x4.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs0, compile_time_args=ct2, runtime_args=rt2,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=[_cb(crs0, 0, ttnn.float32, FP32_TILE, 3)],
        )
        _PROGRAMS[key2] = prog2
    else:
        r2 = prog2.kernels[0].runtime_args[0][0]
        for idx, val in enumerate(ra2):
            r2[idx] = val

    ttnn.generic_op([part_buf, params_rm, pre_row, post_bf, comb_t], prog2)
    ttnn.deallocate(part_buf)
    return pre_row, post_bf, comb_t


def gdn_gates_fused_sfpu(ab_tile, dt_bias_tile, a_neg_tile, *, out_mem=None):
    """1-core 0-semaphore hardware SFPU GDN gates:
      gdec = a_neg * softplus(a + dt_bias), beta = sigmoid(b) -> (gdec [1,1,1,32], beta [1,1,1,32]) FP32 TILE.
    """
    import ttnn
    dev = ab_tile.device()
    mc = out_mem or ttnn.DRAM_MEMORY_CONFIG
    gdec = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)
    beta = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, 32]), ttnn.float32, ttnn.TILE_LAYOUT, dev, mc)

    key = (
        "bh_gdn_gates_sfpu",
        id(dev),
        str(ab_tile.memory_config()),
        str(dt_bias_tile.memory_config()),
        str(a_neg_tile.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        core = ttnn.CoreCoord(0, 0)
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, 2048, 1),
            _cb(crs, 1, ttnn.bfloat16, 2048, 1),
            _cb(crs, 2, ttnn.float32, 4096, 1),
            _cb(crs, 3, ttnn.float32, 4096, 1),
            _cb(crs, 16, ttnn.float32, 4096, 1),
            _cb(crs, 17, ttnn.float32, 4096, 1),
        ]
        ct_r = []
        for t in (ab_tile, dt_bias_tile, a_neg_tile):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = []
        for t in (gdec, beta):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rd_rt = ttnn.RuntimeArgs(); rd_rt[0][0] = [0, 0, 0]
        wr_rt = ttnn.RuntimeArgs(); wr_rt[0][0] = [0, 0]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gdn_gates_sfpu_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd_rt,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gdn_gates_sfpu_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=[],
                    runtime_args=ttnn.RuntimeArgs(),
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.HiFi4,
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=True,
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_src("bh_gdn_gates_sfpu_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr_rt,
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog

    prog.kernels[0].runtime_args[0][0][0] = ab_tile.buffer_address()
    prog.kernels[0].runtime_args[0][0][1] = dt_bias_tile.buffer_address()
    prog.kernels[0].runtime_args[0][0][2] = a_neg_tile.buffer_address()
    prog.kernels[2].runtime_args[0][0][0] = gdec.buffer_address()
    prog.kernels[2].runtime_args[0][0][1] = beta.buffer_address()
    ttnn.generic_op([ab_tile, dt_bias_tile, a_neg_tile, gdec, beta], prog)
    return gdec, beta
