# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""prep_kv.py: single-dispatch decode attention prep + direct DRAM Q + direct BFP8 paged KV update.

Fuses Q/K head RMSNorm + partial RoPE + direct DRAM Q output + direct BFP8 paged KV cache row
update + optional gate copy into one semaphore-free ttnn.generic_op launch:
- Mode A (kv_src=None): fused qkv_raw [1, 1, 1, (2*heads + 2*kv_heads) * head_dim]
  (`[q | gate | k | v]` when q_then_gate=True, or interleaved `[q0, g0, ... | k | v]`).
- Mode B (kv_src!=None): q_src [1, 1, 1, 2*heads*head_dim] + kv_src [1, 1, 1, 2*kv_heads*head_dim].
"""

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
BFP8_TILE = 1088

_PROGRAMS = {}


def _f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _source(name, defines=()):
    return src_mod.load(KERNELS, name, defines=defines)


def _cb(crs, index, dtype, page_size, pages):
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=crs,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def _acc(*ts):
    out = []
    for t in ts:
        out.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    return out


def _ranges(cs):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cs])


def attn_prep_kv(
    q_src,
    qw,
    kw,
    cos,
    sin,
    cache_k,
    cache_v,
    pos,
    page_table,
    *,
    kv_src=None,
    eps=1e-6,
    heads,
    kv_heads,
    head_dim,
    rotary_dim,
    q_then_gate=True,
    gate_cores=8,
    batch4=True,
    skip_gate=False,
    q_mem=None,
    gate_mem=None,
):
    """Single-dispatch decode attention prep + direct Q output + direct BFP8 paged KV update.

    Returns (q_out [1, 1, heads, head_dim], gate_out [1, 1, 1, heads * head_dim] or None)
    and updates cache_k and cache_v in place at row pos.
    """
    device = q_src.device()
    if head_dim <= 0 or head_dim % TILE:
        raise ValueError(f"attn_prep_kv: head_dim={head_dim} must be a positive multiple of {TILE}")
    if rotary_dim <= 0 or rotary_dim % (2 * TILE) or rotary_dim > head_dim:
        raise ValueError(
            f"attn_prep_kv: rotary_dim={rotary_dim} must be in 64..{head_dim} and divisible by 64"
        )
    if not 1 <= heads <= TILE:
        raise ValueError(f"attn_prep_kv: heads={heads} must be in 1..{TILE}")
    if not 1 <= kv_heads <= TILE:
        raise ValueError(f"attn_prep_kv: kv_heads={kv_heads} must be in 1..{TILE}")

    dt = head_dim // TILE
    rt = rotary_dim // TILE
    kv_in = q_src if kv_src is None else kv_src
    for name, t in (("q_src", q_src), ("kv_src", kv_in), ("qw", qw), ("kw", kw)):
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"attn_prep_kv: {name} must be bfloat16 TILE, got {t.dtype} {t.layout}")
    if int(q_src.shape[-2]) != 1 or int(kv_in.shape[-2]) != 1:
        raise ValueError(
            f"attn_prep_kv: single-token decode requires 1 row, got q_src={tuple(q_src.shape)} kv_src={tuple(kv_in.shape)}"
        )

    blocks, cache_h, bs, cache_d = (int(v) for v in cache_k.shape)
    if cache_h != kv_heads or cache_d != head_dim or bs <= 0 or bs % TILE:
        raise ValueError(
            f"attn_prep_kv: cache_k shape {tuple(cache_k.shape)} incompatible with "
            f"kv_heads={kv_heads}, head_dim={head_dim}, block_size%32==0"
        )
    if tuple(cache_k.shape) != tuple(cache_v.shape):
        raise ValueError(f"attn_prep_kv: cache_k {cache_k.shape} != cache_v {cache_v.shape}")
    if cache_k.dtype != ttnn.bfloat8_b or cache_v.dtype != ttnn.bfloat8_b:
        raise ValueError(
            f"attn_prep_kv: cache_k/cache_v must be bfloat8_b, got {cache_k.dtype}/{cache_v.dtype}"
        )

    if kv_src is None:
        want_q = (2 * heads + 2 * kv_heads) * head_dim
        if int(q_src.shape[-1]) != want_q:
            raise ValueError(f"attn_prep_kv: fused q_src width {q_src.shape[-1]} != {want_q}")
        k_src0 = (2 * heads) * dt
        v_src0 = (2 * heads + kv_heads) * dt
    else:
        want_q = 2 * heads * head_dim
        want_kv = 2 * kv_heads * head_dim
        if int(q_src.shape[-1]) != want_q or int(kv_src.shape[-1]) != want_kv:
            raise ValueError(
                f"attn_prep_kv: expected q_src width {want_q} and kv_src width {want_kv}, "
                f"got {q_src.shape[-1]} and {kv_src.shape[-1]}"
            )
        k_src0 = 0
        v_src0 = kv_heads * dt

    q_per = dt if q_then_gate else 2 * dt
    q_src0 = 0
    g_per = dt if q_then_gate else 2 * dt
    g_src0 = heads * dt if q_then_gate else dt

    grid = device.compute_with_storage_grid_size()
    max_cores = grid.x * grid.y
    base_cores = 1 + 2 * kv_heads
    if base_cores > max_cores:
        raise ValueError(f"attn_prep_kv: need at least {base_cores} cores, grid has {max_cores}")

    n_gate_tiles = heads * dt
    if skip_gate:
        eff_gate_cores = 0
    else:
        if int(gate_cores) <= 0:
            raise ValueError(f"attn_prep_kv: gate_cores={gate_cores} must be >= 1 when skip_gate=False")
        avail_gate = max_cores - base_cores
        if avail_gate <= 0:
            raise ValueError(f"attn_prep_kv: no spare cores for gate copy on {grid.x}x{grid.y} grid")
        eff_gate_cores = min(int(gate_cores), n_gate_tiles, avail_gate)

    if eff_gate_cores > 0:
        q_g, r_g = divmod(n_gate_tiles, eff_gate_cores)
        g_ranges = []
        cur_g = 0
        for gi in range(eff_gate_cores):
            cnt_g = q_g + (1 if gi < r_g else 0)
            g_ranges.append((cur_g, cur_g + cnt_g))
            cur_g += cnt_g
        g_pages = max(b - a for a, b in g_ranges)
    else:
        g_ranges = []
        g_pages = 0

    ncores = base_cores + eff_gate_cores
    cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(ncores)]
    q_c = [cores[0]]
    k_cs = cores[1 : 1 + kv_heads]
    v_cs = cores[1 + kv_heads : 1 + 2 * kv_heads]
    g_cs = cores[1 + 2 * kv_heads :]

    q_mc = q_mem if q_mem is not None else ttnn.DRAM_MEMORY_CONFIG
    g_mc = gate_mem if gate_mem is not None else ttnn.L1_MEMORY_CONFIG
    q_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, heads, head_dim]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        q_mc,
    )
    g_out = (
        None
        if skip_gate
        else ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, heads * head_dim]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            device,
            g_mc,
        )
    )

    pt_bytes = int(page_table.shape[-1]) * 4
    pt_aligned = ((pt_bytes + 63) // 64) * 64

    key = (
        dev_mod.cache_device_id(device),
        heads,
        kv_heads,
        head_dim,
        rotary_dim,
        kv_src is None,
        bool(q_then_gate),
        eff_gate_cores,
        bool(batch4),
        bool(skip_gate),
        blocks,
        bs,
        pt_bytes,
        _f32_bits(eps),
        str(q_src.memory_config()),
        str(kv_in.memory_config()),
        str(qw.memory_config()),
        str(kw.memory_config()),
        str(cos.memory_config()),
        str(sin.memory_config()),
        str(cache_k.memory_config()),
        str(cache_v.memory_config()),
        str(pos.memory_config()),
        str(page_table.memory_config()),
        str(q_mc),
        str(g_mc) if not skip_gate else "",
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        q_rs = _ranges(q_c)
        k_rs = _ranges(k_cs)
        v_rs = _ranges(v_cs)
        g_rs = _ranges(g_cs)
        qk_rs = _ranges(q_c + k_cs)
        kv_rs = _ranges(k_cs + v_cs)

        bf = ttnn.bfloat16
        b8 = ttnn.bfloat8_b
        i32 = ttnn.int32

        cbs = [
            _cb(qk_rs, 0, bf, BF_TILE, dt),
            _cb(qk_rs, 1, bf, BF_TILE, 1),
            _cb(qk_rs, 2, bf, BF_TILE, dt),
            _cb(qk_rs, 3, bf, BF_TILE, rt),
            _cb(qk_rs, 4, bf, BF_TILE, rt),
            _cb(qk_rs, 5, bf, BF_TILE, dt),
            _cb(qk_rs, 6, bf, BF_TILE, 1),
            _cb(qk_rs, 7, bf, BF_TILE, 1),
            _cb(qk_rs, 8, bf, BF_TILE, dt),
            _cb(qk_rs, 9, bf, BF_TILE, dt),
            _cb(qk_rs, 10, bf, BF_TILE, rt // 2),
            _cb(qk_rs, 16, bf, BF_TILE, dt),
            _cb(v_rs, 0, bf, BF_TILE, dt),
            _cb(kv_rs, 11, i32, 64, 1),
            _cb(kv_rs, 12, i32, pt_aligned, 1),
            _cb(kv_rs, 13, b8, BFP8_TILE, dt),
            _cb(kv_rs, 14, i32, 64, 1),
            _cb(kv_rs, 17, b8, BFP8_TILE, dt),
        ]
        if eff_gate_cores > 0:
            cbs.append(_cb(g_rs, 0, bf, BF_TILE, g_pages))

        inv_d = _f32_bits(1.0 / head_dim)
        eps_b = _f32_bits(eps)
        ct_norm = [inv_d, eps_b, dt, rt]
        ckc_norm = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        ckc_v = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
        )

        q_rd, q_wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        q_rd[q_c[0].x][q_c[0].y] = [
            q_src.buffer_address(),
            qw.buffer_address(),
            cos.buffer_address(),
            sin.buffer_address(),
        ]
        q_wr[q_c[0].x][q_c[0].y] = [q_out.buffer_address()]

        k_rd, k_wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, c in enumerate(k_cs):
            k_rd[c.x][c.y] = [
                kv_in.buffer_address(),
                kw.buffer_address(),
                cos.buffer_address(),
                sin.buffer_address(),
                cache_k.buffer_address(),
                pos.buffer_address(),
                page_table.buffer_address(),
                pt_bytes,
                h,
                blocks,
            ]
            k_wr[c.x][c.y] = [cache_k.buffer_address(), h]

        v_rd, v_wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for h, c in enumerate(v_cs):
            v_rd[c.x][c.y] = [
                kv_in.buffer_address(),
                cache_v.buffer_address(),
                pos.buffer_address(),
                page_table.buffer_address(),
                pt_bytes,
                h,
                blocks,
            ]
            v_wr[c.x][c.y] = [cache_v.buffer_address(), h]

        b4_defs = ("PREP_KV_BATCH4 1",) if batch4 else ()
        k_defs = ("PREP_KV_K_BFP8 1",) + b4_defs

        kernels = [
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_q_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=q_rs,
                compile_time_args=[q_per, q_src0, dt, rt, heads] + _acc(q_src, qw, cos, sin),
                runtime_args=q_rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_q_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=q_rs,
                compile_time_args=[dt] + _acc(q_out),
                runtime_args=q_wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_qk_compute.cpp", defines=b4_defs),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=q_rs,
                compile_time_args=ct_norm,
                runtime_args=ttnn.RuntimeArgs(),
                config=ckc_norm,
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_k_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=k_rs,
                compile_time_args=[k_src0, dt, rt, bs, kv_heads]
                + _acc(kv_in, kw, cos, sin, cache_k, pos, page_table),
                runtime_args=k_rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_kv_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=k_rs,
                compile_time_args=[dt] + _acc(cache_k),
                runtime_args=k_wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_qk_compute.cpp", defines=k_defs),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=k_rs,
                compile_time_args=ct_norm,
                runtime_args=ttnn.RuntimeArgs(),
                config=ckc_norm,
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_v_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=v_rs,
                compile_time_args=[v_src0, dt, bs, kv_heads] + _acc(kv_in, cache_v, pos, page_table),
                runtime_args=v_rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_kv_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=v_rs,
                compile_time_args=[dt] + _acc(cache_v),
                runtime_args=v_wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("prep_kv_v_compute.cpp", defines=b4_defs),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=v_rs,
                compile_time_args=[dt],
                runtime_args=ttnn.RuntimeArgs(),
                config=ckc_v,
            ),
        ]
        if eff_gate_cores > 0:
            g_rd = ttnn.RuntimeArgs()
            for c, (a0, a1) in zip(g_cs, g_ranges):
                g_rd[c.x][c.y] = [q_src.buffer_address(), g_out.buffer_address(), a0, a1]
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=_source("prep_kv_gate_mover.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=g_rs,
                    compile_time_args=[g_per, g_src0, g_pages, dt] + _acc(q_src, g_out),
                    runtime_args=g_rd,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            )
        prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
        _PROGRAMS[key] = prog
    else:
        ks = prog.kernels
        q_addr = q_src.buffer_address()
        kv_addr = kv_in.buffer_address()
        qw_addr = qw.buffer_address()
        kw_addr = kw.buffer_address()
        cos_addr = cos.buffer_address()
        sin_addr = sin.buffer_address()
        ck_addr = cache_k.buffer_address()
        cv_addr = cache_v.buffer_address()
        pos_addr = pos.buffer_address()
        pt_addr = page_table.buffer_address()
        qo_addr = q_out.buffer_address()

        r0 = ks[0].runtime_args[q_c[0].x][q_c[0].y]
        r0[0], r0[1], r0[2], r0[3] = q_addr, qw_addr, cos_addr, sin_addr
        ks[1].runtime_args[q_c[0].x][q_c[0].y][0] = qo_addr

        for c in k_cs:
            rk = ks[3].runtime_args[c.x][c.y]
            rk[0], rk[1], rk[2], rk[3], rk[4], rk[5], rk[6] = (
                kv_addr, kw_addr, cos_addr, sin_addr, ck_addr, pos_addr, pt_addr,
            )
            ks[4].runtime_args[c.x][c.y][0] = ck_addr

        for c in v_cs:
            rv = ks[6].runtime_args[c.x][c.y]
            rv[0], rv[1], rv[2], rv[3] = kv_addr, cv_addr, pos_addr, pt_addr
            ks[7].runtime_args[c.x][c.y][0] = cv_addr

        if eff_gate_cores > 0:
            go_addr = g_out.buffer_address()
            for c in g_cs:
                rg = ks[9].runtime_args[c.x][c.y]
                rg[0], rg[1] = q_addr, go_addr

    ios = [q_src]
    if kv_src is not None:
        ios.append(kv_src)
    ios.extend([qw, kw, cos, sin, cache_k, cache_v, pos, page_table, q_out])
    if g_out is not None:
        ios.append(g_out)
    ttnn.generic_op(ios, prog)
    return q_out, g_out
