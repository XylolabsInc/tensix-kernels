# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""mhc4.py: 4-stream manifold Hyper-Connections decode kernels for Tenstorrent Tensix devices via ttnn.generic_op.

Implements single-token (S = 1) 4-stream (C = 4) manifold Hyper-Connections over hyper [1, 1, 4, H] BF16 TILE:
- pack_w_down_splitk / pack_w_up_grouped: tile-preserving DRAM WIDTH_SHARDED packers (bfloat4_b, bfloat8_b, bfloat16)
- mhc_pre: 4-stream RMSNorm * gamma with dynamic rectangular KA <= 4 grid and overlapped x * gamma
- mhc_inject_pre: fused hyper + inject_col @ branch_out followed by 4-stream RMSNorm * gamma_next
- mhc_down_mid: Split-K down projection -> SiLU(d[:lowrank] / 4) and optional (2 * sigmoid(d[lowrank:lowrank+4] / 4))^T
- mhc_up_combine: grouped up projection -> 0.25 * sum_s sigmoid(up[s]) * normed[s]
- mhc_down_up: single-dispatch fused mhc_down_mid + mhc_up_combine with no external act_lr tensor
"""

import struct
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev
from common import source as src
from common.device import (
    TILE,
    bank_grid,
    cache_device_id,
    is_dram_sharded,
    place,
    read_vcs,
    resolve_banks,
)

KERNELS = Path(__file__).resolve().parent / "kernels"
TB_BF16 = 2048
FB = 4096
L1_MARGIN = 32 * 1024
CB_SLOTS = 64
HC_COUNT = 4

_PROGRAMS = {}
_PRE_CONSTS = {}


def _tile_bytes_map():
    return {ttnn.bfloat4_b: 576, ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}


def _fidelity_for_dtype(dtype):
    if dtype == ttnn.bfloat4_b:
        return ttnn.MathFidelity.LoFi
    if dtype == ttnn.bfloat8_b:
        return ttnn.MathFidelity.HiFi2
    if dtype == ttnn.bfloat16:
        return ttnn.MathFidelity.HiFi4
    raise ValueError(f"mhc: unsupported weight dtype {dtype}")


def _max_fidelity(a, b):
    order = {
        ttnn.MathFidelity.LoFi: 0,
        ttnn.MathFidelity.HiFi2: 1,
        ttnn.MathFidelity.HiFi3: 2,
        ttnn.MathFidelity.HiFi4: 3,
    }
    return a if order[a] >= order[b] else b


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _split(total, parts):
    q, r = divmod(total, parts)
    out, s = [], 0
    for i in range(parts):
        c = q + (1 if i < r else 0)
        out.append((s, c))
        s += c
    return out


def _pick_sbw(nt):
    for w in (4, 3, 2, 1):
        if nt % w == 0:
            return w
    return 1


def _mcast_rect(device, a, b, noc):
    pa, pb = device.worker_core_from_logical_core(a), device.worker_core_from_logical_core(b)
    lo = (min(pa.x, pb.x), min(pa.y, pb.y))
    hi = (max(pa.x, pb.x), max(pa.y, pb.y))
    return (lo[0], lo[1], hi[0], hi[1]) if noc == 0 else (hi[0], hi[1], lo[0], lo[1])


def _pick_pre_grid(device, wt):
    """Largest rectangular sub-grid G = gx * gy <= min(wt, grid.x * grid.y, 32) dividing wt, preferring KA <= 4."""
    g = device.compute_with_storage_grid_size()
    cap = min(wt, g.x * g.y, 32)
    cands = []
    for gx in range(1, min(g.x, cap) + 1):
        for gy in range(1, min(g.y, cap // gx) + 1):
            G = gx * gy
            if wt % G == 0:
                ka = wt // G
                cands.append((ka <= 4, G, -abs(gx - gy), gx, gy))
    if not cands:
        return 1, 1
    best = max(cands)
    return best[3], best[4]


def _pre_consts(device, G, H):
    """Cached 2-tile FP32 reduction constants: tile 0 col 0 = 1.0, tile 1 rows 0..G-1 col 0 = 1 / H."""
    key = (cache_device_id(device), G, H)
    if key not in _PRE_CONSTS:
        c = torch.zeros(2, TILE, TILE, dtype=torch.float32)
        c[0, :, 0] = 1.0
        c[1, :G, 0] = 1.0 / float(H)
        _PRE_CONSTS[key] = ttnn.from_torch(
            c.reshape(1, 1, 2 * TILE, TILE),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _PRE_CONSTS[key]


def _check_bf16_tile(op, name, t, shape=None):
    if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{op}: {name} must be bfloat16 TILE, got {t.dtype} {t.layout}")
    if t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"{op}: {name} must be interleaved")
    s = tuple(int(v) for v in t.shape)
    if shape is not None and s != shape:
        raise ValueError(f"{op}: {name} shape {s}, expected {shape}")
    return s


# --- Weight packers (zero cross-tile re-quantization) -----------------------------------------------------------------


def _pack_w_down_tiles(w_down_t, banks, cores_per_bank):
    """Pure-host tile rearrangement for pack_w_down_splitk: [4 * H, NT * 32] -> [1, 1, T_bank * 32, banks * 32]."""
    if w_down_t.ndim != 2:
        raise ValueError(
            f"pack_w_down_splitk: expected 2D [4*H, NT*32], got {tuple(w_down_t.shape)}"
        )
    rows, cols = int(w_down_t.shape[0]), int(w_down_t.shape[1])
    if rows <= 0 or rows % (HC_COUNT * TILE) or cols <= 0 or cols % TILE:
        raise ValueError(
            f"pack_w_down_splitk: shape {(rows, cols)} must have rows % {HC_COUNT * TILE} == 0 and cols % 32 == 0"
        )
    if cores_per_bank < 1:
        raise ValueError(f"pack_w_down_splitk: cores_per_bank={cores_per_bank} must be >= 1")
    wt = rows // (HC_COUNT * TILE)
    nt = cols // TILE
    sbw = _pick_sbw(nt)
    ns = nt // sbw

    # [4, WT, 32, NT, 32] -> [4, WT, NT, 32, 32]
    tiles = w_down_t.reshape(HC_COUNT, wt, TILE, nt, TILE).permute(0, 1, 3, 2, 4).contiguous()

    bank_splits = _split(wt, banks)
    max_nj_b = max(nj for _, nj in bank_splits)
    t_bank = 4 * max_nj_b * nt
    packed = torch.zeros(t_bank, banks, TILE, TILE, dtype=w_down_t.dtype)

    for b, (j0_b, nj_b) in enumerate(bank_splits):
        core_splits = _split(nj_b, cores_per_bank)
        dst_idx = 0
        for c_j0, nj_c in core_splits:
            if nj_c == 0:
                continue
            # Interleave K-tiles by stream u = j_loc * 4 + s: [nj_c, 4, NT, 32, 32] -> [nk, NS, SBW, 32, 32]
            sub = tiles[:, j0_b + c_j0 : j0_b + c_j0 + nj_c]  # [4, nj_c, NT, 32, 32]
            sub = sub.permute(1, 0, 2, 3, 4).reshape(4 * nj_c, ns, sbw, TILE, TILE)
            sub = sub.permute(1, 0, 2, 3, 4).reshape(-1, TILE, TILE)  # [NS * nk * SBW, 32, 32]
            packed[dst_idx : dst_idx + sub.shape[0], b] = sub
            dst_idx += sub.shape[0]

    out = packed.permute(0, 2, 1, 3).contiguous().reshape(1, 1, t_bank * TILE, banks * TILE)
    return out, t_bank


def _pack_w_up_tiles(w_up_t, banks):
    """Pure-host tile rearrangement for pack_w_up_grouped: [lowrank, 4 * H] -> [1, 1, T_bank * 32, banks * 32]."""
    if w_up_t.ndim != 2:
        raise ValueError(
            f"pack_w_up_grouped: expected 2D [lowrank, 4*H], got {tuple(w_up_t.shape)}"
        )
    rows, cols = int(w_up_t.shape[0]), int(w_up_t.shape[1])
    if rows <= 0 or rows % TILE or cols <= 0 or cols % (HC_COUNT * TILE):
        raise ValueError(
            f"pack_w_up_grouped: shape {(rows, cols)} must have rows % 32 == 0 and cols % {HC_COUNT * TILE} == 0"
        )
    lr_t = rows // TILE
    wt = cols // (HC_COUNT * TILE)

    # [LR_T, 32, 4, WT, 32] -> [WT, 4, LR_T, 32, 32]
    tiles = w_up_t.reshape(lr_t, TILE, HC_COUNT, wt, TILE).permute(3, 2, 0, 1, 4).contiguous()

    bank_splits = _split(wt, banks)
    max_nj_b = max(nj for _, nj in bank_splits)
    t_bank = max_nj_b * HC_COUNT * lr_t
    packed = torch.zeros(t_bank, banks, TILE, TILE, dtype=w_up_t.dtype)

    for b, (j0_b, nj_b) in enumerate(bank_splits):
        if nj_b == 0:
            continue
        sub = tiles[j0_b : j0_b + nj_b].reshape(nj_b * HC_COUNT * lr_t, TILE, TILE)
        packed[: sub.shape[0], b] = sub

    out = packed.permute(0, 2, 1, 3).contiguous().reshape(1, 1, t_bank * TILE, banks * TILE)
    return out, t_bank


def pack_w_down_splitk(device, w_down_t, dtype, *, banks=None, cores_per_bank=2, max_banks=None):
    """Pack w_down_t [4 * H, NT * 32] into a DRAM WIDTH_SHARDED TILE tensor preserving every 32x32 tile verbatim."""
    if dtype not in _tile_bytes_map():
        raise ValueError(f"pack_w_down_splitk: unsupported dtype {dtype}")
    banks = resolve_banks(device, banks, max_banks)
    packed, t_bank = _pack_w_down_tiles(w_down_t.float(), banks, cores_per_bank)
    spec = ttnn.ShardSpec(bank_grid(banks), (t_bank * TILE, TILE), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    host = ttnn.from_torch(packed, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_device(host, device=device, memory_config=mc)


def pack_w_up_grouped(device, w_up_t, dtype, *, banks=None, max_banks=None):
    """Pack w_up_t [lowrank, 4 * H] into a DRAM WIDTH_SHARDED TILE tensor preserving every 32x32 tile verbatim."""
    if dtype not in _tile_bytes_map():
        raise ValueError(f"pack_w_up_grouped: unsupported dtype {dtype}")
    banks = resolve_banks(device, banks, max_banks)
    packed, t_bank = _pack_w_up_tiles(w_up_t.float(), banks)
    spec = ttnn.ShardSpec(bank_grid(banks), (t_bank * TILE, TILE), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    host = ttnn.from_torch(packed, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_device(host, device=device, memory_config=mc)


# --- mhc_pre & mhc_inject_pre -----------------------------------------------------------------------------------------


def _run_pre(
    hyper, gamma, *, branch_out=None, inject_col=None, eps=1e-6, out_mem=None, hyper_mem=None
):
    inject = branch_out is not None
    op = "mhc_inject_pre" if inject else "mhc_pre"
    hs = _check_bf16_tile(op, "hyper", hyper)
    if len(hs) != 4 or hs[0] != 1 or hs[1] != 1 or hs[2] != HC_COUNT or hs[3] <= 0 or hs[3] % TILE:
        raise ValueError(f"{op}: hyper must be [1, 1, 4, H] with H % 32 == 0, got {hs}")
    H = hs[3]
    wt = H // TILE
    _check_bf16_tile(op, "gamma", gamma, (1, 1, HC_COUNT, H))
    if inject:
        if inject_col is None:
            raise ValueError(f"{op}: inject_col is required")
        _check_bf16_tile(op, "branch_out", branch_out, (1, 1, 1, H))
        _check_bf16_tile(op, "inject_col", inject_col, (1, 1, HC_COUNT, 1))

    device = hyper.device()
    gx, gy = _pick_pre_grid(device, wt)
    G = gx * gy
    ka = wt // G
    nsq = (ka + 3) // 4

    out_mc = out_mem or ttnn.L1_MEMORY_CONFIG
    hyp_mc = hyper_mem or ttnn.DRAM_MEMORY_CONFIG

    # Check L1 CB budget
    l1 = (
        ka * TB_BF16  # cb_h
        + (ka + 1) * TB_BF16 * int(inject)  # cb_b, cb_inj
        + ka * TB_BF16  # cb_gamma
        + 2 * FB  # cb_const
        + ka * TB_BF16 * int(inject)  # cb_hnew
        + nsq * FB  # cb_sq
        + FB  # cb_psum
        + FB  # cb_gath
        + ka * FB  # cb_rn
        + FB  # cb_inv
        + FB  # cb_gscr
        + ka * TB_BF16  # cb_out
        + ka * TB_BF16 * int(inject)  # cb_hdram
    )
    free = dev.l1_free(device)
    if free is not None and l1 > free - L1_MARGIN:
        raise ValueError(f"{op}: circular buffers ({l1} B) exceed free L1 ({free} B)")

    consts = _pre_consts(device, G, H)
    normed = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, HC_COUNT, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, out_mc
    )
    h_out = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, HC_COUNT, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, hyp_mc
        )
        if inject
        else None
    )

    b_t = branch_out if inject else hyper
    inj_t = inject_col if inject else hyper
    ho_t = h_out if inject else normed
    eps_bits = _f32_bits(eps)

    key = (
        op,
        cache_device_id(device),
        H,
        gx,
        gy,
        eps_bits,
        str(hyper.memory_config()),
        str(gamma.memory_config()),
        str(b_t.memory_config()) if inject else "",
        str(inj_t.memory_config()) if inject else "",
        str(out_mc),
        str(hyp_mc) if inject else "",
    )
    cores = [ttnn.CoreCoord(cx, cy) for cy in range(gy) for cx in range(gx)]
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet(
            [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))]
        )

        def cb(idx, dt, page, pages):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)
                ],
            )

        bf, f32 = ttnn.bfloat16, ttnn.float32
        cbs = [
            cb(0, bf, TB_BF16, ka),
            cb(3, bf, TB_BF16, ka),
            cb(4, f32, FB, 2),
            cb(6, f32, FB, nsq),
            cb(7, f32, FB, 1),
            cb(8, f32, FB, 1),
            cb(9, f32, FB, ka),
            cb(10, f32, FB, 1),
            cb(12, f32, FB, 1),
            cb(16, bf, TB_BF16, ka),
        ]
        if inject:
            cbs += [
                cb(1, bf, TB_BF16, ka),
                cb(2, bf, TB_BF16, 1),
                cb(5, bf, TB_BF16, ka),
                cb(17, bf, TB_BF16, ka),
            ]
        sems = [
            ttnn.SemaphoreDescriptor(
                id=s, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0
            )
            for s in (0, 1)
        ]

        reader_ct = [
            ka,
            G,
            int(inject),
            *ttnn.TensorAccessorArgs(hyper).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(b_t).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(inj_t).get_compile_time_args(),
        ]
        writer_ct = [
            ka,
            int(inject),
            *ttnn.TensorAccessorArgs(gamma).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(consts).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(normed).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(ho_t).get_compile_time_args(),
        ]
        compute_ct = [ka, int(inject), eps_bits]

        c0 = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        rect = _mcast_rect(device, ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1), 0)
        rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cid, c in enumerate(cores):
            tile0 = cid * ka
            rd[c.x][c.y] = [
                cid,
                tile0,
                hyper.buffer_address(),
                b_t.buffer_address(),
                inj_t.buffer_address(),
                c0.x,
                c0.y,
                *rect,
            ]
            wr[c.x][c.y] = [
                tile0,
                gamma.buffer_address(),
                consts.buffer_address(),
                normed.buffer_address(),
                ho_t.buffer_address(),
            ]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )

        def kern(name, ct, rt, cfg):
            return ttnn.KernelDescriptor(
                kernel_source=src.load(KERNELS, name),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=crs,
                compile_time_args=ct,
                runtime_args=rt,
                config=cfg,
            )

        prog = ttnn.ProgramDescriptor(
            kernels=[
                kern(
                    "mhc_pre_reader.cpp",
                    reader_ct,
                    rd,
                    ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                    ),
                ),
                kern(
                    "mhc_pre_writer.cpp",
                    writer_ct,
                    wr,
                    ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                ),
                kern("mhc_pre_compute.cpp", compute_ct, ttnn.RuntimeArgs(), ccfg),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        ha, ga = hyper.buffer_address(), gamma.buffer_address()
        ba, ia = b_t.buffer_address(), inj_t.buffer_address()
        ca, oa, hoa = consts.buffer_address(), normed.buffer_address(), ho_t.buffer_address()
        for c in cores:
            rd[c.x][c.y][2] = ha
            rd[c.x][c.y][3] = ba
            rd[c.x][c.y][4] = ia
            wr[c.x][c.y][1] = ga
            wr[c.x][c.y][2] = ca
            wr[c.x][c.y][3] = oa
            wr[c.x][c.y][4] = hoa

    ios = [hyper, gamma, consts]
    if inject:
        ios += [branch_out, inject_col, h_out]
    ios.append(normed)
    ttnn.generic_op(ios, prog)
    return (h_out, normed) if inject else normed


def mhc_pre(hyper, gamma, *, eps=1e-6, out_mem=None):
    """4-stream RMSNorm * gamma over hyper [1, 1, 4, H] BF16 TILE -> normed [1, 1, 4, H] BF16 TILE (default L1)."""
    return _run_pre(hyper, gamma, eps=eps, out_mem=out_mem)


def mhc_inject_pre(
    hyper, branch_out, inject_col, gamma_next, *, eps=1e-6, out_mem=None, hyper_mem=None
):
    """Fused h_out = hyper + inject_col @ branch_out followed by normed = RMSNorm(h_out, eps) * gamma_next.
    Returns (h_out, normed); default hyper_mem=DRAM, out_mem=L1."""
    return _run_pre(
        hyper,
        gamma_next,
        branch_out=branch_out,
        inject_col=inject_col,
        eps=eps,
        out_mem=out_mem,
        hyper_mem=hyper_mem,
    )


# --- mhc_down_mid, mhc_up_combine & mhc_down_up -----------------------------------------------------------------------


def _run_down_up(
    *,
    mode,
    normed,
    act_lr=None,
    w_down_sk=None,
    w_up_grp=None,
    lowrank=256,
    hc_count=4,
    use_combine=True,
    banks=None,
    cores_per_bank=2,
    fpu_combine=False,
    out_mem=None,
    inject_mem=None,
):
    op = {0: "mhc_down_mid", 1: "mhc_up_combine", 2: "mhc_down_up"}[mode]
    if hc_count != HC_COUNT:
        raise ValueError(f"{op}: hc_count={hc_count} is unsupported (must be {HC_COUNT})")
    if lowrank <= 0 or lowrank % TILE:
        raise ValueError(f"{op}: lowrank={lowrank} must be a positive multiple of 32")
    if cores_per_bank < 1:
        raise ValueError(f"{op}: cores_per_bank={cores_per_bank} must be >= 1")

    ns_norm = _check_bf16_tile(op, "normed", normed)
    if (
        len(ns_norm) != 4
        or ns_norm[0] != 1
        or ns_norm[1] != 1
        or ns_norm[2] != HC_COUNT
        or ns_norm[3] % TILE
    ):
        raise ValueError(f"{op}: normed must be [1, 1, 4, H] with H % 32 == 0, got {ns_norm}")
    H = ns_norm[3]
    wt = H // TILE
    lr_t = lowrank // TILE
    nt = lr_t + (1 if (mode != 1 and use_combine) else 0)
    device = normed.device()

    tbytes = _tile_bytes_map()
    if mode in (0, 2):
        if w_down_sk is None or not is_dram_sharded(w_down_sk) or w_down_sk.dtype not in tbytes:
            raise ValueError(
                f"{op}: w_down_sk must be DRAM WIDTH_SHARDED bfloat4_b/bfloat8_b/bfloat16 TILE"
            )
        w_banks = w_down_sk.memory_config().shard_spec.num_cores()
    else:
        if w_up_grp is None or not is_dram_sharded(w_up_grp) or w_up_grp.dtype not in tbytes:
            raise ValueError(
                f"{op}: w_up_grp must be DRAM WIDTH_SHARDED bfloat4_b/bfloat8_b/bfloat16 TILE"
            )
        w_banks = w_up_grp.memory_config().shard_spec.num_cores()

    banks = resolve_banks(device, w_banks if banks is None else banks)
    if banks != w_banks:
        raise ValueError(f"{op}: banks={banks} does not match weight shard count {w_banks}")
    if mode == 2:
        if w_up_grp is None or not is_dram_sharded(w_up_grp) or w_up_grp.dtype not in tbytes:
            raise ValueError(
                f"{op}: w_up_grp must be DRAM WIDTH_SHARDED bfloat4_b/bfloat8_b/bfloat16 TILE"
            )
        if w_up_grp.memory_config().shard_spec.num_cores() != banks:
            raise ValueError(f"{op}: w_up_grp bank count does not match w_down_sk ({banks})")
    if mode == 1:
        _check_bf16_tile(op, "act_lr", act_lr, (1, 1, 1, lowrank))

    G = banks * cores_per_bank
    grid = device.compute_with_storage_grid_size()
    if G > grid.x * grid.y:
        raise ValueError(f"{op}: G={G} exceeds compute grid {grid.x}x{grid.y}")
    if mode in (0, 2) and G < nt:
        raise ValueError(f"{op}: G={G} must be >= NT={nt}")

    bank_splits = _split(wt, banks)
    max_nj_b = max(nj for _, nj in bank_splits)

    if mode in (0, 2):
        need_wd_tbank = 4 * max_nj_b * nt
        have_wd_tbank = int(w_down_sk.padded_shape[-2]) // TILE
        if have_wd_tbank != need_wd_tbank:
            raise ValueError(
                f"{op}: w_down_sk height {have_wd_tbank} tiles != expected {need_wd_tbank} "
                f"(H={H}, lowrank={lowrank}, use_combine={use_combine}, banks={banks})"
            )
    if mode in (1, 2):
        need_wu_tbank = max_nj_b * HC_COUNT * lr_t
        have_wu_tbank = int(w_up_grp.padded_shape[-2]) // TILE
        if have_wu_tbank != need_wu_tbank:
            raise ValueError(
                f"{op}: w_up_grp height {have_wu_tbank} tiles != expected {need_wu_tbank} "
                f"(H={H}, lowrank={lowrank}, banks={banks})"
            )

    sbw = _pick_sbw(nt)
    ns = nt // sbw
    n_wd_even = (ns + 1) // 2
    n_wd_odd = ns // 2

    work_items = []
    max_nj = 0
    for b, (j0_b, nj_b) in enumerate(bank_splits):
        core_splits = _split(nj_b, cores_per_bank)
        wd_off = 0
        for c_j0, nj_c in core_splits:
            wu_off = c_j0 * HC_COUNT * lr_t
            work_items.append((b, j0_b + c_j0, nj_c, wd_off, wu_off))
            wd_off += 4 * nj_c * nt
            max_nj = max(max_nj, nj_c)
    max_nj = max(max_nj, 1)
    max_nk = 4 * max_nj
    n_wu_even = (max_nj + 1) // 2
    n_wu_odd = max_nj // 2

    tb_wd = tbytes[w_down_sk.dtype] if mode in (0, 2) else TB_BF16
    tb_wu = tbytes[w_up_grp.dtype] if mode in (1, 2) else TB_BF16
    wd_dtype = w_down_sk.dtype if mode in (0, 2) else ttnn.bfloat16
    wu_dtype = w_up_grp.dtype if mode in (1, 2) else ttnn.bfloat16

    free = dev.l1_free(device)
    chosen = None
    for dcap in (2, 1):
        d_wd0 = max(1, min(n_wd_even, dcap))
        d_wd1 = max(1, min(n_wd_odd, dcap))
        d_wu0 = max(1, min(n_wu_even, dcap))
        d_wu1 = max(1, min(n_wu_odd, dcap))
        l1 = max_nj * TB_BF16  # cb_norm_scr
        if mode in (0, 2):
            l1 += (
                max_nk * TB_BF16  # cb_x
                + d_wd0 * max_nk * sbw * tb_wd  # cb_wd0
                + d_wd1 * max_nk * sbw * tb_wd  # cb_wd1
                + 2 * sbw * FB  # cb_part
                + G * FB  # cb_recv
                + 2 * TB_BF16  # cb_act_local, cb_inj_local
                + TB_BF16  # cb_wr_scr
            )
        if mode in (1, 2):
            l1 += (
                lr_t * TB_BF16  # cb_act_all
                + d_wu0 * 4 * lr_t * tb_wu  # cb_wup0
                + d_wu1 * 4 * lr_t * tb_wu  # cb_wup1
                + max_nk * TB_BF16  # cb_ns
                + 4 * (TB_BF16 if fpu_combine else FB)  # cb_sig
                + 2 * TB_BF16  # cb_out
            )
        if free is None or l1 <= free - L1_MARGIN:
            chosen = (d_wd0, d_wd1, d_wu0, d_wu1, l1)
            break
    if chosen is None:
        raise ValueError(f"{op}: circular buffers ({l1} B) exceed free L1 ({free} B)")
    d_wd0, d_wd1, d_wu0, d_wu1, _ = chosen

    out_mc = out_mem or ttnn.L1_MEMORY_CONFIG
    inj_mc = inject_mem or ttnn.DRAM_MEMORY_CONFIG

    if mode == 0:
        out_t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, lowrank]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, out_mc
        )
    else:
        out_t = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, out_mc
        )
    inj_t = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, HC_COUNT, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, inj_mc
        )
        if (mode in (0, 2) and use_combine)
        else None
    )

    act_in_t = act_lr if mode == 1 else normed
    inj_acc_t = inj_t if inj_t is not None else out_t

    # Fidelity selection
    if mode == 0:
        fid = _fidelity_for_dtype(w_down_sk.dtype)
    elif mode == 1:
        fid = _fidelity_for_dtype(w_up_grp.dtype)
    else:
        fid = _max_fidelity(
            _fidelity_for_dtype(w_down_sk.dtype), _fidelity_for_dtype(w_up_grp.dtype)
        )
    if mode in (1, 2) and fpu_combine:
        fid = _max_fidelity(fid, ttnn.MathFidelity.HiFi2)

    cores = place(device, [it[0] for it in work_items], True)
    vcs = read_vcs([(c, (it[0],)) for c, it in zip(cores, work_items)])

    key = (
        op,
        cache_device_id(device),
        H,
        lowrank,
        bool(use_combine),
        bool(fpu_combine),
        banks,
        cores_per_bank,
        str(wd_dtype),
        str(wu_dtype),
        d_wd0,
        d_wd1,
        d_wu0,
        d_wu1,
        str(normed.memory_config()),
        str(act_in_t.memory_config()),
        str(out_mc),
        str(inj_mc) if inj_t is not None else "",
        str(fid),
    )
    prog = _PROGRAMS.get(key)
    wd_addr = w_down_sk.buffer_address() if mode in (0, 2) else 0
    wu_addr = w_up_grp.buffer_address() if mode in (1, 2) else 0

    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

        def cb(idx, dt, page, pages):
            return ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)
                ],
            )

        bf, f32 = ttnn.bfloat16, ttnn.float32
        cbs = [cb(17, bf, TB_BF16, max_nj)]
        if mode in (0, 2):
            cbs += [
                cb(0, bf, TB_BF16, max_nk),
                cb(1, wd_dtype, tb_wd, d_wd0 * max_nk * sbw),
                cb(2, wd_dtype, tb_wd, d_wd1 * max_nk * sbw),
                cb(3, f32, FB, 2 * sbw),
                cb(4, f32, FB, G),
                cb(5, bf, TB_BF16, 1),
                cb(6, bf, TB_BF16, 1),
                cb(18, bf, TB_BF16, 1),
            ]
        if mode in (1, 2):
            cbs += [
                cb(7, bf, TB_BF16, lr_t),
                cb(8, wu_dtype, tb_wu, d_wu0 * 4 * lr_t),
                cb(9, wu_dtype, tb_wu, d_wu1 * 4 * lr_t),
                cb(10, bf, TB_BF16, max_nk),
                cb(11, bf if fpu_combine else f32, TB_BF16 if fpu_combine else FB, 4),
                cb(16, bf, TB_BF16, 2),
            ]
        sems = [
            ttnn.SemaphoreDescriptor(
                id=s, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0
            )
            for s in (0, 1)
        ]

        reader_ct = [
            mode,
            lr_t,
            ns,
            sbw,
            d_wd0,
            d_wu0,
            tb_wd,
            tb_wu,
            *ttnn.TensorAccessorArgs(normed).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(act_in_t).get_compile_time_args(),
        ]
        writer_ct = [
            mode,
            lr_t,
            nt,
            ns,
            sbw,
            G,
            int(use_combine),
            d_wd1,
            d_wu1,
            tb_wd,
            tb_wu,
            *ttnn.TensorAccessorArgs(out_t).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(inj_acc_t).get_compile_time_args(),
        ]
        compute_ct = [mode, lr_t, nt, ns, sbw, G, int(use_combine), int(fpu_combine)]

        all_phys = []
        for c in cores:
            p = device.worker_core_from_logical_core(c)
            all_phys.extend([p.x, p.y])

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cid, (c, (bank, j_start, nj_c, wd_off, wu_off), vc) in enumerate(
            zip(cores, work_items, vcs)
        ):
            rd[c.x][c.y] = [
                normed.buffer_address(),
                act_in_t.buffer_address(),
                wd_addr,
                wu_addr,
                bank,
                j_start,
                nj_c,
                wd_off,
                wu_off,
                vc,
            ]
            wr[c.x][c.y] = [
                cid,
                wd_addr,
                wu_addr,
                bank,
                j_start,
                nj_c,
                wd_off,
                wu_off,
                vc,
                out_t.buffer_address(),
                inj_acc_t.buffer_address(),
                *all_phys,
            ]
            cp[c.x][c.y] = [cid, nj_c]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * CB_SLOTS
        if mode in (0, 2):
            utd[4] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_recv exact FP32
        if mode in (1, 2) and not fpu_combine:
            utd[11] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_sig exact FP32
        ccfg.unpack_to_dest_mode = utd

        def kern(name, ct, rt, cfg):
            return ttnn.KernelDescriptor(
                kernel_source=src.load(KERNELS, name),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=crs,
                compile_time_args=ct,
                runtime_args=rt,
                config=cfg,
            )

        prog = ttnn.ProgramDescriptor(
            kernels=[
                kern(
                    "mhc_down_up_reader.cpp",
                    reader_ct,
                    rd,
                    ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                    ),
                ),
                kern(
                    "mhc_down_up_writer.cpp",
                    writer_ct,
                    wr,
                    ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                ),
                kern("mhc_down_up_compute.cpp", compute_ct, cp, ccfg),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        na, aa = normed.buffer_address(), act_in_t.buffer_address()
        oa, ia = out_t.buffer_address(), inj_acc_t.buffer_address()
        for c in cores:
            rd[c.x][c.y][0] = na
            rd[c.x][c.y][1] = aa
            rd[c.x][c.y][2] = wd_addr
            rd[c.x][c.y][3] = wu_addr
            wr[c.x][c.y][1] = wd_addr
            wr[c.x][c.y][2] = wu_addr
            wr[c.x][c.y][9] = oa
            wr[c.x][c.y][10] = ia

    ios = [normed]
    if mode == 1:
        ios.append(act_lr)
    if mode in (0, 2):
        ios.append(w_down_sk)
    if mode in (1, 2):
        ios.append(w_up_grp)
    ios.append(out_t)
    if inj_t is not None:
        ios.append(inj_t)
    ttnn.generic_op(ios, prog)
    if mode == 1:
        return out_t
    return out_t, inj_t


def mhc_down_mid(
    normed,
    w_down_sk,
    *,
    lowrank=256,
    hc_count=4,
    use_combine=True,
    banks=None,
    cores_per_bank=2,
    out_mem=None,
    inject_mem=None,
):
    """Split-K down projection over flattened normed [1, 1, 4, H]: returns (act_lr, inject_col | None)."""
    return _run_down_up(
        mode=0,
        normed=normed,
        w_down_sk=w_down_sk,
        lowrank=lowrank,
        hc_count=hc_count,
        use_combine=use_combine,
        banks=banks,
        cores_per_bank=cores_per_bank,
        out_mem=out_mem,
        inject_mem=inject_mem,
    )


def mhc_up_combine(
    act_lr, normed, w_up_grp, *, lowrank=256, banks=None, cores_per_bank=2, out_mem=None
):
    """Grouped up projection and 4-stream sigmoid combine: returns mixed [1, 1, 1, H] BF16 TILE."""
    return _run_down_up(
        mode=1,
        normed=normed,
        act_lr=act_lr,
        w_up_grp=w_up_grp,
        lowrank=lowrank,
        banks=banks,
        cores_per_bank=cores_per_bank,
        fpu_combine=False,
        out_mem=out_mem,
    )


def mhc_down_up(
    normed,
    w_down_sk,
    w_up_grp,
    *,
    lowrank=256,
    hc_count=4,
    use_combine=True,
    banks=None,
    cores_per_bank=2,
    fpu_combine=False,
    out_mem=None,
    inject_mem=None,
):
    """Single-dispatch fused mhc_down_mid + mhc_up_combine: returns (mixed, inject_col | None)."""
    return _run_down_up(
        mode=2,
        normed=normed,
        w_down_sk=w_down_sk,
        w_up_grp=w_up_grp,
        lowrank=lowrank,
        hc_count=hc_count,
        use_combine=use_combine,
        banks=banks,
        cores_per_bank=cores_per_bank,
        fpu_combine=fpu_combine,
        out_mem=out_mem,
        inject_mem=inject_mem,
    )
