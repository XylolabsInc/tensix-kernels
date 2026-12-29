# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""router_fused.py: fused Split-K decode router for MoE layers on Tenstorrent Tensix devices via ttnn.generic_op.

Computes x @ [W_router^T | w_shared_gate^T] in FP32 across G = banks * cores_per_bank workers with dual-NOC weight
streaming, parallel row-0 FP32 SFPU reduction on cores 0..NT-1, exact integer top-k selection (lower expert ID wins
ties) and Q30 fixed-point softmax or sigmoid on Core 0, plus optional gated shared-expert slot (slot k = (slot_id,
sigmoid_q30(logit[E]))). Outputs ids_out (uint16) and w_out (bf16) in TILE or ROW_MAJOR layout, DRAM or L1.

Entry points:
- pack_router_splitk(device, router_weight, shared_gate=None, *, banks=None, cores_per_bank=2, max_banks=None)
- moe_router_fused(x, w_sk, ids_out, w_out, *, e, k, slot_id=None, banks=None, cores_per_bank=2) -> (ids_out, w_out)
"""

import math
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

KERNELS = Path(__file__).parent / "kernels"
TB = 2048  # BF16 tile bytes
FB = 4096  # FP32 tile bytes
L1_MARGIN = 32 * 1024
CB_SLOTS = 64

_PROGRAMS = {}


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


def _pack_router_tiles(router_weight, shared_gate, banks, cores_per_bank):
    """Pure-host Split-K packing of router_weight [E, H] (+ optional shared_gate [1, H]) into
    [1, 1, T_bank * 32, banks * 32] BF16 preserving every 32x32 tile verbatim."""
    if router_weight.ndim != 2:
        raise ValueError(
            f"pack_router_splitk: router_weight must be 2D [E, H], got {tuple(router_weight.shape)}"
        )
    E, H = int(router_weight.shape[0]), int(router_weight.shape[1])
    if not 1 <= E <= 512:
        raise ValueError(f"pack_router_splitk: E={E} must be in 1..512")
    if shared_gate is not None and E % TILE:
        raise ValueError(f"pack_router_splitk: shared_gate requires E % 32 == 0, got E={E}")
    if H <= 0 or H % TILE:
        raise ValueError(f"pack_router_splitk: H={H} must be a positive multiple of 32")
    if cores_per_bank < 1:
        raise ValueError(f"pack_router_splitk: cores_per_bank={cores_per_bank} must be >= 1")
    if shared_gate is not None:
        if shared_gate.ndim != 2 or tuple(shared_gate.shape) != (1, H):
            raise ValueError(
                f"pack_router_splitk: shared_gate must be [1, {H}], got {tuple(shared_gate.shape)}"
            )
        w = torch.cat([router_weight.to(torch.bfloat16), shared_gate.to(torch.bfloat16)], dim=0)
    else:
        w = router_weight.to(torch.bfloat16)

    n_rows = w.shape[0]
    nt = math.ceil(n_rows / TILE)
    n_pad = nt * TILE
    if n_pad > n_rows:
        w = torch.cat([w, torch.zeros(n_pad - n_rows, H, dtype=torch.bfloat16)], dim=0)
    wt = w.T.contiguous()  # [H, NT * 32]

    kt = H // TILE
    sbw = _pick_sbw(nt)
    ns = nt // sbw
    tiles = wt.reshape(kt, TILE, nt, TILE).permute(0, 2, 1, 3).contiguous()  # [KT, NT, 32, 32]

    bank_splits = _split(kt, banks)
    max_nk_b = max(nk for _, nk in bank_splits)
    t_bank = max_nk_b * nt
    packed = torch.zeros(t_bank, banks, TILE, TILE, dtype=torch.bfloat16)

    for b, (k0_b, nk_b) in enumerate(bank_splits):
        core_splits = _split(nk_b, cores_per_bank)
        dst_idx = 0
        for c_k0, nk_c in core_splits:
            if nk_c == 0:
                continue
            # [NS, nk_c, SBW, 32, 32]
            sub = tiles[k0_b + c_k0 : k0_b + c_k0 + nk_c]  # [nk_c, NT, 32, 32]
            sub = (
                sub.reshape(nk_c, ns, sbw, TILE, TILE)
                .permute(1, 0, 2, 3, 4)
                .reshape(-1, TILE, TILE)
            )
            packed[dst_idx : dst_idx + sub.shape[0], b] = sub
            dst_idx += sub.shape[0]

    # [1, 1, T_bank * 32, banks * 32]
    out = packed.permute(0, 2, 1, 3).contiguous().reshape(1, 1, t_bank * TILE, banks * TILE)
    return out, t_bank


def pack_router_splitk(
    device, router_weight, shared_gate=None, *, banks=None, cores_per_bank=2, max_banks=None
):
    """Pack router_weight [E, H] (and optional shared_gate [1, H]) into a DRAM WIDTH_SHARDED BF16 TILE tensor
    sharded across `banks` DRAM banks in Split-K [NS, nk, SBW, 32, 32] core order."""
    banks = resolve_banks(device, banks, max_banks)
    packed, t_bank = _pack_router_tiles(router_weight, shared_gate, banks, cores_per_bank)
    spec = ttnn.ShardSpec(bank_grid(banks), (t_bank * TILE, TILE), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    kw = (
        {"mesh_mapper": ttnn.ReplicateTensorToMesh(device)}
        if getattr(device, "get_num_devices", lambda: 1)() > 1
        else {}
    )
    return ttnn.from_torch(
        packed,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
        **kw,
    )


def _page_bytes(t, elem_bytes):
    if t.layout == ttnn.TILE_LAYOUT:
        return 1024 * elem_bytes
    return int(t.padded_shape[-1]) * elem_bytes


def moe_router_fused(
    x,
    w_sk,
    ids_out,
    w_out,
    *,
    e,
    k,
    slot_id=None,
    bias=None,
    kind="softmax",
    score_bias=None,
    norm=True,
    scale=1.0,
    banks=None,
    cores_per_bank=2,
    fixed_ones=0,
):
    """Fused Split-K decode router: computes logits = x @ W_sk in FP32, selects top-k experts (ties to lower ID),
    computes Q30 softmax or sigmoid weights (plus an optional slot k = (slot_id, sigmoid_q30(logit[e]))),
    and writes ids_out (uint16) and w_out (bf16) in TILE or ROW_MAJOR layout, DRAM or L1. Returns (ids_out, w_out)."""
    E, K = int(e), int(k)
    if not 1 <= E <= 512:
        raise ValueError(f"moe_router_fused: e={E} must be in 1..512")
    if not 1 <= K <= min(E, 15):
        raise ValueError(f"moe_router_fused: k={K} must be in 1..{min(E, 15)}")
    has_slot = slot_id is not None
    if has_slot and E % TILE:
        raise ValueError(f"moe_router_fused: slot_id requires e % 32 == 0, got e={E}")
    fixed_ones = int(fixed_ones)
    if fixed_ones < 0:
        raise ValueError(f"moe_router_fused: fixed_ones must be >= 0, got {fixed_ones}")
    k_eff = K + (1 if has_slot else 0) + fixed_ones
    if k_eff > 16:
        raise ValueError(f"moe_router_fused: k + shared slots = {k_eff} exceeds 16")
    if has_slot and not 0 <= int(slot_id) < (1 << 16):
        raise ValueError(f"moe_router_fused: slot_id={slot_id} out of uint16 range")
    if cores_per_bank < 1:
        raise ValueError(f"moe_router_fused: cores_per_bank={cores_per_bank} must be >= 1")

    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"moe_router_fused: x must be bfloat16 TILE, got {x.dtype} {x.layout}")
    if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("moe_router_fused: x must be interleaved")
    xs = list(x.shape)
    if len(xs) != 4 or xs[0] != 1 or xs[1] != 1 or xs[2] != 1 or xs[3] % TILE:
        raise ValueError(f"moe_router_fused: x must be [1, 1, 1, H] with H % 32 == 0, got {xs}")
    H = xs[3]
    kt = H // TILE

    if not is_dram_sharded(w_sk) or w_sk.dtype != ttnn.bfloat16 or w_sk.layout != ttnn.TILE_LAYOUT:
        raise ValueError("moe_router_fused: w_sk must be DRAM WIDTH_SHARDED bfloat16 TILE")
    device = x.device()
    w_banks = w_sk.memory_config().shard_spec.num_cores()
    banks = resolve_banks(device, w_banks if banks is None else banks)
    if banks != w_banks:
        raise ValueError(f"moe_router_fused: banks={banks} does not match w_sk's {w_banks} shards")

    bank_splits = _split(kt, banks)
    max_nk_b = max(nk for _, nk in bank_splits)
    t_bank = int(w_sk.padded_shape[-2]) // TILE
    if max_nk_b == 0 or t_bank % max_nk_b != 0:
        raise ValueError(
            f"moe_router_fused: w_sk height {w_sk.padded_shape[-2]} inconsistent with H={H}, banks={banks}"
        )
    nt = t_bank // max_nk_b
    need_nt = math.ceil((E + (1 if has_slot else 0)) / TILE)
    if nt < need_nt:
        raise ValueError(f"moe_router_fused: w_sk holds {nt} output tiles, need at least {need_nt}")

    if (
        ids_out.dtype != ttnn.uint16
        or ids_out.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        raise ValueError(
            f"moe_router_fused: ids_out must be uint16 interleaved, got {ids_out.dtype}"
        )
    if (
        w_out.dtype != ttnn.bfloat16
        or w_out.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        raise ValueError(f"moe_router_fused: w_out must be bfloat16 interleaved, got {w_out.dtype}")
    if ids_out.shape[-1] < k_eff or w_out.shape[-1] < k_eff:
        raise ValueError(
            f"moe_router_fused: outputs need width >= {k_eff}, got {ids_out.shape}, {w_out.shape}"
        )

    if kind not in ("softmax", "sigmoid"):
        raise ValueError(f"moe_router_fused: unsupported kind={kind!r}")
    has_score_bias = score_bias is not None
    if has_score_bias and kind != "sigmoid":
        raise ValueError("moe_router_fused: score_bias requires kind='sigmoid'")
    if kind == "softmax" and not norm:
        raise ValueError("moe_router_fused: softmax kind requires norm=True")
    kind_id = 0 if kind == "softmax" else (1 if has_score_bias else 2)
    scale_q30 = int(round(float(scale) * (1 << 30)))
    if scale_q30 <= 0 or scale_q30 >= (1 << 34):
        raise ValueError(f"moe_router_fused: scale={scale} out of Q4.30 range")
    scale_lo = scale_q30 & 0xFFFFFFFF
    flags = int(bool(norm)) | ((scale_q30 >> 32) << 8)
    has_bias = bias is not None
    if has_bias:
        if bias.dtype != ttnn.float32 or bias.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"moe_router_fused: bias must be float32 TILE, got {bias.dtype} {bias.layout}")
        if bias.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError("moe_router_fused: bias must be interleaved")
        if int(bias.padded_shape[-1]) < nt * TILE:
            raise ValueError(f"moe_router_fused: bias width {bias.padded_shape[-1]} < {nt * TILE}")
    if has_score_bias:
        if score_bias.dtype != ttnn.float32 or score_bias.layout != ttnn.TILE_LAYOUT:
            raise ValueError(
                f"moe_router_fused: score_bias must be float32 TILE, got {score_bias.dtype} {score_bias.layout}"
            )
        if score_bias.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError("moe_router_fused: score_bias must be interleaved")
        if int(score_bias.padded_shape[-1]) < E:
            raise ValueError(f"moe_router_fused: score_bias width {score_bias.padded_shape[-1]} < {E}")
    G = banks * cores_per_bank
    g_sum = G + (1 if has_bias else 0)
    grid = dev.worker_grid(device)
    if G > grid.x * grid.y:
        raise ValueError(f"moe_router_fused: G={G} exceeds compute grid {grid.x}x{grid.y}")
    if G < nt:
        raise ValueError(f"moe_router_fused: G={G} must be >= NT={nt}")

    sbw = _pick_sbw(nt)
    ns = nt // sbw
    n_even = (ns + 1) // 2
    n_odd = ns // 2

    # Build worker assignments: core cid = b * cores_per_bank + j
    work_items = []
    max_nk = 0
    for b, (k0_b, nk_b) in enumerate(bank_splits):
        core_splits = _split(nk_b, cores_per_bank)
        tile_off = 0
        for c_k0, nk_c in core_splits:
            work_items.append((b, k0_b + c_k0, nk_c, tile_off))
            tile_off += nk_c * nt
            max_nk = max(max_nk, nk_c)
    max_nk = max(max_nk, 1)

    ids_page = _page_bytes(ids_out, 2)
    w_page = _page_bytes(w_out, 2)
    ids_cb_bytes = -(-max(64, ids_page) // 64) * 64
    w_cb_bytes = -(-max(64, w_page) // 64) * 64
    et = math.ceil(E / TILE)
    rec_bytes = k * (24 if kind_id == 1 else 16)
    rec_stride = -(-rec_bytes // 16) * 16
    par_need = et * rec_stride + 64 + max(rec_stride + 128, 256)
    ser_need = nt * 128 + 64 + (et * 128 if kind_id == 1 else 0)
    gather_raw = max(par_need, ser_need)
    gather_bytes = -(-gather_raw // 64) * 64

    # Pick buffer depths (prefer 2 for full t=0 burst, step to 1 if L1 is tight)
    free = dev.l1_free(device)
    chosen = None
    for d0_cap, d1_cap in ((2, 2), (1, 1)):
        d0 = max(1, min(n_even, d0_cap))
        d1 = max(1, min(n_odd, d1_cap))
        l1 = (
            max_nk * TB
            + d0 * max_nk * sbw * TB
            + d1 * max_nk * sbw * TB
            + g_sum * FB
            + gather_bytes
            + ids_cb_bytes
            + w_cb_bytes
            + 2 * sbw * FB
            + FB
        )
        if free is None or l1 <= free - L1_MARGIN:
            chosen = (d0, d1, l1)
            break
    if chosen is None:
        raise ValueError(f"moe_router_fused: circular buffers ({l1} B) exceed free L1 ({free} B)")
    depth0, depth1, _ = chosen

    cores = place(device, [it[0] for it in work_items], True)
    vcs = read_vcs([(c, (it[0],)) for c, it in zip(cores, work_items)])

    key = (
        "router_fused",
        cache_device_id(device),
        E,
        H,
        nt,
        sbw,
        ns,
        banks,
        cores_per_bank,
        K,
        int(slot_id) if has_slot else -1,
        depth0,
        depth1,
        str(x.memory_config()),
        str(w_sk.memory_config()),
        str(ids_out.memory_config()),
        ids_out.layout,
        ids_page,
        str(w_out.memory_config()),
        w_out.layout,
        w_page,
        int(has_bias),
        str(bias.memory_config()) if has_bias else "",
        kind_id,
        int(bool(norm)),
        scale_q30,
        int(has_score_bias),
        str(score_bias.memory_config()) if has_score_bias else "",
        fixed_ones,
    )
    prog = _PROGRAMS.get(key)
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
        cbs = [
            cb(0, bf, TB, max_nk),
            cb(1, bf, TB, depth0 * max_nk * sbw),
            cb(2, bf, TB, depth1 * max_nk * sbw),
            cb(3, f32, FB, g_sum),
            cb(4, f32, gather_bytes, 1),
            cb(5, bf, ids_cb_bytes, 1),
            cb(6, bf, w_cb_bytes, 1),
            cb(16, f32, FB, 2 * sbw),
            cb(17, f32, FB, 1),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(
                id=s, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0
            )
            for s in (0, 1)
        ]

        reader_ct = [ns, sbw, depth0, *ttnn.TensorAccessorArgs(x).get_compile_time_args()]
        writer_ct = [
            E,
            K,
            nt,
            sbw,
            ns,
            G,
            depth1,
            int(has_slot),
            int(slot_id or 0),
            ids_page,
            w_page,
            int(has_bias),
            kind_id,
            flags,
            scale_lo,
            int(has_score_bias),
            fixed_ones,
            *ttnn.TensorAccessorArgs(ids_out).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(w_out).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(bias if has_bias else ids_out).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(score_bias if has_score_bias else ids_out).get_compile_time_args(),
        ]
        compute_ct = [nt, sbw, ns, g_sum]

        red_phys = []
        for n in range(nt):
            p = device.worker_core_from_logical_core(cores[n])
            red_phys.extend([p.x, p.y])

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cid, (c, (bank, k0, nk_c, w_tile0), vc) in enumerate(zip(cores, work_items, vcs)):
            rd[c.x][c.y] = [x.buffer_address(), w_sk.buffer_address(), bank, k0, nk_c, w_tile0, vc]
            wr[c.x][c.y] = [
                cid,
                w_sk.buffer_address(),
                bank,
                nk_c,
                w_tile0,
                vc,
                ids_out.buffer_address(),
                w_out.buffer_address(),
                *red_phys,
                bias.buffer_address() if has_bias else 0,
                score_bias.buffer_address() if has_score_bias else 0,
            ]
            cp[c.x][c.y] = [cid, nk_c]

        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        )
        utd = [ttnn.UnpackToDestMode.Default] * CB_SLOTS
        utd[3] = ttnn.UnpackToDestMode.UnpackToDestFp32  # exact FP32 partial reduction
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
                    "moe_router_fused_reader.cpp",
                    reader_ct,
                    rd,
                    ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                    ),
                ),
                kern(
                    "moe_router_fused_writer.cpp",
                    writer_ct,
                    wr,
                    ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                    ),
                ),
                kern("moe_router_fused_compute.cpp", compute_ct, cp, ccfg),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        xa, wa, ia, oa = (
            x.buffer_address(),
            w_sk.buffer_address(),
            ids_out.buffer_address(),
            w_out.buffer_address(),
        )
        for c in cores:
            rd[c.x][c.y][0] = xa
            rd[c.x][c.y][1] = wa
            wr[c.x][c.y][1] = wa
            wr[c.x][c.y][6] = ia
            wr[c.x][c.y][7] = oa
            if has_bias:
                wr[c.x][c.y][-2] = bias.buffer_address()
            if has_score_bias:
                wr[c.x][c.y][-1] = score_bias.buffer_address()

    ios = (
        [x, w_sk, ids_out, w_out]
        + ([bias] if has_bias else [])
        + ([score_bias] if has_score_bias else [])
    )
    ttnn.generic_op(ios, prog)
    return ids_out, w_out
