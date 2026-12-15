# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""fast_linear.py: subblock-major contiguous TRID-ring K-innermost decode & prefill linear op.

Packs [out, in] weights into DRAM width-sharded subblock-major layout [bank_nsb, KT, SBW]
across the device's DRAM banks (bfloat4_b: 576 B/tile, bfloat8_b: 1088 B/tile, bfloat16: 2048 B/tile).
Each K-chunk of KW x SBW tiles is a contiguous DRAM transfer streamed
through dual-RISC TRID rings (reader + writer) directly into FP32 Dst registers with zero L1
accumulator traffic.

Supports:
- Plain linear: y = x @ W (bf16 or fp32 out)
- Fused residual: y = x @ W + res (preloaded into FP32 Dst, rounded once to bf16)
- Fused GLU: y = act(x @ W_gate) * (x @ W_up) (SwiGLU / GeGLU) over tile-interleaved [gate | up]
- Bit-exact BFP4 HiFi4 -> HiFi3 promotion (SrcA_lo is identically 0 for 3-bit BFP4 mantissas)
- Single-row decode (XROWS=1 loads row 0 only: 64 B/tile) and multi-row prefill (MT > 1, multi-group)
"""

import math
import os
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev_mod  # noqa: E402
from common import source as src_mod  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"
TILE = dev_mod.TILE
FACE = 16
BF_TILE = 2048
FP32_TILE = 4096
TILE_BYTES = {
    ttnn.bfloat4_b: 576,
    ttnn.bfloat8_b: 1088,
    ttnn.bfloat16: 2048,
}

L1_MARGIN = 262_144
L1_FALLBACK = 960_000
MAX_DECODE_CPB = 6
MAX_PREFILL_CPB = 4
COMPUTE_TO_BYTE_BFP4 = 2.25
COMPUTE_TO_BYTE_OTHER = 1.625

_PROGRAMS = {}
_PF_PROGRAMS = {}


def _l1_limit(device):
    """Circular-buffer L1 budget read from the device."""
    try:
        free = dev_mod.l1_free(device)
    except TypeError:
        free = None
    if free is None:
        return L1_FALLBACK
    return max(0, int(free) - L1_MARGIN)


def _source(name):
    return src_mod.load(KERNELS, name)


def _cb(cores, index, dtype, page_size, pages):
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def _pack_tiles_nk(w_nk, dtype):
    """Pack [N, K] tensor (N, K multiples of 32) directly into uint8 [KT, NT, TB] tile bytes
    (equivalent to packing w_nk.T) in L3-resident strips without a full transpose copy, bit-for-bit
    identical to TT-NN host tile conversion for bfloat4_b, bfloat8_b, and bfloat16."""
    n, k = w_nk.shape
    kt, nt = k // TILE, n // TILE
    tb = TILE_BYTES[dtype]
    out = torch.empty((kt, nt, tb), dtype=torch.uint8)
    if dtype == ttnn.bfloat16:
        for t0 in range(0, nt, 16):
            t1 = min(nt, t0 + 16)
            blk = (
                w_nk[t0 * TILE : t1 * TILE]
                .to(torch.bfloat16)
                .reshape(t1 - t0, 2, FACE, kt, 2, FACE)
                .permute(3, 0, 4, 1, 5, 2)
                .reshape(kt, t1 - t0, 1024)
                .contiguous()
            )
            out[:, t0:t1] = blk.view(torch.uint8)
        return out

    bits = 3 if dtype == ttnn.bfloat4_b else 7
    shift = 24 - bits
    tie = 1 << (shift - 1)
    max_q = (1 << bits) - 1
    mask = (1 << shift) - 1
    for t0 in range(0, nt, 16):
        t1 = min(nt, t0 + 16)
        blk = (
            w_nk[t0 * TILE : t1 * TILE]
            .reshape(t1 - t0, 2, FACE, kt, 2, FACE)
            .permute(3, 0, 4, 1, 5, 2)
            .reshape(kt, t1 - t0, 64, FACE)
        )
        u = blk.float().view(torch.int32)
        exp = (u >> 23) & 0xFF
        shared = exp.amax(dim=-1, keepdim=True)
        m = ((u & 0x7FFFFF) | 0x800000) >> (shared - exp).clamp(max=31)
        rest = m & mask
        m.bitwise_right_shift_(shift)
        m.add_(((rest > tie) | ((rest == tie) & ((m & 1) == 1))).to(torch.int32))
        m.clamp_(max=max_q)
        m.masked_fill_(exp == 0, 0)
        sign = ((u < 0) & (m != 0)).to(torch.uint8)
        codes = ((sign << bits) | m.to(torch.uint8)).reshape(kt, t1 - t0, 1024)
        out[:, t0:t1, :64] = shared.squeeze(-1).to(torch.uint8)
        if bits == 3:
            out[:, t0:t1, 64:] = codes[..., 0::2] | (codes[..., 1::2] << 4)
        else:
            out[:, t0:t1, 64:] = codes
    return out


def pack_weight(
    device,
    w,
    dtype,
    *,
    sbw=None,
    banks=None,
    max_banks=None,
    glu_up=None,
    mesh_chips=1,
    mesh_axis="col",
):
    """Pack [out, in] PyTorch weight (and optional glu_up [out, in]) into DRAM width-sharded
    subblock-major [bank_nsb, KT, sbw] tiles.

    With glu_up provided, gate and up output tiles are interleaved as [g0, u0, g1, u1, ...] so
    each subblock holds sbw // 2 complete (gate, up) pairs in one contiguous DRAM stream.
    """
    if dtype not in TILE_BYTES:
        raise ValueError(f"fast_linear: unsupported dtype {dtype!r}")
    if w.ndim != 2:
        raise ValueError(f"fast_linear: expected 2D weight, got {tuple(w.shape)}")
    n_out, k_dim = int(w.shape[0]), int(w.shape[1])
    if n_out <= 0 or k_dim <= 0 or k_dim % TILE:
        raise ValueError(f"fast_linear: shape {(n_out, k_dim)} needs positive out and in % 32 == 0")

    glu = glu_up is not None
    if glu:
        if tuple(glu_up.shape) != (n_out, k_dim):
            raise ValueError(f"fast_linear: glu_up shape {tuple(glu_up.shape)} != {(n_out, k_dim)}")

    if mesh_axis not in ("col", "row"):
        raise ValueError(f"fast_linear: mesh_axis must be 'col' or 'row', got {mesh_axis!r}")
    if glu and mesh_axis == "row":
        raise ValueError("fast_linear: GLU cannot use mesh_axis='row'")
    n_chips = max(1, int(mesh_chips))
    if mesh_axis == "row":
        mesh_split = n_chips > 1 and (k_dim % (TILE * n_chips) == 0)
        k_local = k_dim // n_chips if mesh_split else k_dim
        n_local = n_out
    else:
        mesh_split = n_chips > 1 and (n_out % (TILE * n_chips) == 0)
        k_local = k_dim
        n_local = n_out // n_chips if mesh_split else n_out

    banks = dev_mod.resolve_banks(device, banks, max_banks)
    tb = TILE_BYTES[dtype]
    kt = k_local // TILE
    nt_out = math.ceil(n_local / TILE)
    nt_real = 2 * nt_out if glu else nt_out

    if sbw is None:
        nt_per_bank = math.ceil(nt_real / banks)
        if glu:
            sbw = 2 if nt_per_bank <= 4 else 4
        elif nt_real <= banks:
            sbw = 1
        else:
            sbw = 2 if nt_per_bank <= 12 else 4
    if sbw not in (1, 2, 4):
        raise ValueError(f"fast_linear: sbw must be 1, 2, or 4, got {sbw!r}")
    if glu and sbw % 2 != 0:
        raise ValueError(f"fast_linear: GLU requires even sbw, got {sbw!r}")

    bank_nt_min = math.ceil(nt_real / banks)
    bank_nsb = max(1, math.ceil(bank_nt_min / sbw))
    bank_nt = bank_nsb * sbw
    shard_bytes = bank_nsb * kt * sbw * tb
    assert shard_bytes % 64 == 0, shard_bytes

    bank_t0 = [b * bank_nt for b in range(banks)]
    bank_valid = [max(0, min(bank_nt, nt_real - t0)) for t0 in bank_t0]

    def _pack_slice(w_sl, u_sl):
        data = torch.zeros((banks, shard_bytes), dtype=torch.uint8)
        src_dt = w_sl.dtype if w_sl.dtype in (torch.bfloat16, torch.float32) else torch.float32
        for b in range(banks):
            t0 = bank_t0[b]
            nv = bank_valid[b]
            if nv == 0:
                continue
            sub = torch.zeros((bank_nt * TILE, k_local), dtype=src_dt)
            if glu:
                ot0 = t0 // 2
                onv = nv // 2
                r0 = ot0 * TILE
                r1 = min(n_local, (ot0 + onv) * TILE)
                g_blk = torch.zeros((onv * TILE, k_local), dtype=src_dt)
                u_blk = torch.zeros((onv * TILE, k_local), dtype=src_dt)
                g_blk[: r1 - r0] = w_sl[r0:r1]
                u_blk[: r1 - r0] = u_sl[r0:r1]
                inter = torch.stack(
                    [g_blk.reshape(onv, TILE, k_local), u_blk.reshape(onv, TILE, k_local)], dim=1
                ).reshape(nv * TILE, k_local)
                sub[: nv * TILE] = inter
                del g_blk, u_blk, inter
            else:
                r0 = t0 * TILE
                r1 = min(n_local, (t0 + nv) * TILE)
                sub[: r1 - r0] = w_sl[r0:r1]
            tiles = _pack_tiles_nk(sub, dtype)
            sb_tiles = tiles.reshape(kt, bank_nsb, sbw, tb).permute(1, 0, 2, 3).contiguous()
            data[b] = sb_tiles.reshape(-1)
            del sub, tiles, sb_tiles
        rows_ = shard_bytes // 64
        t_ = data.reshape(banks, rows_, 64).permute(1, 0, 2).contiguous().reshape(rows_, banks * 64)
        del data
        return t_

    w_cpu = w.detach().cpu()
    u_cpu = glu_up.detach().cpu() if glu else None
    rows = shard_bytes // 64
    grid = dev_mod.bank_grid(banks)
    spec = ttnn.ShardSpec(grid, (rows, 64), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    if mesh_split:
        if mesh_axis == "row":
            parts = [
                _pack_slice(w_cpu[:, r * k_local : (r + 1) * k_local], None)
                for r in range(n_chips)
            ]
        else:
            parts = [
                _pack_slice(
                    w_cpu[r * n_local : (r + 1) * n_local],
                    u_cpu[r * n_local : (r + 1) * n_local] if glu else None,
                )
                for r in range(n_chips)
            ]
        t_all = torch.cat(parts, dim=0)
        del parts
        w_dev = ttnn.from_torch(
            t_all,
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=mc,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
        )
        if banks * shard_bytes >= (4 << 20) and hasattr(ttnn, "synchronize_device"):
            ttnn.synchronize_device(device)
        del t_all
    elif n_chips > 1:
        t = _pack_slice(w_cpu, u_cpu)
        w_dev = ttnn.from_torch(
            t,
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=mc,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device),
        )
        del t
    else:
        t = _pack_slice(w_cpu, u_cpu)
        w_dev = ttnn.from_torch(
            t, dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc
        )
        del t
    return {
        "w": w_dev,
        "dtype": dtype,
        "tb": tb,
        "k": k_local,
        "n_out": n_local,
        "nt_out": nt_out,
        "nt_real": nt_real,
        "kt": kt,
        "sbw": sbw,
        "glu": glu,
        "banks": banks,
        "bank_nsb": bank_nsb,
        "bank_nt": bank_nt,
        "bank_t0": bank_t0,
        "bank_valid": bank_valid,
        "bytes": banks * shard_bytes,
        "mesh_split": mesh_split,
        "mesh_axis": mesh_axis if mesh_split else "none",
        "mesh_chips": n_chips,
    }


def _choose_kw(kt, sbw, tb, target_bytes=20480):
    """Largest divisor of kt whose chunk size KW * SBW * TB <= target_bytes (at least 1)."""
    best = 1
    for d in range(1, kt + 1):
        if kt % d == 0 and d * sbw * tb <= target_bytes:
            best = d
    return best


def _choose_config(device, packed, m_rows, has_res, out32, cpb, kw, ring, share, has_res2=False):
    banks = packed["banks"]
    bank_nsb = packed["bank_nsb"]
    kt = packed["kt"]
    sbw = packed["sbw"]
    tb = packed["tb"]
    glu = packed["glu"]
    out_sbw = sbw // 2 if glu else sbw
    out_tb = FP32_TILE if out32 else BF_TILE

    mt_all = math.ceil(m_rows / TILE)
    g = device.compute_with_storage_grid_size()
    max_cores = g.x * g.y
    max_cpb_hw = max(1, max_cores // banks)

    if mt_all == 1:
        mt = 1
        if cpb is None:
            cap = min(MAX_DECODE_CPB, max_cpb_hw, bank_nsb)
            if glu and bank_nsb >= 12 and 4 <= cap:
                cpb = 4
            else:
                div = [c for c in range(cap, 0, -1) if bank_nsb % c == 0]
                if div and div[0] >= max(2, cap - 2):
                    cpb = div[0]
                else:
                    # Pick smallest cpb in [min(4,cap)..cap] that minimizes ceil(bank_nsb / cpb)
                    cands = list(range(min(4, cap), cap + 1))
                    cpb = min(cands, key=lambda c: (math.ceil(bank_nsb / c), c))
        else:
            cpb = max(1, min(int(cpb), bank_nsb, max_cpb_hw))
        m_groups = 1
    else:
        mt = min(mt_all, 8 // sbw)
        n_passes = math.ceil(mt_all / mt)
        if cpb is None:
            cap = min(MAX_PREFILL_CPB, bank_nsb, max_cpb_hw)
            if n_passes > 1:
                best = None
                for c_try in range(1, cap + 1):
                    mg = min(n_passes, max(1, max_cores // (banks * c_try)))
                    score = (mg * c_try, mg, -math.ceil(bank_nsb / c_try))
                    if best is None or score > best[0]:
                        best = (score, c_try)
                cpb = best[1]
            else:
                cpb = min(bank_nsb, max_cpb_hw)
        else:
            cpb = max(1, min(int(cpb), bank_nsb, max_cpb_hw))
        m_groups = min(n_passes, max(1, max_cores // (banks * cpb)))

    if kw is None:
        kw = _choose_kw(kt, sbw, tb)
        # Prefer >= 2 chunks so dual-RISC split can run
        if kt // kw < 2 and kw > 1:
            for d in range(kw - 1, 0, -1):
                if kt % d == 0 and kt // d >= 2:
                    kw = d
                    break
    if kt % kw != 0:
        raise ValueError(f"fast_linear: kw={kw} does not divide kt={kt}")

    chunks = kt // kw
    sa = 0 if (chunks < 2 or share >= 0.999) else dev_mod.split_arg(True, share)
    # Effective split share (needed for deadlock-free XCH when x_stream=1)
    if sa == 0:
        min_side = 1.0
    elif sa == 1:
        min_side = 0.5
    else:
        p = (sa >> 24) & 0x3F
        nw = bin(sa & 0xFFFFFF).count("1")
        min_side = min(nw / p, (p - nw) / p)

    l1_limit = _l1_limit(device)
    max_n_sb = math.ceil(bank_nsb / cpb)
    res_x_env = os.environ.get("TENSIX_FAST_LINEAR_RESIDENT_X", "0").strip() == "1"
    x_stream = 0 if (res_x_env and mt == 1 and max_n_sb > 1) else 1

    def _l1_bytes(r_, kw_, xs_):
        ch_ = kt // kw_
        wch_ = r_ + 1
        xch_ = (math.ceil(r_ / min_side) + 2) if (xs_ and sa != 0) else (r_ + 2)
        out_d_ = min(max_n_sb, max(8, math.ceil((r_ + 2) / max(1, ch_)) + 4))
        bx = (xch_ * mt * kw_ * BF_TILE) if xs_ else (kt * BF_TILE)
        bw = (2 if sa != 0 else 1) * wch_ * kw_ * sbw * tb
        br = ((2 if has_res2 else 1) * max_n_sb * mt * sbw * BF_TILE) if has_res else 0
        bo = out_d_ * mt * out_sbw * out_tb
        return bx + bw + br + bo, wch_, xch_, out_d_

    # Step down x_stream / ring / kw if needed to fit L1
    dec_ring_env = os.environ.get("TENSIX_FAST_LINEAR_DECODE_RING", "").strip()
    def_ring = int(dec_ring_env) if (mt == 1 and dec_ring_env.isdigit()) else (1 if mt == 1 else 3)
    cur_ring = max(1, min(int(def_ring if ring is None else ring), 6))
    cur_kw = kw
    cur_xs = x_stream
    tot, wch, xch, out_d = _l1_bytes(cur_ring, cur_kw, cur_xs)
    if tot > l1_limit and cur_xs == 0:
        cur_xs = 1
        tot, wch, xch, out_d = _l1_bytes(cur_ring, cur_kw, cur_xs)
    while tot > l1_limit and cur_ring > 1:
        cur_ring -= 1
        tot, wch, xch, out_d = _l1_bytes(cur_ring, cur_kw, cur_xs)
    while tot > l1_limit and cur_kw > 1:
        nxt = max((d for d in range(1, cur_kw) if kt % d == 0), default=1)
        if nxt == cur_kw:
            break
        cur_kw = nxt
        tot, wch, xch, out_d = _l1_bytes(cur_ring, cur_kw, cur_xs)
    if tot > l1_limit:
        raise ValueError(f"fast_linear: L1 overflow ({tot} > {l1_limit}) for kt={kt}, sbw={sbw}, mt={mt}")

    return {
        "cpb": cpb,
        "mt": mt,
        "m_groups": m_groups,
        "kw": cur_kw,
        "ring": cur_ring,
        "wch": wch,
        "xch": xch,
        "x_stream": cur_xs,
        "sa": sa,
        "out_d": out_d,
        "max_n_sb": max_n_sb,
    }




def unpack_weight(packed):
    """Read back a packed fast_linear weight from DRAM to float32 [n_out, k_dim] (non-GLU)."""
    if packed.get("glu"):
        raise ValueError("fast_linear.unpack_weight does not unpack GLU-fused weights")
    banks = packed["banks"]
    kt, sbw, bank_nsb = packed["kt"], packed["sbw"], packed["bank_nsb"]
    n_out, k_dim = packed["n_out"], packed["k"]
    dtype, tb = packed["dtype"], packed["tb"]
    raw = ttnn.to_torch(packed["w"]).reshape(-1, banks, 64).permute(1, 0, 2).reshape(banks, -1)
    tiles = raw.reshape(banks, bank_nsb, kt, sbw, tb).permute(2, 0, 1, 3, 4).reshape(kt, banks * bank_nsb * sbw, tb)
    nt = packed["nt_out"]
    tiles = tiles[:, :nt, :].contiguous()
    if dtype == ttnn.bfloat16:
        bf = tiles.view(torch.bfloat16).reshape(kt, nt, 2, 2, FACE, FACE).permute(1, 3, 5, 0, 2, 4)
        return bf.reshape(nt * TILE, k_dim)[:n_out].float()
    head = tiles[..., :64].to(torch.int32)
    body = tiles[..., 64:]
    if dtype == ttnn.bfloat4_b:
        code = torch.stack([body & 15, body >> 4], dim=-1).reshape(kt, nt, 64, FACE).to(torch.int32)
        mag = (code & 7).float()
        sgn = torch.where((code & 8) != 0, -1.0, 1.0)
        shift = 129
    else:
        code = body.reshape(kt, nt, 64, FACE).to(torch.int32)
        mag = (code & 127).float()
        sgn = torch.where((code & 128) != 0, -1.0, 1.0)
        shift = 133
    val = sgn * mag * torch.exp2((head - shift).float()).unsqueeze(-1)
    val = val.reshape(kt, nt, 2, 2, FACE, FACE).permute(1, 3, 5, 0, 2, 4).reshape(nt * TILE, k_dim)
    return val[:n_out]

def _choose_prefill_config(device, packed, chunk_mt, has_res, out32, fidelity="hifi4"):
    """Select (cpb, m_groups, mt_sub, m_subs, s_grp, kw) for L1-acc K-chunked prefill."""
    banks = packed["banks"]
    bank_nsb = packed["bank_nsb"]
    kt = packed["kt"]
    sbw = packed["sbw"]
    tb = packed["tb"]
    glu = packed["glu"]
    w_dtype = packed["dtype"]
    out_sbw = sbw // 2 if glu else sbw
    out_tb = FP32_TILE if out32 else BF_TILE

    mt_sub = (4 // sbw) if w_dtype == ttnn.bfloat4_b else (8 // sbw)
    if chunk_mt < 2 * mt_sub:
        mt_sub = 4 // sbw
    m_subs_all = math.ceil(chunk_mt / mt_sub)
    if kt < 2 or m_subs_all < 2 or bank_nsb < 2:
        return None

    g = device.compute_with_storage_grid_size()
    max_cores = g.x * g.y
    l1_limit = _l1_limit(device)

    kw_cands = [d for d in (16, 8, 4, 2, 1) if kt % d == 0 and kt // d >= 2]
    if not kw_cands:
        kw_cands = [d for d in range(min(16, kt // 2), 0, -1) if kt % d == 0]
    if not kw_cands:
        return None

    op_ratio = (
        COMPUTE_TO_BYTE_BFP4
        if (w_dtype == ttnn.bfloat4_b or fidelity == "hifi3")
        else COMPUTE_TO_BYTE_OTHER
    )
    total_ops = 2.0 * (m_subs_all * mt_sub * TILE) * packed["k"] * (packed["nt_real"] * TILE)
    w_bytes_total = banks * bank_nsb * kt * sbw * tb
    x_bytes_total = (m_subs_all * mt_sub) * kt * BF_TILE

    best = None
    max_mg = min(m_subs_all, 8 if bank_nsb <= 3 else 4, max(1, max_cores // banks))
    for m_groups in range(1, max_mg + 1):
        m_subs = math.ceil(m_subs_all / m_groups)
        m_blk = m_subs * mt_sub
        max_cpb = min(bank_nsb, max_cores // (banks * m_groups))
        if max_cpb < 1:
            continue
        for cpb in range(1, max_cpb + 1):
            n_sb_c = math.ceil(bank_nsb / cpb)
            cores = banks * cpb * m_groups
            for s_grp in range(1, min(n_sb_c, 6) + 1):
                acc_bytes = (s_grp * m_subs) * mt_sub * sbw * FP32_TILE
                out_bytes = 2 * mt_sub * out_sbw * out_tb
                res_bytes = (2 * mt_sub * sbw * BF_TILE) if has_res else 0
                fixed = acc_bytes + out_bytes + res_bytes
                if fixed >= l1_limit:
                    continue
                kw_fit = None
                for kw in kw_cands:
                    x_bytes = 2 * m_blk * kw * BF_TILE
                    w_bytes = 2 * s_grp * kw * sbw * tb
                    if fixed + x_bytes + w_bytes <= l1_limit:
                        kw_fit = kw
                        break
                if kw_fit is None:
                    continue
                n_s_passes = math.ceil(n_sb_c / s_grp)
                dram_bytes = m_groups * w_bytes_total + (banks * cpb * n_s_passes) * x_bytes_total
                bank_pen = 1.0 + 0.12 * max(0, cpb * m_groups - 4)
                io_cost = dram_bytes * bank_pen
                reload_factor = 1.0 + (0.25 / kw_fit)
                work_ratio = (cpb * n_sb_c / bank_nsb) * (m_groups * m_subs / m_subs_all)
                compute_cost = (total_ops * work_ratio * reload_factor) / (cores * op_ratio)
                est_cost = max(io_cost, compute_cost) + 0.05 * min(io_cost, compute_cost)
                cand = (est_cost, -kw_fit, cpb, m_groups, m_subs, s_grp, kw_fit)
                if best is None or cand < best:
                    best = cand

    if best is None:
        return None
    _, _, cpb, m_groups, m_subs, s_grp, kw_fit = best
    return {
        "cpb": cpb,
        "m_groups": m_groups,
        "mt_sub": mt_sub,
        "m_subs": m_subs,
        "m_blk": m_subs * mt_sub,
        "s_grp": s_grp,
        "kw": kw_fit,
    }


def _matmul_prefill(
    device,
    x4,
    packed,
    y,
    residual,
    *,
    fidelity,
    glu_act,
    out32,
    max_req,
):
    """Run K-chunked M-blocked L1-acc prefill in <=16-tile (512-row) chunks."""
    m_rows = int(x4.shape[-2])
    mt_all = math.ceil(m_rows / TILE)
    banks = packed["banks"]
    bank_nsb = packed["bank_nsb"]
    bank_t0 = packed["bank_t0"]
    bank_valid = packed["bank_valid"]
    kt = packed["kt"]
    sbw = packed["sbw"]
    tb = packed["tb"]
    w_dtype = packed["dtype"]
    glu = packed["glu"]
    nt_out = packed["nt_out"]
    out_sbw = sbw // 2 if glu else sbw
    out_dtype = ttnn.float32 if out32 else ttnn.bfloat16
    out_tb = FP32_TILE if out32 else BF_TILE

    eff_fid = "hifi3" if (w_dtype == ttnn.bfloat4_b and fidelity == "hifi4") else fidelity
    math_fid = dev_mod.FIDELITY[eff_fid]

    w_addr = packed["w"].buffer_address()
    x_addr = x4.buffer_address()
    y_addr = y.buffer_address()
    res_t = residual if residual is not None else y
    r_addr = residual.buffer_address() if residual is not None else 0
    ios = [x4, packed["w"], y] + ([residual] if residual is not None else [])

    chunk_plan = []
    for m0 in range(0, mt_all, 16):
        chunk_mt = min(16, mt_all - m0)
        cfg = _choose_prefill_config(device, packed, chunk_mt, residual is not None, out32, fidelity)
        if cfg is None:
            return False
        chunk_plan.append((m0, chunk_mt, cfg))

    for m0, chunk_mt, cfg in chunk_plan:

        cpb = cfg["cpb"]
        m_groups = cfg["m_groups"]
        mt_sub = cfg["mt_sub"]
        m_subs = cfg["m_subs"]
        m_blk = cfg["m_blk"]
        s_grp = cfg["s_grp"]
        kw = cfg["kw"]

        all_slots = []
        core_banks = []
        base_s, extra_s = divmod(bank_nsb, cpb)
        for mg in range(m_groups):
            mt0 = m0 + mg * m_blk
            mt_valid = max(0, min(m_blk, m0 + chunk_mt - mt0))
            if mt_valid == 0:
                continue
            for b in range(banks):
                sb_cursor = 0
                for c_idx in range(cpb):
                    n_sb_c = base_s + (1 if c_idx < extra_s else 0)
                    if n_sb_c == 0:
                        continue
                    t0_c = bank_t0[b] + sb_cursor * sbw
                    nv_c = max(0, min(n_sb_c * sbw, bank_valid[b] - sb_cursor * sbw))
                    out_col0 = (t0_c // 2) if glu else t0_c
                    nv_out = (nv_c // 2) if glu else nv_c
                    w_off = sb_cursor * kt * sbw * tb
                    all_slots.append((b, w_off, n_sb_c, out_col0, nv_out, mt0, mt_valid))
                    core_banks.append(b)
                    sb_cursor += n_sb_c

        coords = list(dev_mod.place(device, core_banks, sharded=True))
        vcs = dev_mod.read_vcs([(c, (b,)) for c, b in zip(coords, core_banks)])
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])

        key = (
            dev_mod.cache_device_id(device),
            kt,
            kw,
            sbw,
            mt_sub,
            m_subs,
            s_grp,
            tb,
            max_req,
            int(glu),
            int(glu_act) if glu else 0,
            int(residual is not None),
            int(out32),
            eff_fid,
            len(all_slots),
            str(x4.memory_config()),
            str(y.dtype),
            str(y.memory_config()),
            str(res_t.memory_config()) if residual is not None else "",
            tuple((s[0], s[2]) for s in all_slots),
        )

        prog = _PF_PROGRAMS.get(key)
        if prog is None:
            cbs = [
                _cb(crs, 0, ttnn.bfloat16, BF_TILE, 2 * m_blk * kw),
                _cb(crs, 1, w_dtype, tb, 2 * s_grp * kw * sbw),
                _cb(crs, 2, ttnn.float32, FP32_TILE, (s_grp * m_subs) * mt_sub * sbw),
                _cb(crs, 16, out_dtype, out_tb, 2 * mt_sub * out_sbw),
            ]
            if residual is not None:
                cbs.append(_cb(crs, 8, ttnn.bfloat16, BF_TILE, 2 * mt_sub * sbw))

            ct_r = [kt, kw, s_grp, m_blk] + list(ttnn.TensorAccessorArgs(x4).get_compile_time_args())
            ct_w = (
                [kt, kw, sbw, mt_sub, m_subs, s_grp, tb, max_req, int(glu), int(residual is not None)]
                + list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(res_t).get_compile_time_args())
            )
            ct_c = [
                kt,
                kw,
                sbw,
                mt_sub,
                m_subs,
                s_grp,
                int(glu),
                int(glu_act) if glu else 0,
                int(residual is not None),
                int(out32),
            ]

            rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for idx_c, (c, vc, (b, w_off, n_sb_c, out_col0, nv_out, mt0, mt_valid)) in enumerate(
                zip(coords, vcs, all_slots)
            ):
                rd[c.x][c.y] = [x_addr, n_sb_c, mt0, mt_valid, idx_c]
                wr[c.x][c.y] = [
                    y_addr,
                    nt_out,
                    out_col0,
                    nv_out,
                    mt0,
                    mt_valid,
                    w_addr,
                    b,
                    w_off,
                    n_sb_c,
                    vc,
                    r_addr,
                ]
                cp[c.x][c.y] = [n_sb_c]

            ccfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=math_fid,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=(mt_sub * sbw > 4),
            )
            ccfg.unpack_to_dest_mode = [
                ttnn.UnpackToDestMode.UnpackToDestFp32 if i == 2 else ttnn.UnpackToDestMode.Default
                for i in range(64)
            ]
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=_source("fast_linear_prefill_reader.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=crs,
                        compile_time_args=ct_r,
                        runtime_args=rd,
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("fast_linear_prefill_writer.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=crs,
                        compile_time_args=ct_w,
                        runtime_args=wr,
                        config=ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("fast_linear_prefill_compute.cpp"),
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
            _PF_PROGRAMS[key] = prog
        else:
            rd = prog.kernels[0].runtime_args
            wr = prog.kernels[1].runtime_args
            cp = prog.kernels[2].runtime_args
            for c, (b, w_off, n_sb_c, out_col0, nv_out, mt0, mt_valid) in zip(coords, all_slots):
                ra = rd[c.x][c.y]
                ra[0], ra[1], ra[2], ra[3] = x_addr, n_sb_c, mt0, mt_valid
                wa = wr[c.x][c.y]
                wa[0], wa[1], wa[2], wa[3], wa[4], wa[5], wa[6], wa[7], wa[8], wa[9], wa[11] = (
                    y_addr,
                    nt_out,
                    out_col0,
                    nv_out,
                    mt0,
                    mt_valid,
                    w_addr,
                    b,
                    w_off,
                    n_sb_c,
                    r_addr,
                )
                cp[c.x][c.y][0] = n_sb_c

        ttnn.generic_op(ios, prog)
    return True


def _fix_mesh_topology(y, packed):
    if packed.get("mesh_split") and hasattr(y, "update_tensor_topology"):
        coords = y.tensor_topology().mesh_coords()
        if packed.get("mesh_axis") == "row":
            placement = ttnn.PlacementReplicate()
        else:
            placement = ttnn.PlacementShard(len(y.shape) - 1)
        y.update_tensor_topology(
            ttnn.TensorTopology(ttnn.MeshShape([len(coords)]), [placement], coords)
        )


def matmul(
    x,
    packed,
    *,
    fidelity="hifi4",
    glu_act=0,
    residual=None,
    residual2=None,
    memory_config=None,
    out32=False,
    out=None,
    cpb=None,
    kw=None,
    ring=None,
    share=0.50,
    max_req=16384,
    xrows=None,
    scale_tensor=None,
    scale_col=0,
    dense_out=False,
):
    """Run subblock-major TRID-ring linear op: y = x @ W (+ residual) or GLU(x @ [gate|up])."""
    device = x.device()
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"fast_linear: x must be bfloat16 TILE, got {x.dtype} {x.layout}")
    if int(x.shape[-1]) != packed["k"]:
        raise ValueError(f"fast_linear: x dim {x.shape[-1]} != packed k {packed['k']}")

    glu = packed["glu"]
    has_scale = scale_tensor is not None
    if has_scale and not glu:
        raise ValueError("fast_linear: scale_tensor requires GLU weight")
    if has_scale and (scale_tensor.dtype != ttnn.bfloat16 or scale_tensor.layout != ttnn.TILE_LAYOUT):
        raise ValueError("fast_linear: scale_tensor must be bfloat16 TILE")
    if (glu or glu_act == 2) and residual is not None:
        raise ValueError("fast_linear: GLU/relu2 and residual cannot be combined")
    if residual is not None:
        if residual.dtype != ttnn.bfloat16 or residual.layout != ttnn.TILE_LAYOUT:
            raise ValueError("fast_linear: residual must be bfloat16 TILE")
        if residual.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError("fast_linear: residual must be INTERLEAVED")
    has_res2 = residual2 is not None
    if has_res2:
        if residual is None or glu or out32:
            raise ValueError("fast_linear: residual2 requires residual, non-GLU, and bf16 output")
        if residual2.dtype != ttnn.bfloat16 or residual2.layout != ttnn.TILE_LAYOUT:
            raise ValueError("fast_linear: residual2 must be bfloat16 TILE")
        if residual2.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError("fast_linear: residual2 must be INTERLEAVED")

    x_in = x
    x_tmp = None
    if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        x_tmp = x_in = ttnn.sharded_to_interleaved(x, ttnn.L1_MEMORY_CONFIG)
    if len(x_in.shape) != 4 or x_in.shape[0] != 1 or x_in.shape[1] != 1:
        rows_flat = math.prod(tuple(x_in.shape)[:-1])
        x4 = ttnn.reshape(x_in, (1, 1, rows_flat, packed["k"]))
    else:
        x4 = x_in

    m_rows = int(x4.shape[-2])
    mt_all = math.ceil(m_rows / TILE)
    n_out = packed["n_out"]
    nt_out = packed["nt_out"]
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG

    use_dense_out = bool(dense_out)
    if use_dense_out:
        if mt_all != 1 or out32 or out is not None:
            raise ValueError("fast_linear: dense_out requires single-tile M, bf16 output, and out=None")
        if mc.buffer_type != ttnn.BufferType.L1 or mc.is_sharded():
            raise ValueError("fast_linear: dense_out requires L1 interleaved memory_config")
        np_out = (nt_out + 31) // 32
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, TILE, np_out * TILE]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            device,
            mc,
        )
    else:
        y = out
        want_dt = ttnn.float32 if out32 else ttnn.bfloat16
        if y is None:
            y = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, m_rows, n_out]),
                want_dt,
                ttnn.TILE_LAYOUT,
                device,
                mc,
            )
        else:
            if y.dtype != want_dt or y.layout != ttnn.TILE_LAYOUT:
                raise ValueError(f"fast_linear: out must be {want_dt} TILE, got {y.dtype} {y.layout}")
            if tuple(int(d) for d in y.shape) != (1, 1, m_rows, n_out):
                raise ValueError(f"fast_linear: out shape {tuple(y.shape)} != (1, 1, {m_rows}, {n_out})")

    if mt_all >= 2 and packed["kt"] >= 2 and cpb is None and kw is None and (glu or glu_act == 0) and not has_scale and not has_res2:
        if _matmul_prefill(
            device,
            x4,
            packed,
            y,
            residual,
            fidelity=fidelity,
            glu_act=glu_act,
            out32=out32,
            max_req=max_req,
        ):
            _fix_mesh_topology(y, packed)
            if x_tmp is not None:
                ttnn.deallocate(x_tmp)
            if len(x.shape) != 4 and out is None:
                y = ttnn.reshape(y, [*tuple(x.shape)[:-1], n_out])
                _fix_mesh_topology(y, packed)
            return y

    # Bit-exact BFP4 HiFi4 -> HiFi3 promotion (SrcA_lo == 0 for 3-bit BFP4 mantissa)
    eff_fid = "hifi3" if (packed["dtype"] == ttnn.bfloat4_b and fidelity == "hifi4") else fidelity
    math_fid = dev_mod.FIDELITY[eff_fid]

    cfg = _choose_config(
        device, packed, m_rows, residual is not None, out32, cpb, kw, ring, share, has_res2=has_res2
    )
    if has_res2 and cfg["mt"] * packed["sbw"] > 7:
        raise ValueError(f"fast_linear: residual2 requires mt*sbw<=7, got {cfg["mt"] * packed["sbw"]}")
    use_cpb = cfg["cpb"]
    mt = cfg["mt"]
    m_groups = cfg["m_groups"]
    use_kw = cfg["kw"]
    use_ring = cfg["ring"]
    wch = cfg["wch"]
    xch = cfg["xch"]
    x_stream = cfg["x_stream"]
    sa = cfg["sa"]
    out_d = cfg["out_d"]
    max_n_sb = cfg["max_n_sb"]

    banks = packed["banks"]
    bank_nsb = packed["bank_nsb"]
    kt = packed["kt"]
    sbw = packed["sbw"]
    tb = packed["tb"]
    w_dtype = packed["dtype"]
    out_sbw = sbw // 2 if glu else sbw
    out_dtype = ttnn.float32 if out32 else ttnn.bfloat16
    out_tb = FP32_TILE if out32 else BF_TILE
    xrows = (2 if xrows is None else int(xrows)) if (mt == 1 and m_rows == 1) else 0
    if glu or glu_act == 2:
        glu_iter = 2 if (mt == 1 and m_rows == 1) else (min(8, 2 * math.ceil(m_rows / 4)) if m_rows <= 16 else 0)
    else:
        glu_iter = 0

    # Per-bank subblock split across use_cpb cores (flexible ±1, zero padding waste)
    base_sb, rem_sb = divmod(bank_nsb, use_cpb)
    sb_bytes = kt * sbw * tb
    unit_slots = []  # (bank, w_off, n_sb_c, out_col0, nv_out)
    for b in range(banks):
        t0 = packed["bank_t0"][b]
        nv_bank = packed["bank_valid"][b]
        for j in range(use_cpb):
            n_sb_c = base_sb + (1 if j < rem_sb else 0)
            if n_sb_c == 0:
                continue
            sb0 = j * base_sb + min(j, rem_sb)
            w_off = sb0 * sb_bytes
            col_t0 = t0 + sb0 * sbw
            nv_c = max(0, min(n_sb_c * sbw, nv_bank - sb0 * sbw))
            if glu:
                unit_slots.append((b, w_off, n_sb_c, col_t0 // 2, nv_c // 2))
            else:
                unit_slots.append((b, w_off, n_sb_c, col_t0, nv_c))

    n_passes = math.ceil(mt_all / mt)
    res_t = residual if residual is not None else y
    res2_t = residual2 if has_res2 else res_t
    sc_t = scale_tensor if has_scale else x4
    ios = (
        [x4, packed["w"], y]
        + ([residual] if residual is not None else [])
        + ([residual2] if has_res2 else [])
        + ([scale_tensor] if has_scale else [])
    )
    w_addr = packed["w"].buffer_address()
    x_addr = x4.buffer_address()
    y_addr = y.buffer_address()
    r_addr = residual.buffer_address() if residual is not None else 0
    r2_addr = residual2.buffer_address() if has_res2 else 0
    sc_addr = scale_tensor.buffer_address() if has_scale else 0
    sc_col_i = int(scale_col) if has_scale else 0

    for p0 in range(0, n_passes, m_groups):
        active_mg = min(m_groups, n_passes - p0)
        all_slots = []
        core_banks = []
        for mg in range(active_mg):
            mt0 = (p0 + mg) * mt
            mt_valid = min(mt, mt_all - mt0)
            for b, w_off, n_sb_c, out_col0, nv_out in unit_slots:
                all_slots.append((b, w_off, n_sb_c, out_col0, nv_out, mt0, mt_valid))
                core_banks.append(b)

        coords = list(dev_mod.place(device, core_banks, sharded=True))
        vcs = dev_mod.read_vcs([(c, (b,)) for c, b in zip(coords, core_banks)])

        key = (
            dev_mod.cache_device_id(device),
            kt,
            use_kw,
            sbw,
            mt,
            tb,
            sa,
            use_ring,
            wch,
            xch,
            x_stream,
            xrows,
            int(glu),
            int(glu_act) if (glu or glu_act == 2) else 0,
            glu_iter,
            int(residual is not None),
            int(has_res2),
            int(out32),
            int(use_dense_out),
            int(has_scale),
            eff_fid,
            use_cpb,
            banks,
            bank_nsb,
            active_mg,
            out_d,
            max_req,
            str(x4.memory_config()),
            str(y.dtype),
            str(y.memory_config()),
            str(residual.memory_config()) if residual is not None else "",
            str(residual2.memory_config()) if has_res2 else "",
            str(scale_tensor.memory_config()) if has_scale else "",
        )
        prog = _PROGRAMS.get(key)
        if prog is None:
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
            ch_tiles = use_kw * sbw
            x_pages = (xch * mt * use_kw) if x_stream else kt
            cbs = [
                _cb(crs, 0, ttnn.bfloat16, BF_TILE, x_pages),
                _cb(crs, 1, w_dtype, tb, wch * ch_tiles),
                _cb(crs, 16, out_dtype, out_tb, out_d * mt * out_sbw),
            ]
            if sa != 0:
                cbs.append(_cb(crs, 4, w_dtype, tb, wch * ch_tiles))
            if residual is not None:
                cbs.append(_cb(crs, 8, ttnn.bfloat16, BF_TILE, max_n_sb * mt * sbw))
            if has_res2:
                cbs.append(_cb(crs, 9, ttnn.bfloat16, BF_TILE, max_n_sb * mt * sbw))
            if has_scale:
                cbs.append(_cb(crs, 5, ttnn.bfloat16, BF_TILE, 1))

            x_dram = int(x4.memory_config().buffer_type == ttnn.BufferType.DRAM)
            ct_r = (
                [kt, use_kw, sbw, mt, tb, sa, use_ring, wch, max_req, x_stream, xrows, xch, int(has_scale), x_dram]
                + list(ttnn.TensorAccessorArgs(x4).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(sc_t).get_compile_time_args())
            )
            y_ilv = y.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            if use_dense_out:
                y_mode = 3
            else:
                y_mode = (2 if y.memory_config().buffer_type == ttnn.BufferType.DRAM else 1) if y_ilv else 0
            res_dram = int(res_t.memory_config().buffer_type == ttnn.BufferType.DRAM)
            res2_dram = int(res2_t.memory_config().buffer_type == ttnn.BufferType.DRAM)
            ct_w = (
                [
                    kt,
                    use_kw,
                    sbw,
                    mt,
                    tb,
                    sa,
                    use_ring,
                    wch,
                    max_req,
                    int(glu),
                    int(residual is not None),
                    int(has_res2),
                    y_mode,
                    res_dram,
                    res2_dram,
                    int(out32),
                ]
                + list(ttnn.TensorAccessorArgs(y).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(res_t).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(res2_t).get_compile_time_args())
            )
            ct_c = [
                kt,
                use_kw,
                sbw,
                mt,
                sa,
                x_stream,
                int(glu),
                int(glu_act) if (glu or glu_act == 2) else 0,
                glu_iter,
                int(residual is not None),
                int(out32),
                int(has_scale),
                int(has_res2),
            ]

            rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for c, vc, (b, w_off, n_sb_c, out_col0, nv_out, mt0, mt_valid) in zip(coords, vcs, all_slots):
                rd[c.x][c.y] = [x_addr, w_addr, b, w_off, n_sb_c, mt0, mt_valid, vc] + ([sc_addr, sc_col_i] if has_scale else [])
                wr[c.x][c.y] = [
                    y_addr,
                    nt_out,
                    out_col0,
                    nv_out,
                    mt0,
                    mt_valid,
                    w_addr,
                    b,
                    w_off,
                    n_sb_c,
                    vc,
                    r_addr,
                    r2_addr,
                ]
                cp[c.x][c.y] = [n_sb_c]

            ccfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=math_fid,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                dst_full_sync_en=((mt * sbw + (1 if has_res2 else 0)) > 4),
            )
            prog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=_source("fast_linear_reader.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=crs,
                        compile_time_args=ct_r,
                        runtime_args=rd,
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("fast_linear_writer.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=crs,
                        compile_time_args=ct_w,
                        runtime_args=wr,
                        config=ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("fast_linear_compute.cpp"),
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
            for c, (b, w_off, n_sb_c, out_col0, nv_out, mt0, mt_valid) in zip(coords, all_slots):
                ra = rd[c.x][c.y]
                ra[0], ra[1], ra[2], ra[3], ra[4], ra[5], ra[6] = (
                    x_addr,
                    w_addr,
                    b,
                    w_off,
                    n_sb_c,
                    mt0,
                    mt_valid,
                )
                if has_scale:
                    ra[8], ra[9] = sc_addr, sc_col_i
                wa = wr[c.x][c.y]
                wa[0], wa[1], wa[2], wa[3], wa[4], wa[5], wa[6], wa[7], wa[8], wa[9], wa[11], wa[12] = (
                    y_addr,
                    nt_out,
                    out_col0,
                    nv_out,
                    mt0,
                    mt_valid,
                    w_addr,
                    b,
                    w_off,
                    n_sb_c,
                    r_addr,
                    r2_addr,
                )
                cp[c.x][c.y][0] = n_sb_c

        ttnn.generic_op(ios, prog)

    _fix_mesh_topology(y, packed)
    if x_tmp is not None:
        ttnn.deallocate(x_tmp)
    if not use_dense_out and len(x.shape) != 4 and out is None:
        y = ttnn.reshape(y, [*tuple(x.shape)[:-1], n_out])
        _fix_mesh_topology(y, packed)
    return y
