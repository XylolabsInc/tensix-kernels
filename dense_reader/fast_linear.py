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
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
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
MAX_CB_BYTES = 1_499_136
MAX_DECODE_CPB = 6
COMPUTE_TO_BYTE_BFP4 = 2.25
COMPUTE_TO_BYTE_OTHER = 1.625

_PROGRAMS = {}
_PF_PROGRAMS = {}
_TP4 = ContextVar("fast_linear_tp4", default=None)


def tp4_decode_scope():
    """Pin an admitted model's linear tuning and give it its own descriptors."""
    tuning = (
        os.environ.get("TENSIX_FAST_LINEAR_RESIDENT_X", "0").strip() == "1",
        os.environ.get("TENSIX_FAST_LINEAR_DECODE_RING", "").strip(),
        {},
    )

    @contextmanager
    def scope():
        token = _TP4.set(tuning)
        try:
            yield
        finally:
            _TP4.reset(token)

    return scope


def _l1_limit(device, *, launch=False):
    """Bound static CBs by the low-address free span. Only offline planning may estimate it."""
    span = dev_mod.decode_span()
    if span is not None:
        return min(MAX_CB_BYTES, max(0, span - L1_MARGIN))
    try:
        view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
        free = int(view.largest_contiguous_bytes_free_per_bank)
    except (AttributeError, RuntimeError, TypeError) as exc:
        if launch:
            raise ValueError("fast_linear: live L1 allocator view required") from exc
        try:
            free = dev_mod.l1_free(device)
        except TypeError:
            free = None
        if free is None:
            return L1_FALLBACK
    else:
        # The largest free block can lie above a live tensor. Static CBs grow
        # from the bottom of the worker allocator and cannot use that hole.
        blocks = getattr(view, "block_table", ())
        if blocks:
            first = min(blocks, key=lambda row: int(row["address"]))
            free = min(free, int(first["size"]) if first["allocated"] == "no" else 0)
    return min(MAX_CB_BYTES, max(0, int(free) - L1_MARGIN))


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


def _check_tiles(name, tiles, shape):
    if tiles.dtype != torch.uint8 or tuple(tiles.shape) != shape:
        raise ValueError(
            f"fast_linear: {name} must be uint8 [KT, NT, tile bytes] {shape}, got {tiles.dtype} {tuple(tiles.shape)}"
        )


def pack_weight_tiles(device, tiles, dtype, **kwargs):
    """Pack a whole [KT, NT, tile bytes] weight directly, including on a mesh."""
    if tiles.ndim != 3:
        raise ValueError("fast_linear: expected a three-dimensional tile grid")
    return pack_weight(device, None, dtype, tiles=tiles, **kwargs)


def pack_weight(
    device,
    w,
    dtype,
    *,
    tiles=None,
    glu_tiles=None,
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

    mesh_axis="none" keeps the full weight on each chip of a mesh.

    tiles (and glu_tiles, for glu_up) are w's dtype tiles, uint8 [KT, NT, tile bytes], as an export
    stores them and _pack_tiles_nk makes them. They are then only put in bank order: w is not packed
    again, and the caller vouches that they hold w's values. With tiles alone, w can be None.
    """
    if dtype not in TILE_BYTES:
        raise ValueError(f"fast_linear: unsupported dtype {dtype!r}")
    if w is None and tiles is not None:
        k_dim, n_out = (int(s) * TILE for s in tiles.shape[:2])
    elif w.ndim == 2:
        n_out, k_dim = int(w.shape[0]), int(w.shape[1])
    else:
        raise ValueError(f"fast_linear: expected 2D weight, got {tuple(w.shape)}")
    if n_out <= 0 or k_dim <= 0 or k_dim % TILE:
        raise ValueError(f"fast_linear: shape {(n_out, k_dim)} needs positive out and in % 32 == 0")

    glu = glu_up is not None
    if glu:
        if tuple(glu_up.shape) != (n_out, k_dim):
            raise ValueError(f"fast_linear: glu_up shape {tuple(glu_up.shape)} != {(n_out, k_dim)}")

    if mesh_axis not in ("col", "row", "none"):
        raise ValueError(f"fast_linear: mesh_axis must be 'col', 'row', or 'none', got {mesh_axis!r}")
    if glu and mesh_axis == "row":
        raise ValueError("fast_linear: GLU cannot use mesh_axis='row'")
    n_chips = max(1, int(mesh_chips))
    if mesh_axis == "none":
        mesh_split = False
        k_local, n_local = k_dim, n_out
    elif mesh_axis == "row":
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

    if tiles is not None or glu_tiles is not None:
        if tiles is None or (glu_tiles is None) is glu:
            raise ValueError("fast_linear: a GLU weight needs both tiles and glu_tiles, any other weight tiles alone")
        shape = (k_dim // TILE, math.ceil(n_out / TILE), tb)
        _check_tiles("tiles", tiles, shape)
        if glu:
            _check_tiles("glu_tiles", glu_tiles, shape)
            tiles = torch.stack((tiles, glu_tiles), dim=2).flatten(1, 2)

    bank_nt_min = math.ceil(nt_real / banks)
    bank_nsb = max(1, math.ceil(bank_nt_min / sbw))
    bank_nt = bank_nsb * sbw
    shard_bytes = bank_nsb * kt * sbw * tb
    assert shard_bytes % 64 == 0, shard_bytes

    bank_t0 = [b * bank_nt for b in range(banks)]
    bank_valid = [max(0, min(bank_nt, nt_real - t0)) for t0 in bank_t0]

    def _pack_slice(w_sl, u_sl, tile_sl):
        data = torch.zeros((banks, shard_bytes), dtype=torch.uint8)
        src_dt = (
            w_sl.dtype
            if w_sl is not None and w_sl.dtype in (torch.bfloat16, torch.float32)
            else torch.float32
        )
        for b in range(banks):
            t0 = bank_t0[b]
            nv = bank_valid[b]
            if nv == 0:
                continue
            if tile_sl is not None:
                own = tile_sl[:, t0 : t0 + nv]
                if nv < bank_nt:  # the last bank's padding tiles are zero, as packing zeros gives
                    own = torch.nn.functional.pad(own, (0, 0, 0, bank_nt - nv))
                data[b] = own.reshape(kt, bank_nsb, sbw, tb).permute(1, 0, 2, 3).reshape(-1)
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
            packed = _pack_tiles_nk(sub, dtype)
            sb_tiles = packed.reshape(kt, bank_nsb, sbw, tb).permute(1, 0, 2, 3).contiguous()
            data[b] = sb_tiles.reshape(-1)
            del sub, packed, sb_tiles
        rows_ = shard_bytes // 64
        t_ = data.reshape(banks, rows_, 64).permute(1, 0, 2).contiguous().reshape(rows_, banks * 64)
        del data
        return t_

    w_cpu = w.detach().cpu() if tiles is None else None
    u_cpu = glu_up.detach().cpu() if glu and tiles is None else None
    rows = shard_bytes // 64
    grid = dev_mod.bank_grid(banks)
    spec = ttnn.ShardSpec(grid, (rows, 64), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    if mesh_split:
        if tiles is not None:
            dim = 0 if mesh_axis == "row" else 1
            parts = [_pack_slice(None, None, part) for part in tiles.chunk(n_chips, dim=dim)]
        elif mesh_axis == "row":
            parts = [
                _pack_slice(w_cpu[:, r * k_local : (r + 1) * k_local], None, None)
                for r in range(n_chips)
            ]
        else:
            parts = [
                _pack_slice(
                    w_cpu[r * n_local : (r + 1) * n_local],
                    u_cpu[r * n_local : (r + 1) * n_local] if glu else None,
                    None,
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
        t = _pack_slice(w_cpu, u_cpu, tiles)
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
        t = _pack_slice(w_cpu, u_cpu, tiles)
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


def _bank_widths(packed):
    """Number of subblocks with data in each bank, including a partial final one."""
    sbw = packed["sbw"]
    if "bank_valid" in packed:
        return tuple(math.ceil(v / sbw) for v in packed["bank_valid"])
    capacity = packed["bank_nsb"] * sbw
    tiles = packed["nt_real"]
    return tuple(math.ceil(min(capacity, tiles - col) / sbw) for col in range(0, tiles, capacity))


def _parts(widths, cpb):
    for b, width in enumerate(widths):
        base, extra = divmod(width, cpb)
        for j in range(min(cpb, width)):
            yield b, j * base + min(j, extra), base + (j < extra)


def _column_slots(packed, cpb):
    """Split valid weight subblocks. Each slot owns a contiguous output tile interval."""
    sbw = packed["sbw"]
    pair = 2 if packed["glu"] else 1
    sb_bytes = packed["kt"] * sbw * packed["tb"]
    for b, start, count in _parts(_bank_widths(packed), cpb):
        col = packed["bank_t0"][b] + start * sbw
        width = min(count * sbw, packed["bank_valid"][b] - start * sbw)
        yield b, start * sb_bytes, count, col // pair, width // pair


def _cb_bytes(specs):
    return sum(size * pages for _, _, size, pages in specs)


def _choose_config(
    device,
    packed,
    m_rows,
    has_res,
    out32,
    cpb,
    kw,
    ring,
    share,
    has_res2=False,
    has_scale=False,
    *,
    l1_limit=None,
):
    """Dst-only path. Rank work splits before fitting the TRID rings to the live budget."""
    widths = _bank_widths(packed)
    banks = sum(w > 0 for w in widths)
    bank_nsb = max(widths)
    kt = packed["kt"]
    sbw = packed["sbw"]
    tb = packed["tb"]
    glu = packed["glu"]
    out_sbw = sbw // 2 if glu else sbw
    out_tb = FP32_TILE if out32 else BF_TILE
    out_dtype = ttnn.float32 if out32 else ttnn.bfloat16

    mt_all = math.ceil(m_rows / TILE)
    g = dev_mod.worker_grid(device)
    max_cores = g.x * g.y
    if max_cores < banks or mt_all < 1:
        raise ValueError("fast_linear: need positive M and at least one worker per bank")
    max_cpb_hw = max_cores // banks
    cap = min(bank_nsb, max_cpb_hw)
    if cpb is not None:
        cpb = max(1, min(int(cpb), cap))
    if mt_all == 1:
        automatic = cpb is None
        if automatic:
            cap = min(MAX_DECODE_CPB, cap)
            if glu and bank_nsb >= 12 and 4 <= cap:
                cpb = 4
            else:
                div = [c for c in range(cap, 0, -1) if bank_nsb % c == 0]
                if div and div[0] >= max(2, cap - 2):
                    cpb = div[0]
                else:
                    cands = range(min(4, cap), cap + 1)
                    cpb = min(cands, key=lambda c: (math.ceil(bank_nsb / c), c))
        splits = [(0, 0, 0, cpb, 1, 1)]
        # Only try spreading the residual preload further if the normal decode
        # split cannot fit even its smallest rings.
        if automatic and has_res:
            for c in range(cpb + 1, min(max_cpb_hw, bank_nsb) + 1):
                splits.append((0, 0, 0, c, 1, 1))
    else:
        # Minimize the busiest worker's output tiles over all launches. Break ties
        # by preferring fewer launches, then fewer passes over the weights.
        splits = []
        n_workers = {}
        for c in range(1, min(max_cores, bank_nsb) + 1) if cpb is None else (cpb,):
            count = sum(min(c, w) for w in widths)
            if count > max_cores:
                break
            n_workers[c] = count
        for mt in range(1, min(mt_all, (8 - int(has_res2)) // sbw) + 1):
            passes = math.ceil(mt_all / mt)
            for c, workers in n_workers.items():
                groups = min(passes, max_cores // workers)
                waves = math.ceil(passes / groups)
                work = waves * mt * math.ceil(bank_nsb / c)
                splits.append((work, waves, passes, c, mt, groups))
        splits.sort()

    if kw is None:
        kw = _choose_kw(kt, sbw, tb)
        if kw == kt and kw > 1:
            kw = max(d for d in range(1, kw) if kt % d == 0)
    if kw <= 0 or kt % kw:
        raise ValueError(f"fast_linear: kw={kw} does not divide kt={kt}")

    sa = 0 if (kt == kw or share >= 0.999) else dev_mod.split_arg(True, share)
    if sa == 0:
        min_side = 1.0
    elif sa == 1:
        min_side = 0.5
    else:
        p = (sa >> 24) & 0x3F
        nw = (sa & 0xFFFFFF).bit_count()
        min_side = min(nw / p, (p - nw) / p)

    if l1_limit is None:
        l1_limit = _l1_limit(device)
    tuning = _TP4.get()
    if tuning is None:
        resident = os.environ.get("TENSIX_FAST_LINEAR_RESIDENT_X", "0").strip() == "1"
        dec_ring = os.environ.get("TENSIX_FAST_LINEAR_DECODE_RING", "").strip()
    else:
        resident, dec_ring, _ = tuning
    default = int(dec_ring) if mt_all == 1 and dec_ring.isdigit() else (1 if mt_all == 1 else 3)
    depth = max(1, min(int(default if ring is None else ring), 6))

    for _, _, _, c, mt, groups in splits:
        max_n_sb = math.ceil(bank_nsb / c)
        stream = not (resident and mt == 1 and max_n_sb > 1)
        r, width = depth, kw
        while True:
            wch = r + 1
            xch = math.ceil(r / min_side) + 2
            out_d = min(max_n_sb, max(8, math.ceil((r + 2) / (kt // width)) + 4))
            x_pages = xch * mt * width if stream else kt
            w_pages = wch * width * sbw
            specs = [
                (0, ttnn.bfloat16, BF_TILE, x_pages),
                (1, packed["dtype"], tb, w_pages),
                (16, out_dtype, out_tb, out_d * mt * out_sbw),
            ]
            if sa:
                specs.append((4, packed["dtype"], tb, w_pages))
            if has_res:
                specs.append((8, ttnn.bfloat16, BF_TILE, max_n_sb * mt * sbw))
            if has_res2:
                specs.append((9, ttnn.bfloat16, BF_TILE, max_n_sb * mt * sbw))
            if has_scale:
                specs.append((5, ttnn.bfloat16, BF_TILE, 1))
            total = _cb_bytes(specs)
            if total <= l1_limit:
                return {
                    "cpb": c,
                    "mt": mt,
                    "m_groups": groups,
                    "kw": width,
                    "ring": r,
                    "wch": wch,
                    "xch": xch,
                    "x_stream": int(stream),
                    "sa": sa,
                    "out_d": out_d,
                    "max_n_sb": max_n_sb,
                    "buffers": specs,
                    "l1_bytes": total,
                }
            if not stream:
                stream = True
            elif r > 1:
                r -= 1
            elif width > 1:
                width = max(d for d in range(1, width) if kt % d == 0)
            else:
                break
    raise ValueError(f"fast_linear: L1 overflow ({total} > {l1_limit}) for kt={kt}, sbw={sbw}")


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


@lru_cache(maxsize=256)
def _prefill_split(
    kt, sbw, tb, bank_widths, mt_all, mt_sub, out_sbw, out_tb, has_res, max_cores, limit, op_ratio
):
    """Rank legal M and N splits by estimated compute and input traffic.

    A pass owns m_blk rows of tiles. Within a pass each worker reuses X over
    s_grp subblocks of its bank. Price X per group, W per pass, and compute
    on the worker with the most subblocks in each wave of passes.
    """
    widths = [kw for kw in (16, 8, 4, 2, 1) if kt % kw == 0 and kt // kw >= 2]
    best = None
    w_per_pass = sum(bank_widths) * kt * sbw * tb
    # c16 drains one output subblock at a time. c8 seeds c2 before the first K chunk.
    fixed = 2 * mt_sub * (out_sbw * out_tb + has_res * sbw * BF_TILE)
    max_subs = min(math.ceil(mt_all / mt_sub), (limit - fixed) // (mt_sub * sbw * FP32_TILE))
    for cpb in range(1, min(max(bank_widths), max_cores) + 1):
        slots = [count for _, _, count in _parts(bank_widths, cpb)]
        if len(slots) > max_cores:
            break
        parallel = max_cores // len(slots)
        max_sb = max(slots)
        counts = Counter(slots)
        x_reads = {}
        for m_subs in range(1, max_subs + 1):
            m_blk = mt_sub * m_subs
            passes = math.ceil(mt_all / m_blk)
            if m_subs > 1 and math.ceil(mt_all / (m_blk - mt_sub)) == passes:
                continue  # Same pass count with more padding and no extra reuse.
            groups = min(parallel, passes)
            waves = math.ceil(passes / groups)
            compute = 2 * TILE**3 * kt * sbw * m_blk * max_sb * waves / op_ratio
            for s_grp in range(1, max_sb + 1):
                # c2 is a single FP32 ring. c0 and c1 are double buffered.
                acc = m_blk * sbw * s_grp * FP32_TILE
                per_kw = 2 * (m_blk * BF_TILE + s_grp * sbw * tb)
                fit = (limit - fixed - acc) // per_kw
                if fit < 1:
                    break
                kw = next(d for d in widths if d <= fit)
                if s_grp not in x_reads:
                    x_reads[s_grp] = sum(n * math.ceil(s / s_grp) for s, n in counts.items())
                bank_pen = 1.0 + 0.12 * max(0, cpb * groups - 4)
                traffic = passes * (w_per_pass + x_reads[s_grp] * m_blk * kt * BF_TILE) * bank_pen
                work = compute * (1.0 + 0.25 / kw)
                cost = max(traffic, work) + 0.05 * min(traffic, work)
                candidate = (cost, waves, -kw, cpb, groups, m_subs, s_grp)
                if best is None or candidate < best:
                    best = candidate
    return best


def _choose_prefill_config(device, packed, chunk_mt, has_res, out32, fidelity="hifi4", *, l1_limit=None):
    """One L1-acc program shape for the whole prompt, including its final partial wave."""
    kt, sbw, tb = packed["kt"], packed["sbw"], packed["tb"]
    w_dtype = packed["dtype"]
    out_sbw = sbw // 2 if packed["glu"] else sbw
    out_tb = FP32_TILE if out32 else BF_TILE
    mt_sub = (4 if w_dtype == ttnn.bfloat4_b else 8) // sbw
    if chunk_mt < 2 * mt_sub:
        mt_sub = 4 // sbw
    if kt < 2 or chunk_mt <= mt_sub or packed["bank_nsb"] < 2:
        return None

    g = dev_mod.worker_grid(device)
    limit = _l1_limit(device) if l1_limit is None else l1_limit
    widths = _bank_widths(packed)
    ratio = (
        COMPUTE_TO_BYTE_BFP4
        if w_dtype == ttnn.bfloat4_b or fidelity == "hifi3"
        else COMPUTE_TO_BYTE_OTHER
    )
    best = None
    # A narrower Dst subblock may free space for another M block or K chunk.
    while mt_sub:
        split = _prefill_split(
            kt,
            sbw,
            tb,
            widths,
            chunk_mt,
            mt_sub,
            out_sbw,
            out_tb,
            has_res,
            g.x * g.y,
            limit,
            ratio,
        )
        if split is not None and (best is None or split < best[0]):
            best = (split, mt_sub)
        mt_sub //= 2
    if best is None:
        return None
    (_, _, neg_kw, cpb, groups, m_subs, s_grp), mt_sub = best
    kw = -neg_kw
    m_blk = mt_sub * m_subs
    specs = [
        (0, ttnn.bfloat16, BF_TILE, 2 * m_blk * kw),
        (1, w_dtype, tb, 2 * s_grp * kw * sbw),
        (2, ttnn.float32, FP32_TILE, s_grp * m_blk * sbw),
        (16, ttnn.float32 if out32 else ttnn.bfloat16, out_tb, 2 * mt_sub * out_sbw),
    ]
    if has_res:
        specs.append((8, ttnn.bfloat16, BF_TILE, 2 * mt_sub * sbw))
    total = _cb_bytes(specs)
    if total > limit:
        raise ValueError(f"fast_linear: prefill L1 overflow ({total} > {limit})")
    return {
        "cpb": cpb,
        "m_groups": groups,
        "mt_sub": mt_sub,
        "m_subs": m_subs,
        "m_blk": m_blk,
        "s_grp": s_grp,
        "kw": kw,
        "buffers": specs,
        "l1_bytes": total,
    }


def _program_key(device, cfg, ct_r, ct_w, ct_c, fidelity, coords, vcs, slots):
    """Cache compiled arguments and CB formats exactly. Tensor addresses are runtime data."""
    return (
        dev_mod.cache_device_id(device),
        tuple(ct_r),
        tuple(ct_w),
        tuple(ct_c),
        tuple(cfg["buffers"]),
        fidelity,
        cfg["cpb"],
        cfg["m_groups"],
        tuple((c.x, c.y, vc) for c, vc in zip(coords, vcs)),
        tuple(slots),
    )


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
    l1_limit,
):
    """Run K-chunked M-blocked prefill, with a partial wave if needed."""
    m_rows = int(x4.shape[-2])
    mt_all = math.ceil(m_rows / TILE)
    kt = packed["kt"]
    sbw = packed["sbw"]
    tb = packed["tb"]
    w_dtype = packed["dtype"]
    glu = packed["glu"]
    nt_out = packed["nt_out"]

    eff_fid = "hifi3" if (w_dtype == ttnn.bfloat4_b and fidelity == "hifi4") else fidelity
    math_fid = dev_mod.FIDELITY[eff_fid]

    w_addr = packed["w"].buffer_address()
    x_addr = x4.buffer_address()
    y_addr = y.buffer_address()
    res_t = residual if residual is not None else y
    r_addr = residual.buffer_address() if residual is not None else 0
    ios = [x4, packed["w"]] + ([residual] if residual is not None else []) + [y]

    cfg = _choose_prefill_config(
        device, packed, mt_all, residual is not None, out32, fidelity, l1_limit=l1_limit
    )
    if cfg is None:
        return False
    cpb, groups = cfg["cpb"], cfg["m_groups"]
    mt_sub, m_subs, m_blk = cfg["mt_sub"], cfg["m_subs"], cfg["m_blk"]
    s_grp, kw = cfg["s_grp"], cfg["kw"]
    slots = list(_column_slots(packed, cpb))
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
    for m0 in range(0, mt_all, groups * m_blk):
        all_slots = []
        for mt0 in range(m0, min(mt_all, m0 + groups * m_blk), m_blk):
            valid = min(m_blk, mt_all - mt0)
            all_slots.extend((*slot, mt0, valid) for slot in slots)
        core_banks = [slot[0] for slot in all_slots]
        coords = list(dev_mod.place(device, core_banks, sharded=True))
        vcs = dev_mod.read_vcs([(c, (b,)) for c, b in zip(coords, core_banks)])
        key = _program_key(device, cfg, ct_r, ct_w, ct_c, eff_fid, coords, vcs, slots)
        prog = _PF_PROGRAMS.get(key)
        if prog is None:
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
            cbs = [_cb(crs, *spec) for spec in cfg["buffers"]]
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
    """Run y = x @ W (+ residual) or GLU(x @ [gate|up]).

    dense_out packs just row zero for the decode consumer, including when x is tile-padded.
    """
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
    if has_scale and not 0 <= int(scale_col) < int(scale_tensor.shape[-1]):
        raise ValueError("fast_linear: scale_col outside scale_tensor")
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

    if residual is not None:
        # The writer indexes both residuals with Y's tiled row stride.
        rows = math.prod(tuple(x.shape)[:-1])
        for r in (residual, residual2):
            if r is None:
                continue
            shape = tuple(r.shape)
            if (
                len(shape) < 2
                or not packed["n_out"] <= shape[-1] <= packed["nt_out"] * TILE
                or math.prod(shape[:-1]) < rows
                or (math.prod(shape[:-2]) > 1 and shape[-2] % TILE)
            ):
                raise ValueError("fast_linear: residual must cover the output with its tile stride")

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

    tuning = _TP4.get()
    use_dense_out = bool(dense_out)
    tp4_dense_out = use_dense_out and tuning is not None
    if use_dense_out:
        if mt_all != 1 or out32 or out is not None:
            raise ValueError("fast_linear: dense_out requires single-tile M, bf16 output, and out=None")
        if tp4_dense_out:
            if tuple(x.shape) not in ((1, 1, 1, packed["k"]), (1, 1, TILE, packed["k"])):
                raise ValueError("fast_linear: TP4 dense output requires a 4D single-row or single-tile input")
            if n_out <= 0 or n_out % TILE:
                raise ValueError("fast_linear: TP4 dense output requires positive tile-aligned width")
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

    # None asks _choose_config to query the allocator, including on a cache hit.
    l1_limit = _l1_limit(device, launch=mt_all >= 2)
    if (
        mt_all >= 2
        and packed["kt"] >= 2
        and cpb is None
        and kw is None
        and (glu or glu_act == 0)
        and not has_scale
        and not has_res2
    ):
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
            l1_limit=l1_limit,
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
        device,
        packed,
        m_rows,
        residual is not None,
        out32,
        cpb,
        kw,
        ring,
        share,
        has_res2=has_res2,
        has_scale=has_scale,
        l1_limit=l1_limit,
    )
    if has_res2 and cfg["mt"] * packed["sbw"] > 7:
        raise ValueError("fast_linear: residual2 requires mt*sbw<=7")
    use_cpb = cfg["cpb"]
    mt = cfg["mt"]
    m_groups = cfg["m_groups"]
    use_kw = cfg["kw"]
    use_ring = cfg["ring"]
    wch = cfg["wch"]
    xch = cfg["xch"]
    x_stream = cfg["x_stream"]
    sa = cfg["sa"]
    kt = packed["kt"]
    sbw = packed["sbw"]
    tb = packed["tb"]
    xrows = (2 if xrows is None else int(xrows)) if (mt == 1 and m_rows == 1) else 0
    if glu or glu_act == 2:
        glu_iter = (
            2 if (mt == 1 and m_rows == 1) else (min(8, 2 * math.ceil(m_rows / 4)) if m_rows <= 16 else 0)
        )
    else:
        glu_iter = 0

    unit_slots = list(_column_slots(packed, use_cpb))
    n_passes = math.ceil(mt_all / mt)
    res_t = residual if residual is not None else y
    res2_t = residual2 if has_res2 else res_t
    sc_t = scale_tensor if has_scale else x4
    ios = (
        [x4, packed["w"]]
        + ([residual] if residual is not None else [])
        + ([residual2] if has_res2 else [])
        + ([scale_tensor] if has_scale else [])
        + [y]
    )
    w_addr = packed["w"].buffer_address()
    x_addr = x4.buffer_address()
    y_addr = y.buffer_address()
    r_addr = residual.buffer_address() if residual is not None else 0
    r2_addr = residual2.buffer_address() if has_res2 else 0
    sc_addr = scale_tensor.buffer_address() if has_scale else 0
    sc_col_i = int(scale_col) if has_scale else 0

    x_dram = int(x4.memory_config().buffer_type == ttnn.BufferType.DRAM)
    ct_r = (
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
            x_stream,
            xrows,
            xch,
            int(has_scale),
            x_dram,
        ]
        + list(ttnn.TensorAccessorArgs(x4).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(sc_t).get_compile_time_args())
    )
    y_ilv = y.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    if use_dense_out:
        y_mode = 4 if tp4_dense_out else 3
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

    programs = _PROGRAMS if tuning is None else tuning[2]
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

        key = _program_key(device, cfg, ct_r, ct_w, ct_c, eff_fid, coords, vcs, unit_slots)
        prog = programs.get(key)
        if prog is None:
            crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
            cbs = [_cb(crs, *spec) for spec in cfg["buffers"]]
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
            programs[key] = prog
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
