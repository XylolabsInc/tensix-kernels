# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""mega.py: single-dispatch 4-stream manifold Hyper-Connections mega-kernel with optional fused MoE router.

Fuses `[optional residual inject +] 4-stream RMSNorm * gamma + Split-K W_down + SiLU + grouped W_up +
sigmoid stream combine [+ optional HiFi4 MoE router Top-K/softmax]` into one ttnn.generic_op launch across
G = banks * cores_per_bank worker cores (2 <= G <= 32, max tiles/core <= 6).

Supports:
- live_face: reads only live rows of hyper (4 rows = 256 B/tile) and branch_out (1 row = 64 B/tile)
- compact_gamma: packs 4-stream RMSNorm gamma as 256 B/tile DRAM width-sharded ROW_MAJOR (8x smaller)
- local_const: generates c_const locally in L1 without a shared Core-0 read hotspot
- live_out: writes only live rows of h_out and mixed
- pack128 + dual_noc_comm: 128 B Face-0 packed all-reduce split across reader and writer NOCs
- fast_topk=2: parallel per-tile local Top-K + Core-0 merge + normalized recip_q30 softmax
"""

import struct
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev_mod  # noqa: E402
from common import source as src_mod  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"
TILE = dev_mod.TILE
BF_TILE = 2048
F32_TILE = 4096
HC_COUNT = 4

_CONSTS = {}
_MRECTS = {}


def _wt_bytes(dtype):
    m = {ttnn.bfloat4_b: 576, ttnn.bfloat8_b: 1088, ttnn.bfloat16: 2048}
    if dtype not in m:
        raise ValueError(f"mhc_mega: unsupported weight dtype {dtype}")
    return m[dtype]


def _fidelity_for_dtype(dtype):
    if dtype == ttnn.bfloat4_b:
        return ttnn.MathFidelity.LoFi
    if dtype == ttnn.bfloat8_b:
        return ttnn.MathFidelity.HiFi2
    if dtype == ttnn.bfloat16:
        return ttnn.MathFidelity.HiFi4
    raise ValueError(f"mhc_mega: unsupported weight dtype {dtype}")


def _f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _source(name):
    return src_mod.load(KERNELS, name)


def _cb(crs, index, dtype, page_size, pages):
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=crs,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def _split_even(total, parts):
    q, r = divmod(total, parts)
    offs, lens, s = [], [], 0
    for i in range(parts):
        c = q + (1 if i < r else 0)
        offs.append(s)
        lens.append(c)
        s += c
    return offs, lens


def _default_sbw0(nt):
    if nt < 2 or nt > 16:
        raise ValueError(f"mhc_mega: nt={nt} must be in 2..16")
    sbw0 = (nt + 1) // 2
    if sbw0 > 8:
        sbw0 = 8
    return sbw0


def _n_reader_up(nj, up_asym):
    mode = int(up_asym)
    if mode == 0:
        return (nj + 1) // 2
    if mode == 1:
        if nj == 3:
            return 2
        if nj == 4:
            return 3
        if nj == 5:
            return 3
        if nj == 6:
            return 4
        return (nj + 1) // 2
    if mode == 2:
        return nj // 2
    if mode == 3:
        return 1 if nj >= 2 else nj
    raise ValueError(f"mhc_mega: unsupported up_asym={up_asym!r}")


def _pre_consts(device, h, g):
    key = (dev_mod.cache_device_id(device), h, g)
    if key not in _CONSTS:
        c = torch.zeros((2, TILE, TILE), dtype=torch.float32)
        c[0, :, 0] = 1.0
        c[1, :g, :] = 1.0 / float(h)
        _CONSTS[key] = ttnn.from_torch(
            c.reshape(1, 1, 2 * TILE, TILE),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
    return _CONSTS[key]


def _core_plan(device, wt, banks, cpb):
    """Return (placed, crs) where smallest-nj cores come first at idx=0..LR_T-1."""
    core_banks = [b for b in range(banks) for _ in range(cpb)]
    coords = list(dev_mod.place(device, core_banks, sharded=True))
    vcs = dev_mod.read_vcs([(c, (b,)) for c, b in zip(coords, core_banks)])
    nocs = [device.worker_core_from_logical_core(c) for c in coords]
    b_j0, b_nj = _split_even(wt, banks)
    per_bank_items = []
    for b in range(banks):
        loc_offs, loc_lens = _split_even(b_nj[b], cpb)
        for s_idx, (loc, nj) in enumerate(zip(loc_offs, loc_lens)):
            if nj == 0:
                raise ValueError(
                    f"mhc_mega: wt={wt} too small for banks={banks} * cores_per_bank={cpb} (bank {b} has 0 tiles)"
                )
            c_idx = b * cpb + s_idx
            per_bank_items.append(
                ((b, vcs[c_idx], b_j0[b] + loc, loc, nj), coords[c_idx], nocs[c_idx])
            )
    placed = sorted(per_bank_items, key=lambda item: (item[0][4], item[0][0], item[0][3]))
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(item[1], item[1]) for item in placed])
    return placed, crs


def _mcast_rects(device, coords, nocs):
    key = (dev_mod.cache_device_id(device), tuple((int(c.x), int(c.y)) for c in coords))
    cached = _MRECTS.get(key)
    if cached is not None:
        return cached
    grid = device.compute_with_storage_grid_size()
    member_by_log = {(int(c.x), int(c.y)): (int(n.x), int(n.y)) for c, n in zip(coords, nocs)}
    member_nocs = set(member_by_log.values())
    non_member_nocs = set()
    for gx in range(int(grid.x)):
        for gy in range(int(grid.y)):
            if (gx, gy) not in member_by_log:
                nc = device.worker_core_from_logical_core(ttnn.CoreCoord(gx, gy))
                non_member_nocs.add((int(nc.x), int(nc.y)))

    rem = frozenset(member_by_log.keys())
    xs = sorted({x for x, _ in rem})
    ys = sorted({y for _, y in rem})
    all_rects = []
    for i, x0 in enumerate(xs):
        for x1 in xs[i:]:
            for j, y0 in enumerate(ys):
                for y1 in ys[j:]:
                    pts = frozenset((x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1))
                    if not (pts <= rem):
                        continue
                    npts = [member_by_log[p] for p in pts]
                    nx0 = min(nx for nx, _ in npts)
                    nx1 = max(nx for nx, _ in npts)
                    ny0 = min(ny for _, ny in npts)
                    ny1 = max(ny for _, ny in npts)
                    if any(nx0 <= ox <= nx1 and ny0 <= oy <= ny1 for ox, oy in non_member_nocs):
                        continue
                    npts_set = set(npts)
                    if any((nx, ny) not in npts_set and nx0 <= nx <= nx1 and ny0 <= ny <= ny1 for nx, ny in member_nocs):
                        continue
                    all_rects.append((pts, (nx0, ny0, nx1, ny1, len(pts))))

    by_cell = {
        c: sorted([r for r in all_rects if c in r[0]], key=lambda r: -len(r[0]))
        for c in rem
    }
    best = None

    def _dfs(left, chosen):
        nonlocal best
        if best is not None and len(chosen) >= len(best):
            return
        if not left:
            best = list(chosen)
            return
        pivot = min(left, key=lambda c: sum(1 for pts, _ in by_cell[c] if pts <= left))
        for pts, rect in by_cell[pivot]:
            if pts <= left:
                _dfs(left - pts, chosen + [rect])

    _dfs(rem, [])
    if best is None or sum(r[4] for r in best) != len(coords):
        raise RuntimeError(f"mhc_mega: failed to partition {len(coords)} cores into worker-only mcast rects")
    _MRECTS[key] = best
    return best


def pack_w_down_mega(
    device,
    w_down_2d,
    w_combine_2d=None,
    *,
    dtype,
    banks=None,
    cores_per_bank=2,
    sbw0=None,
    max_banks=None,
):
    """Pack [4*H, lowrank] (+ optional [4*H, 4] combine) into 2-subblock DRAM WIDTH_SHARDED TILE."""
    _wt_bytes(dtype)
    banks = dev_mod.resolve_banks(device, banks, max_banks)
    use_combine = w_combine_2d is not None
    if w_down_2d.ndim != 2:
        raise ValueError(f"pack_w_down_mega: expected 2D [4*H, lowrank], got {tuple(w_down_2d.shape)}")
    four_h, lr = int(w_down_2d.shape[0]), int(w_down_2d.shape[1])
    if four_h <= 0 or four_h % (HC_COUNT * TILE) or lr <= 0 or lr % TILE:
        raise ValueError(f"pack_w_down_mega: invalid shape {(four_h, lr)}")
    h = four_h // HC_COUNT
    wt = h // TILE
    lr_t = lr // TILE
    nt = lr_t + (1 if use_combine else 0)
    eff_sbw0 = _default_sbw0(nt) if sbw0 is None else int(sbw0)
    sbw1 = nt - eff_sbw0
    if not (1 <= eff_sbw0 <= lr_t and eff_sbw0 <= 8 and 1 <= sbw1 <= 8):
        raise ValueError(f"pack_w_down_mega: invalid sbw0={eff_sbw0} for nt={nt}, lr_t={lr_t}")

    w_full = torch.zeros((four_h, nt * TILE), dtype=torch.bfloat16)
    w_full[:, :lr] = w_down_2d.to(torch.bfloat16)
    if use_combine:
        if w_combine_2d.shape != (four_h, HC_COUNT):
            raise ValueError(
                f"pack_w_down_mega: w_combine_2d shape {tuple(w_combine_2d.shape)} != {(four_h, HC_COUNT)}"
            )
        w_full[:, lr : lr + HC_COUNT] = w_combine_2d.to(torch.bfloat16)

    w4 = w_full.view(HC_COUNT, wt, TILE, nt, TILE).permute(1, 0, 2, 3, 4).contiguous()
    b_j0, b_nj = _split_even(wt, banks)
    max_b_nj = max(b_nj)
    shard_tiles = HC_COUNT * max_b_nj * nt
    bank_shards = []
    for b in range(banks):
        loc_offs, loc_lens = _split_even(b_nj[b], cores_per_bank)
        pieces = []
        for loc, nj in zip(loc_offs, loc_lens):
            sub = w4[b_j0[b] + loc : b_j0[b] + loc + nj].reshape(HC_COUNT * nj, TILE, nt, TILE)
            t0 = sub[:, :, :eff_sbw0, :].permute(0, 2, 1, 3).reshape(-1, TILE, TILE)
            t1 = sub[:, :, eff_sbw0:, :].permute(0, 2, 1, 3).reshape(-1, TILE, TILE)
            pieces.extend((t0, t1))
        flat = torch.cat(pieces, dim=0)
        if flat.shape[0] < shard_tiles:
            flat = torch.cat(
                [flat, torch.zeros((shard_tiles - flat.shape[0], TILE, TILE), dtype=torch.bfloat16)], dim=0
            )
        bank_shards.append(flat.permute(1, 0, 2).reshape(TILE, shard_tiles * TILE))

    stacked = torch.cat(bank_shards, dim=1).reshape(1, 1, TILE, banks * shard_tiles * TILE).contiguous()
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dev_mod.bank_grid(banks), [TILE, shard_tiles * TILE], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(stacked, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def pack_w_up_mega(device, w_up_2d, *, dtype, banks=None, max_banks=None):
    """Pack [lowrank, 4*H] into K-major [WT, LR_T, 4] DRAM WIDTH_SHARDED TILE for mhc_mega_op."""
    _wt_bytes(dtype)
    banks = dev_mod.resolve_banks(device, banks, max_banks)
    if w_up_2d.ndim != 2:
        raise ValueError(f"pack_w_up_mega: expected 2D [lowrank, 4*H], got {tuple(w_up_2d.shape)}")
    lr, four_h = int(w_up_2d.shape[0]), int(w_up_2d.shape[1])
    if lr <= 0 or lr % TILE or four_h <= 0 or four_h % (HC_COUNT * TILE):
        raise ValueError(f"pack_w_up_mega: invalid shape {(lr, four_h)}")
    lr_t = lr // TILE
    wt = four_h // (HC_COUNT * TILE)

    # [LR_T, 32, 4, WT, 32] -> [WT, LR_T, 4, 32, 32]
    tiles = (
        w_up_2d.to(torch.bfloat16)
        .contiguous()
        .view(lr_t, TILE, HC_COUNT, wt, TILE)
        .permute(3, 0, 2, 1, 4)
        .contiguous()
    )
    b_j0, b_nj = _split_even(wt, banks)
    max_b_nj = max(b_nj)
    shard_tiles = max_b_nj * HC_COUNT * lr_t
    bank_shards = []
    for b in range(banks):
        j0, nj = b_j0[b], b_nj[b]
        flat = tiles[j0 : j0 + nj].reshape(nj * HC_COUNT * lr_t, TILE, TILE)
        if flat.shape[0] < shard_tiles:
            flat = torch.cat(
                [flat, torch.zeros((shard_tiles - flat.shape[0], TILE, TILE), dtype=torch.bfloat16)], dim=0
            )
        bank_shards.append(flat.permute(1, 0, 2).reshape(TILE, shard_tiles * TILE))

    stacked = torch.cat(bank_shards, dim=1).reshape(1, 1, TILE, banks * shard_tiles * TILE).contiguous()
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dev_mod.bank_grid(banks), [TILE, shard_tiles * TILE], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(stacked, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def pack_gamma_mega(device, gamma_4d, *, banks=None, compact=True, max_banks=None):
    """Pack [1, 1, 4, H] BF16 RMSNorm gamma into local-DRAM bank shards (compact=True: 256 B/tile)."""
    banks = dev_mod.resolve_banks(device, banks, max_banks)
    hc, h = int(gamma_4d.shape[-2]), int(gamma_4d.shape[-1])
    if hc != HC_COUNT or h <= 0 or h % TILE:
        raise ValueError(f"pack_gamma_mega: expected [..., 4, H] with H % 32 == 0, got {tuple(gamma_4d.shape)}")
    wt = h // TILE
    b_j0, b_nj = _split_even(wt, banks)
    max_b_nj = max(b_nj)
    g2d = gamma_4d.to(torch.bfloat16).contiguous().view(hc, h)
    grid = dev_mod.bank_grid(banks)
    if compact:
        cbuf = torch.zeros((banks, max_b_nj, 128), dtype=torch.bfloat16)
        for b in range(banks):
            j0, nj = b_j0[b], b_nj[b]
            for t in range(nj):
                c0 = (j0 + t) * TILE
                cbuf[b, t, :64] = g2d[:, c0 : c0 + 16].reshape(-1)
                cbuf[b, t, 64:128] = g2d[:, c0 + 16 : c0 + 32].reshape(-1)
        flat = cbuf.contiguous().view(1, 1, 1, banks * max_b_nj * 128)
        spec = ttnn.ShardSpec(grid, (1, max_b_nj * 128), ttnn.ShardOrientation.ROW_MAJOR)
        mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
        return ttnn.from_torch(flat, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)

    buf = torch.zeros((banks, TILE, max_b_nj * TILE), dtype=torch.bfloat16)
    for b in range(banks):
        j0, nj = b_j0[b], b_nj[b]
        buf[b, :hc, : nj * TILE] = g2d[:, j0 * TILE : (j0 + nj) * TILE]
    flat = buf.permute(1, 0, 2).contiguous().view(1, 1, TILE, banks * max_b_nj * TILE)
    spec = ttnn.ShardSpec(grid, (TILE, max_b_nj * TILE), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    return ttnn.from_torch(flat, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def pack_router_mega(
    device,
    router_host,
    gate_host,
    *,
    dtype=None,
    banks=None,
    cores_per_bank=2,
    r_sbw0=None,
    max_banks=None,
):
    """Pack [E, H] router + [1, H] shared gate into 2-subblock DRAM WIDTH_SHARDED TILE for mhc_mega_op."""
    r_dtype = ttnn.bfloat16 if dtype is None else dtype
    _wt_bytes(r_dtype)
    banks = dev_mod.resolve_banks(device, banks, max_banks)
    if router_host.ndim != 2:
        raise ValueError(f"pack_router_mega: expected 2D router [E, H], got {tuple(router_host.shape)}")
    e_cnt, h = int(router_host.shape[0]), int(router_host.shape[1])
    if e_cnt <= 0 or e_cnt % TILE or e_cnt > 480 or h <= 0 or h % TILE:
        raise ValueError(f"pack_router_mega: invalid router shape {(e_cnt, h)}")
    if gate_host.numel() != h:
        raise ValueError(f"pack_router_mega: gate numel {gate_host.numel()} != H={h}")
    wt = h // TILE
    r_nt = e_cnt // TILE + 1
    eff_r_sbw0 = _default_sbw0(r_nt) if r_sbw0 is None else int(r_sbw0)
    r_sbw1 = r_nt - eff_r_sbw0
    if not (1 <= eff_r_sbw0 < r_nt and eff_r_sbw0 <= 8 and 1 <= r_sbw1 <= 8):
        raise ValueError(f"pack_router_mega: invalid r_sbw0={eff_r_sbw0} for r_nt={r_nt}")

    w_full = torch.zeros((h, r_nt * TILE), dtype=torch.bfloat16)
    w_full[:, :e_cnt] = router_host.T.to(torch.bfloat16)
    w_full[:, e_cnt] = gate_host.reshape(-1).to(torch.bfloat16)
    w3 = w_full.view(wt, TILE, r_nt, TILE)

    b_j0, b_nj = _split_even(wt, banks)
    max_b_nj = max(b_nj)
    shard_tiles = max_b_nj * r_nt
    bank_shards = []
    for b in range(banks):
        loc_offs, loc_lens = _split_even(b_nj[b], cores_per_bank)
        pieces = []
        for loc, nj in zip(loc_offs, loc_lens):
            sub = w3[b_j0[b] + loc : b_j0[b] + loc + nj]
            t0 = sub[:, :, :eff_r_sbw0, :].permute(0, 2, 1, 3).reshape(-1, TILE, TILE)
            t1 = sub[:, :, eff_r_sbw0:, :].permute(0, 2, 1, 3).reshape(-1, TILE, TILE)
            pieces.extend((t0, t1))
        flat = torch.cat(pieces, dim=0)
        if flat.shape[0] < shard_tiles:
            flat = torch.cat(
                [flat, torch.zeros((shard_tiles - flat.shape[0], TILE, TILE), dtype=torch.bfloat16)], dim=0
            )
        bank_shards.append(flat.permute(1, 0, 2).reshape(TILE, shard_tiles * TILE))

    stacked = torch.cat(bank_shards, dim=1).reshape(1, 1, TILE, banks * shard_tiles * TILE).contiguous()
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dev_mod.bank_grid(banks), [TILE, shard_tiles * TILE], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(stacked, dtype=r_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


def mhc_mega_op(
    hyper,
    gamma,
    w_down_sk,
    w_up_grp,
    *,
    branch_out=None,
    inject_col=None,
    use_combine=True,
    eps=1e-6,
    lowrank=256,
    out_mem=None,
    hyper_mem=None,
    inject_mem=None,
    router_sk=None,
    ids_out=None,
    w_out=None,
    router_e=256,
    router_k=8,
    router_slot_id=None,
    banks=None,
    cores_per_bank=2,
    sbw0=None,
    r_sbw0=None,
    up_asym=0,
    pack128=True,
    max_req=16384,
    mcast_s3=False,
    early_wup=True,
    early_router=True,
    router_fid=4,
    dual_noc_comm=True,
    fast_topk=2,
    live_face=True,
    local_const=True,
    live_out=False,
    max_banks=None,
    branch_ranks=0,
):
    """Run single-dispatch mHC mega-kernel. Returns (mixed, next_inj, h_out)."""
    device = hyper.device()
    if len(hyper.shape) != 4 or int(hyper.shape[2]) != HC_COUNT or int(hyper.shape[3]) % TILE:
        raise ValueError(f"mhc_mega_op: hyper must be [1, 1, 4, H] with H % 32 == 0, got {tuple(hyper.shape)}")
    if lowrank <= 0 or lowrank % TILE:
        raise ValueError(f"mhc_mega_op: lowrank={lowrank} must be a positive multiple of {TILE}")
    if fast_topk not in (0, 1, 2):
        raise ValueError(f"mhc_mega_op: fast_topk must be 0, 1, or 2, got {fast_topk!r}")

    h = int(hyper.shape[-1])
    wt = h // TILE
    lr_t = lowrank // TILE
    nt = lr_t + (1 if use_combine else 0)
    eff_sbw0 = _default_sbw0(nt) if sbw0 is None else int(sbw0)
    sbw1 = nt - eff_sbw0
    if not (1 <= eff_sbw0 <= lr_t and eff_sbw0 <= 8 and 1 <= sbw1 <= 8):
        raise ValueError(f"mhc_mega_op: invalid sbw0={eff_sbw0} for nt={nt}, lr_t={lr_t}")

    has_inject = int(branch_out is not None and inject_col is not None)
    if (branch_out is None) != (inject_col is None):
        raise ValueError("mhc_mega_op: branch_out and inject_col must be provided together")
    branch_ranks = int(branch_ranks)
    if branch_ranks not in (0, 1, 2, 4):
        raise ValueError(f"mhc_mega_op: branch_ranks must be 0, 1, 2, or 4, got {branch_ranks!r}")
    if branch_ranks and not has_inject:
        raise ValueError("mhc_mega_op: branch_ranks requires branch_out and inject_col")
    branch_pt = (wt + TILE - 1) // TILE if branch_ranks else 0
    if branch_ranks:
        need_w = branch_ranks * branch_pt * TILE
        if int(branch_out.shape[-1]) != need_w:
            raise ValueError(
                f"mhc_mega_op: dense branch_out width {int(branch_out.shape[-1])} != {need_w} "
                f"(branch_ranks={branch_ranks}, branch_pt={branch_pt})"
            )
    has_router = int(router_sk is not None and ids_out is not None and w_out is not None)
    if any(x is not None for x in (router_sk, ids_out, w_out)) and not has_router:
        raise ValueError("mhc_mega_op: router_sk, ids_out, and w_out must be provided together")

    eff_banks = dev_mod.resolve_banks(device, banks, max_banks)
    placed, crs = _core_plan(device, wt, eff_banks, cores_per_bank)
    g = len(placed)
    if g < lr_t or g > TILE or (use_combine and g < 2):
        raise ValueError(f"mhc_mega_op: G={g} cores must satisfy max(2, lr_t={lr_t}) <= G <= 32")

    if has_router:
        if router_e <= 0 or router_e % TILE or not 1 <= router_k <= 15:
            raise ValueError(f"mhc_mega_op: invalid router_e={router_e}, router_k={router_k}")
        r_nt = router_e // TILE + 1
        if r_nt > g:
            raise ValueError(f"mhc_mega_op: router r_nt={r_nt} exceeds G={g} cores")
        eff_r_sbw0 = _default_sbw0(r_nt) if r_sbw0 is None else int(r_sbw0)
        r_sbw1 = r_nt - eff_r_sbw0
        if not (1 <= eff_r_sbw0 < r_nt and eff_r_sbw0 <= 8 and 1 <= r_sbw1 <= 8):
            raise ValueError(f"mhc_mega_op: invalid r_sbw0={eff_r_sbw0} for r_nt={r_nt}")
        if fast_topk >= 1 and (router_e // TILE) * 8 * router_k + 4 > BF_TILE:
            raise ValueError("mhc_mega_op: FAST_TOPK candidate buffer exceeds 1 tile")
        eff_slot_id = router_e if router_slot_id is None else int(router_slot_id)
    else:
        r_nt, eff_r_sbw0, r_sbw1, eff_slot_id = 0, 0, 0, 0

    core_jobs = [item[0] for item in placed]
    coords = [item[1] for item in placed]
    nocs = [item[2] for item in placed]
    max_nj = max(nj for _, _, _, _, nj in core_jobs)
    min_nj = min(nj for _, _, _, _, nj in core_jobs)
    if max_nj > 6 or min_nj < 1 or (max_nj > 4 and min_nj < 4):
        raise ValueError(f"mhc_mega_op: tiles/core range [{min_nj}, {max_nj}] unsupported (need 1..4 or 4..6)")
    nsq = 2 if max_nj > 4 else 1

    consts = _pre_consts(device, h, g)
    mc = out_mem if out_mem is not None else ttnn.DRAM_MEMORY_CONFIG
    h_mc = hyper_mem if hyper_mem is not None else hyper.memory_config()
    inj_mc = inject_mem if inject_mem is not None else ttnn.DRAM_MEMORY_CONFIG

    w_dtype = w_down_sk.dtype
    wt_bytes = _wt_bytes(w_dtype)
    r_dtype = router_sk.dtype if has_router else ttnn.bfloat16
    r_bytes = _wt_bytes(r_dtype)
    up_contig = int(int(up_asym) != 0)
    max_nk = HC_COUNT * max_nj
    down_slot0 = max_nk * eff_sbw0
    down_slot1 = max_nk * sbw1
    r_slot0 = max_nj * eff_r_sbw0
    r_slot1 = max_nj * r_sbw1
    up_jtiles = HC_COUNT * lr_t
    max_nr = max(1, max(_n_reader_up(nj, up_asym) for _, _, _, _, nj in core_jobs))
    max_nw = max(1, max(nj - _n_reader_up(nj, up_asym) for _, _, _, _, nj in core_jobs))

    mixed = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, h]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
    h_out = (
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, HC_COUNT, h]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, h_mc)
        if has_inject
        else None
    )
    next_inj = (
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, HC_COUNT, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, inj_mc)
        if use_combine
        else None
    )

    b_ref = branch_out if has_inject else hyper
    inj_in_ref = inject_col if has_inject else hyper
    ho_ref = h_out if has_inject else mixed
    inj_out_ref = next_inj if use_combine else mixed
    ri_ref = ids_out if has_router else mixed
    rwout_ref = w_out if has_router else mixed

    all_xy = []
    for p in range(g):
        all_xy.extend((nocs[p].x, nocs[p].y))

    mrects = _mcast_rects(device, coords, nocs) if mcast_s3 else []
    n_mrects_s3 = len(mrects)
    flat_mrects = [v for rect in mrects for v in rect]

    gamma_sharded = int(gamma.memory_config().memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED)
    compact_gamma = int(gamma_sharded and gamma.layout == ttnn.ROW_MAJOR_LAYOUT)
    g_ref = hyper if gamma_sharded else gamma

    ct_r = [
        has_inject,
        eff_sbw0,
        down_slot0,
        lr_t,
        wt_bytes,
        g,
        0,
        1,
        gamma_sharded,
        has_router,
        eff_r_sbw0,
        r_slot0,
        up_contig,
        int(max_req),
        n_mrects_s3,
        int(early_wup),
        r_bytes,
        int(dual_noc_comm),
        int(pack128),
        2,
        3,
        5,
        compact_gamma,
        int(live_face),
        int(local_const),
        _f32_bits(1.0 / float(h)),
        branch_ranks if has_inject else 0,
        branch_pt if has_inject else 0,
    ]
    for t in (hyper, b_ref, inj_in_ref, g_ref, consts):
        ct_r += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    rt_r = ttnn.RuntimeArgs()
    h_addr = hyper.buffer_address()
    b_addr = b_ref.buffer_address()
    inj_in_addr = inj_in_ref.buffer_address()
    g_addr = gamma.buffer_address()
    c_addr = consts.buffer_address()
    wd_addr = w_down_sk.buffer_address()
    wu_addr = w_up_grp.buffer_address()
    rw_addr = router_sk.buffer_address() if has_router else 0
    for idx, ((bank, vc, j_glob0, j_loc0, nj), c) in enumerate(zip(core_jobs, coords)):
        n_r = _n_reader_up(nj, up_asym)
        args_r = [
            h_addr,
            b_addr,
            inj_in_addr,
            g_addr,
            c_addr,
            wd_addr,
            wu_addr,
            idx,
            bank,
            vc,
            j_glob0,
            j_loc0,
            nj,
            n_r,
            HC_COUNT * j_loc0 * nt * wt_bytes,
            *all_xy,
        ]
        if has_router:
            args_r.extend((rw_addr, j_loc0 * r_nt * r_bytes))
        if n_mrects_s3:
            args_r.extend(flat_mrects)
        rt_r[c.x][c.y] = args_r

    ct_c = [
        has_inject,
        int(use_combine),
        nt,
        eff_sbw0,
        sbw1,
        down_slot0,
        down_slot1,
        lr_t,
        g,
        _f32_bits(eps),
        _f32_bits(0.25),
        _f32_bits(2.0),
        has_router,
        r_nt,
        eff_r_sbw0,
        r_sbw1,
        r_slot0,
        r_slot1,
        up_contig,
        int(pack128),
        int(router_fid),
        nsq,
        branch_ranks if has_inject else 0,
    ]
    rt_c = ttnn.RuntimeArgs()
    for idx, ((_, _, _, _, nj), c) in enumerate(zip(core_jobs, coords)):
        rt_c[c.x][c.y] = [idx, nj, _n_reader_up(nj, up_asym)]

    ct_w = [
        has_inject,
        int(use_combine),
        nt,
        eff_sbw0,
        sbw1,
        down_slot1,
        lr_t,
        wt_bytes,
        g,
        2,
        3,
        4,
        has_router,
        r_nt,
        eff_r_sbw0,
        r_sbw1,
        r_slot1,
        router_e if has_router else 32,
        router_k if has_router else 1,
        eff_slot_id,
        5,
        6,
        up_contig,
        int(pack128),
        int(max_req),
        r_bytes,
        int(early_wup),
        int(early_router),
        int(dual_noc_comm),
        int(fast_topk),
        int(live_out),
    ]
    for t in (ho_ref, inj_out_ref, mixed, ri_ref, rwout_ref):
        ct_w += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    rt_w = ttnn.RuntimeArgs()
    ho_addr = ho_ref.buffer_address()
    inj_out_addr = inj_out_ref.buffer_address()
    o_addr = mixed.buffer_address()
    ri_addr = ri_ref.buffer_address()
    rwout_addr = rwout_ref.buffer_address()
    for idx, ((bank, vc, j_glob0, j_loc0, nj), c) in enumerate(zip(core_jobs, coords)):
        n_r = _n_reader_up(nj, up_asym)
        args_w = [
            ho_addr,
            inj_out_addr,
            o_addr,
            wd_addr,
            wu_addr,
            idx,
            bank,
            vc,
            j_glob0,
            j_loc0,
            nj,
            n_r,
            HC_COUNT * j_loc0 * nt * wt_bytes,
            *all_xy,
        ]
        if has_router:
            args_w.extend((rw_addr, j_loc0 * r_nt * r_bytes, ri_addr, rwout_addr))
        rt_w[c.x][c.y] = args_w

    inj_pages = max_nj if has_inject else 1
    b_pages = (max_nj * (branch_ranks if branch_ranks >= 2 else 1)) if has_inject else 1
    inj_sumin_pages = g if use_combine else 1
    cbs = [
        _cb(crs, 0, ttnn.bfloat16, BF_TILE, max_nj),
        _cb(crs, 1, ttnn.bfloat16, BF_TILE, b_pages),
        _cb(crs, 2, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 3, ttnn.bfloat16, BF_TILE, max_nj),
        _cb(crs, 4, ttnn.float32, F32_TILE, 2),
        _cb(crs, 5, ttnn.bfloat16, BF_TILE, inj_pages),
        _cb(crs, 6, ttnn.bfloat16, BF_TILE, inj_pages),
        _cb(crs, 7, ttnn.float32, F32_TILE, nsq),
        _cb(crs, 8, ttnn.float32, F32_TILE, 1),
        _cb(crs, 9, ttnn.float32, F32_TILE, 1),
        _cb(crs, 10, ttnn.float32, F32_TILE, 1),
        _cb(crs, 11, ttnn.bfloat16, BF_TILE, max_nj),
        _cb(crs, 12, ttnn.bfloat16, BF_TILE, max_nk),
        _cb(crs, 13, w_dtype, wt_bytes, down_slot0),
        _cb(crs, 14, w_dtype, wt_bytes, down_slot1),
        _cb(crs, 15, ttnn.float32, F32_TILE, nt),
        _cb(crs, 16, ttnn.float32, F32_TILE, g),
        _cb(crs, 17, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 18, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 19, ttnn.bfloat16, BF_TILE, lr_t),
        _cb(crs, 20, w_dtype, wt_bytes, max_nr * up_jtiles),
        _cb(crs, 21, w_dtype, wt_bytes, max_nw * up_jtiles),
        _cb(crs, 22, ttnn.float32, F32_TILE, inj_sumin_pages),
        _cb(crs, 23, ttnn.bfloat16, BF_TILE, max_nj),
        _cb(crs, 24, ttnn.bfloat16, BF_TILE, 1),
        _cb(crs, 25, ttnn.bfloat16, BF_TILE, 1),
    ]
    if has_router:
        cbs.extend(
            [
                _cb(crs, 26, ttnn.bfloat16, BF_TILE, max_nj),
                _cb(crs, 27, r_dtype, r_bytes, r_slot0),
                _cb(crs, 28, r_dtype, r_bytes, r_slot1),
                _cb(crs, 29, ttnn.float32, F32_TILE, r_nt),
                _cb(crs, 30, ttnn.float32, F32_TILE, 1),
                _cb(crs, 31, ttnn.bfloat16, BF_TILE, 3),
            ]
        )

    sems = [
        ttnn.SemaphoreDescriptor(id=sid, core_ranges=crs, initial_value=0)
        for sid in (range(7) if has_router else range(5))
    ]
    prog = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=_source("mhc_mega_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=crs,
                compile_time_args=ct_r,
                runtime_args=rt_r,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("mhc_mega_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=crs,
                compile_time_args=ct_w,
                runtime_args=rt_w,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=_source("mhc_mega_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=crs,
                compile_time_args=ct_c,
                runtime_args=rt_c,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=_fidelity_for_dtype(w_dtype),
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    dst_full_sync_en=True,
                ),
            ),
        ],
        semaphores=sems,
        cbs=cbs,
    )

    ios = [hyper, gamma, w_down_sk, w_up_grp, consts, mixed]
    if has_inject:
        ios.extend([branch_out, inject_col, h_out])
    if use_combine:
        ios.append(next_inj)
    if has_router:
        ios.extend([router_sk, ids_out, w_out])
    ttnn.generic_op(ios, prog)
    return mixed, next_inj, h_out
