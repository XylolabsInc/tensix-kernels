# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""moe_grouped.py: one MoE layer's routed experts for a chunk of S rows (S > 32: a prompt chunk, or a batched decode
step of more than 32 rows) on Tenstorrent Tensix devices, through ttnn.generic_op, reading each chosen expert's packed
weights once for all the rows routed to it in the chunk.

Five steps, all on the device; the host never reads ids, weights or the plan, so the chain can be captured in a trace:
- route_rows: moe8.route's top k and weights for every row (its kernel, moe_route.cpp, over runs of row tiles on the
  worker cores), equal to one moe8.route call per 32-row tile;
- plan: on one core, the S x k_s (row, slot) pairs grouped by expert (increasing id, then increasing row), each expert
  taking MB x ceil(ceil(n_e / 32) / MB) row tiles of gathered rows, cut into units of MB tiles
  (kernels/moe_grp_plan.cpp);
- gather: xg[p] = x[gidx[p]] with stock ops (ttnn.to_layout, ttnn.embedding, ttnn.reshape);
- experts: per unit and part of the I split, h = round_bf16(c * act(xg G_e + bg_e, xg U_e + bu_e)) for the unit's
  gathered rows and their partial h D_e in float32, scattered to yt's row r, partial s x NH + j
  (kernels/moe_grp_{reader,compute,writer}.cpp, the walk of kernels/moe_grp.h);
- combine_sum: y[r] = the bf16 conversion of the float32 sum of row r's k_s x NH partials in order
  (kernels/moe_grp_sum_*.cpp).

moe() runs all five over a chunk (in calls of rows_per_call rows); add_down_bias adds a per-expert down bias with stock
ops. The packs are moe8.pack's (BFP4_b, with or without kblock and a gate/up bias), used as they are.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev  # noqa: E402
from common.device import FIDELITY, TILE  # noqa: E402
from moe import moe8  # noqa: E402

KERNELS = moe8.KERNELS
TB = moe8.TB
ACTS = {**moe8.ACTS, "relu2": 3}


def _up_pair(P, act):
    return (P["up"], P["up_table"]) if act == "relu2" else (P["gu"], P["gu_table"])
DST_TILES = 8  # dest in float32 with full sync
ROUTE_KW = ("kind", "bias", "experts", "shared", "scale", "norm", "groups", "slot")
L1_MARGIN = moe8.L1_MARGIN
CB_SLOTS = 64  # tt-metal's host count of circular buffers (the length of unpack_to_dest_mode)

_PROGRAMS = {}
_BUFFERS = {}


def _source(name):
    return moe8.source(name)


def _cdiv(a, b):
    return -(-a // b)


# --- sizes and buffers ------------------------------------------------------------------------------------------------


def n_max_rows(S, ks, E, mb):
    """N_MAX, the gathered rows of one routing size: 32 x tiles, tiles = min(ceil(S k_s / 32) + min(E, S k_s) MB,
    E x per_expert) rounded up to MB, per_expert = MB x ceil(ceil(S / 32) / MB)."""
    per_expert = mb * _cdiv(_cdiv(S, TILE), mb)
    tiles = min(_cdiv(S * ks, TILE) + min(E, S * ks) * mb, E * per_expert)
    return TILE * _cdiv(tiles, mb) * mb


def u_max(S, ks, E, mb):
    """U_MAX, the most units of one routing size: N_MAX / 32 / MB."""
    return n_max_rows(S, ks, E, mb) // TILE // mb


def _check_sizes(S, ks, E, H, mb, nh):
    if S <= 0 or S % TILE:
        raise ValueError(f"moe_grouped: S = {S} rows; the step functions take a multiple of 32")
    if mb not in (1, 2, 4):
        raise ValueError(f"moe_grouped: mb = {mb}; it is 1, 2 or 4")
    if not (isinstance(nh, int) and nh >= 1):
        raise ValueError(f"moe_grouped: nh = {nh}; it is at least 1")
    if not 1 <= ks <= 16:
        raise ValueError(f"moe_grouped: k_s = {ks}; the route's limit is 16")
    if ks * nh > DST_TILES:
        raise ValueError(f"moe_grouped: k_s x NH = {ks * nh}; the combine takes at most {DST_TILES} partials")
    if H % TILE:
        raise ValueError(f"moe_grouped: H = {H}, not a multiple of 32")
    n = n_max_rows(S, ks, E, mb)
    if n > 65536:
        raise ValueError(f"moe_grouped: N_MAX = {n} gathered rows (dst is uint16: at most 65536); lower rows_per_call")
    return n


def buffers(device, S, k_s, E, H, mb=1, nh=1):
    """The persistent tensors of one routing size, allocated once and reused by every call of that size (a dict):
    ids, w [1, 1, S, k_s] (uint16, bf16 TILE), shared [1, 1, S, 1] (bf16 TILE), units [1, U_MAX + 1] (uint32
    ROW_MAJOR), gidx, inv [1, N_MAX] (uint32 ROW_MAJOR), coef [1, N_MAX] (bf16 ROW_MAJOR), dst [1, 1, S, k_s] (uint16
    TILE) and yt [1, 1, S, k_s x nh x H] (float32 TILE), all DRAM interleaved, and the sizes (S, ks, E, H, mb, nh,
    n_max, u_max)."""
    n = _check_sizes(S, k_s, E, H, mb, nh)
    um = n // TILE // mb
    dram = ttnn.DRAM_MEMORY_CONFIG

    def alloc(shape, dtype, layout):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, dram)

    tile, rm = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
    return {
        "device": device,
        "S": S,
        "ks": k_s,
        "E": E,
        "H": H,
        "mb": mb,
        "nh": nh,
        "n_max": n,
        "u_max": um,
        "ids": alloc([1, 1, S, k_s], ttnn.uint16, tile),
        "w": alloc([1, 1, S, k_s], ttnn.bfloat16, tile),
        "shared": alloc([1, 1, S, 1], ttnn.bfloat16, tile),
        "units": alloc([1, um + 1], ttnn.uint32, rm),
        "gidx": alloc([1, n], ttnn.uint32, rm),
        "coef": alloc([1, n], ttnn.bfloat16, rm),
        "inv": alloc([1, n], ttnn.uint32, rm),
        "dst": alloc([1, 1, S, k_s], ttnn.uint16, tile),
        "yt": alloc([1, 1, S, k_s * nh * H], ttnn.float32, tile),
    }


# --- programs ---------------------------------------------------------------------------------------------------------


def _fit(device, specs, what):
    """ValueError unless the circular buffers [(index, dtype, page, pages)] fit the free L1 (less L1_MARGIN)."""
    total = sum(page * pages for _, _, page, pages in specs)
    free = dev.l1_free(device)
    if free is not None and total > free - L1_MARGIN:
        raise ValueError(f"moe_grouped {what}: {total} B of circular buffers a core, {free} B of L1 free")


def _cbs(device, cores, specs, what):
    """Circular buffers [(index, dtype, page, pages)] as descriptors, after _fit."""
    _fit(device, specs, what)
    return [
        ttnn.CBDescriptor(
            total_size=page * pages,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)],
        )
        for i, dt, page, pages in specs
    ]


def _kernel(cores, name, ct, rt, config):
    return ttnn.KernelDescriptor(
        kernel_source=_source(name),
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=cores,
        compile_time_args=ct,
        runtime_args=rt,
        config=config,
    )


def _grid(device):
    g = device.compute_with_storage_grid_size()
    return g.x, g.y


def _cores(device, n):
    """The first n worker cores, row-major."""
    gx, _ = _grid(device)
    return [ttnn.CoreCoord(i % gx, i // gx) for i in range(n)]


def _dev_key(d):
    if d is None:
        return None
    if hasattr(d, "get_device_ids"):
        return tuple(d.get_device_ids())
    if hasattr(d, "id"):
        return d.id()
    return id(d)


def _same_device(*ts):
    devs = {_dev_key(t.device()) for t in ts if t is not None}
    if len(devs) > 1:
        raise ValueError(f"moe_grouped: tensors on different devices: {devs}")


# --- step 1: route ----------------------------------------------------------------------------------------------------


def _route_specs(E):
    bf = ttnn.bfloat16
    return [
        (0, bf, (TILE + 1) * E * 4 + (8 + 8 + 4) * E + TILE * 64, 1),  # as moe8.route's, for 32 rows
        (1, bf, 2048, 1),
        (2, bf, 2048, 1),
        (3, bf, 2048, 1),
    ]


def route_rows(logits, ids, w, k, *, kind="softmax", bias=None, experts=None, shared=None, scale=1.0, norm=True,
               groups=None, slot=None):
    """Step 1 for all S rows: moe8.route's top k and weights (the same keywords, uint16 ids), written into ids and w
    [1, 1, S, k_s] (and shared, [1, 1, S, 1]), the S / 32 row tiles split into contiguous runs over the worker cores,
    each tile as one moe8.route call computes it. logits [1, 1, S, W] float32 TILE. Returns w."""
    S, W = logits.shape[-2], logits.shape[-1]
    if S % TILE:
        raise ValueError(f"moe_grouped.route_rows: S = {S} rows, not a multiple of 32")
    if kind not in ("softmax", "sigmoid"):
        raise ValueError(f"moe_grouped.route_rows: kind {kind!r}")
    E = experts or W
    if not 1 <= k <= 16 or k + (slot is not None) > 16:
        raise ValueError(f"moe_grouped.route_rows: k = {k} (k_s at most 16, the route's limit)")
    if E > W or (shared is not None and E + 1 > W) or E % TILE:
        raise ValueError(f"moe_grouped.route_rows: {E} experts in logits {W} wide")
    if logits.dtype != ttnn.float32 or logits.layout != ttnn.TILE_LAYOUT:
        raise ValueError("moe_grouped.route_rows: logits must be float32 TILE")
    if not 0 < scale < 4:
        raise ValueError(f"moe_grouped.route_rows: scale {scale}")
    if not norm and kind != "sigmoid":
        raise ValueError("moe_grouped.route_rows: norm=False is for the sigmoid kind")
    if slot is not None and not 0 <= int(slot) < (1 << 16):
        raise ValueError(f"moe_grouped.route_rows: slot {slot}")
    ng, tg = (1, 1) if groups is None else (int(groups[0]), int(groups[1]))
    if groups is not None and not (
        kind == "sigmoid" and bias is not None and ng <= 32 and E % ng == 0 and E // ng >= 2 and 1 <= tg <= ng
        and tg * (E // ng) >= k
    ):
        raise ValueError(f"moe_grouped.route_rows: groups {groups} for E {E}, k {k}")
    tile = ttnn.TILE_LAYOUT
    if ids.dtype != ttnn.uint16 or ids.layout != tile or w.dtype != ttnn.bfloat16 or w.layout != tile:
        raise ValueError("moe_grouped.route_rows: ids uint16 TILE and w bf16 TILE")
    if ids.shape[-2] != S or w.shape[-2] != S:
        raise ValueError("moe_grouped.route_rows: ids and w have S rows")
    sig = kind == "sigmoid" and bias is not None
    if sig and (bias.dtype != ttnn.float32 or bias.layout != ttnn.TILE_LAYOUT or bias.shape[-1] != E):
        raise ValueError("moe_grouped.route_rows: bias [1, 1, 1, E] float32 TILE")
    if shared is not None and (shared.dtype != ttnn.bfloat16 or shared.layout != ttnn.TILE_LAYOUT):
        raise ValueError("moe_grouped.route_rows: shared bf16 TILE")
    _same_device(logits, ids, w, bias if sig else None, shared)
    kcode = 0 if kind == "softmax" else (1 if sig else 2)
    flags = int(bool(norm)) | (2 if slot is not None else 0) | (4 if groups is not None else 0)
    scale_q30 = round(scale * (1 << 30))
    b = bias if sig else logits
    gt = shared if shared is not None else w
    device = logits.device()
    st = S // TILE
    gx, gy = _grid(device)
    ncores = min(st, gx * gy)
    runs = moe8._split(st, ncores)
    WT = logits.padded_shape[-1] // TILE
    key = ("route_rows", S, E, WT, k, kind, sig, shared is not None, flags, scale_q30, slot, ng, tg, ncores)
    key += tuple(str(t.memory_config()) for t in (logits, ids, w, b, gt))
    addrs = [logits.buffer_address(), ids.buffer_address(), w.buffer_address(), b.buffer_address(), gt.buffer_address()]
    cores = _cores(device, ncores)
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        R = TILE
        cbs = _cbs(device, crs, _route_specs(E), "route_rows")
        ct = [E, k, R, 0, kcode, int(shared is not None), flags, scale_q30, int(slot or 0), ng, tg, WT]
        for t in (logits, ids, w, b, gt):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        for c, (t0, nt) in zip(cores, runs):
            rt[c.x][c.y] = list(addrs) + [t0, nt]
        prog = ttnn.ProgramDescriptor(
            kernels=[_kernel(crs, "moe_route.cpp", ct, rt, ttnn.ReaderConfigDescriptor())], semaphores=[], cbs=cbs
        )
        _PROGRAMS[key] = prog
    else:
        rt = prog.kernels[0].runtime_args
        for c in cores:
            for i, v in enumerate(addrs):
                rt[c.x][c.y][i] = v
    io = [logits, bias] if sig else [logits]
    io += [ids, shared, w] if shared is not None else [ids, w]
    ttnn.generic_op(io, prog)
    return w


# --- step 2: plan -----------------------------------------------------------------------------------------------------


def _plan_specs(S, ks, E, mb):
    """The plan's scratch (moe_grp_plan.cpp's offsets): the ids, w and dst tiles, gidx, coef, inv, the units and two
    words an expert."""
    n = n_max_rows(S, ks, E, mb)
    um = n // TILE // mb
    scratch = 3 * (S // TILE) * 2048 + n * 4 + _cdiv(n * 2, 16) * 16 + n * 4 + _cdiv((um + 1) * 4, 16) * 16 + 8 * E
    return [(0, ttnn.bfloat16, _cdiv(scratch, 64) * 64, 1)]


def plan(B):
    """Step 2 on B's ids and weights, on one core: B's units, gidx, coef, inv and dst (moe_grp_plan.cpp)."""
    device = B["device"]
    S, ks, E, mb, n, um = B["S"], B["ks"], B["E"], B["mb"], B["n_max"], B["u_max"]
    ts = [B[name] for name in ("ids", "w", "units", "gidx", "coef", "inv", "dst")]
    core = ttnn.CoreCoord(0, 0)
    key = ("plan", id(device), S, ks, E, mb) + tuple(t.buffer_address() for t in ts)
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        cbs = _cbs(device, crs, _plan_specs(S, ks, E, mb), "plan")
        ct = [S, ks, E, mb, um, n]
        for t in ts:
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        rt[core.x][core.y] = [t.buffer_address() for t in ts]
        prog = ttnn.ProgramDescriptor(
            kernels=[_kernel(crs, "moe_grp_plan.cpp", ct, rt, ttnn.ReaderConfigDescriptor())], semaphores=[], cbs=cbs
        )
        _PROGRAMS[key] = prog
    ttnn.generic_op(ts, prog)
    return B


# --- step 3: gather ---------------------------------------------------------------------------------------------------


def gather(x, B):
    """Step 3: xg [1, 1, N_MAX, H] bf16 TILE, xg[p] = x[gidx[p]] (row 0 for padding), with stock ops: x to ROW_MAJOR
    as the table, ttnn.embedding(gidx, table) to TILE, reshape. Pure copies."""
    S, H, n = B["S"], B["H"], B["n_max"]
    table = ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), [S, H])
    xg = ttnn.embedding(B["gidx"], table, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(table)
    return ttnn.reshape(xg, [1, 1, n, H])


# --- step 4: experts --------------------------------------------------------------------------------------------------


def _check_pack(P, B=None, H=None, act="silu"):
    up_k, tab_k = ("up", "up_table") if act == "relu2" else ("gu", "gu_table")
    if not all(k in P for k in (up_k, tab_k, "dn", "dn_cols", "dn_core", "dn_width", "E", "H", "I", "banks")):
        raise ValueError("moe_grouped: P is not a compatible MoE pack")
    if P.get("version", moe8.PACK_VERSION) != moe8.PACK_VERSION or P[up_k].dtype != ttnn.uint8:
        raise ValueError("moe_grouped: the pack is not moe8 BFP4_b/BFP8_b pack")
    if P["banks"] > 16:
        raise ValueError("moe_grouped: at most 16 DRAM banks, as the pack")
    if P["H"] % TILE or P["I"] % TILE:
        raise ValueError("moe_grouped: H and I multiples of 32")
    if B is not None and B["E"] > P["E"]:
        raise ValueError(f"moe_grouped: {B['E']} routed experts, the pack holds {P['E']}")
    if H is not None and H != P["H"]:
        raise ValueError(f"moe_grouped: x's H is {H}, the pack's {P['H']}")


def _slices(P):
    """The pack's down slices, bank after bank, cpb a bank: [(first column of H, columns, first column in the
    bank)]."""
    out = []
    for b, (c0, _) in enumerate(P["dn_cols"]):
        for j0, jc in P["dn_core"][b]:
            out.append((c0 + j0, jc, j0))
    return out


def _parts(it, banks, nh):
    """Each part's pair count (moe_grp.h's Part): the ranks with pairs split into nh runs."""
    nb = min(banks, it)
    if nh > nb:
        raise ValueError(f"moe_grouped: nh = {nh}, more than the {nb} banks that hold an expert's pairs")
    first = [s for s, _ in moe8._split(it, banks)] + [it]
    return [first[s + c] - first[s] for s, c in moe8._split(nb, nh)]


def _check_opts(act, fidelity, nocs, depth):
    if act not in ACTS:
        raise ValueError(f"moe_grouped: act {act!r}")
    if fidelity not in FIDELITY:
        raise ValueError(f"moe_grouped: fidelity {fidelity!r}")
    if nocs not in (1, 2):
        raise ValueError(f"moe_grouped: nocs = {nocs}; it is 1 or 2")
    if not 1 <= depth <= 15:
        raise ValueError(f"moe_grouped: depth = {depth}; 1 to 15 chunks in flight")


def _layout(P, S, ks, E, mb, nh, kw, kwd, depth, act="silu"):
    """experts()'s blocks, chunks and circular buffers for a pack and a routing size (a dict)."""
    I, banks, H = P["I"], P["banks"], P["H"]
    kt, it = H // TILE, I // TILE
    kw = moe8._fit_kw(kt, kw)
    kwd = moe8._fit_kw(it, kwd)
    sbd = DST_TILES // mb
    if act == "relu2":
        from moe import moe_relu2

        G, GW = moe_relu2.up_groups(it, banks)
        sb = min(4, (DST_TILES - mb) // mb)
        if G > 1:
            while sb > 1 and GW % sb != 0:
                sb -= 1
    else:
        G, GW = moe8.gu_groups(it, banks)
        sb = sbd
    itj = max(_parts(it, banks, nh))
    slices = _slices(P)
    cpb = len(P["dn_core"][0])
    if any(len(c) != cpb for c in P["dn_core"]):
        raise ValueError("moe_grouped: the pack's banks have different down splits")
    bias, kblock = bool(P.get("gu_bias", False)), bool(P.get("kblock", False))
    slot = max(kw * sb, kwd * sbd)
    nslot = depth + 1
    um = n_max_rows(S, ks, E, mb) // TILE // mb
    ubytes = (um + 1) * 4
    rscr = _cdiv(ubytes, 64) * 64 + 64 + mb * 64 + sb * 64
    wscr = _cdiv(ubytes, 64) * 64 + mb * 128
    bf = ttnn.bfloat16
    specs = [
        (0, bf, 2048, mb * kt),  # x: the unit's row tiles
        (1, P.get("dtype", ttnn.bfloat4_b), int(P.get("tb", TB)), slot * nslot),  # the weight ring
        (2, bf, 2048, mb),  # coefficient tiles
        (3, bf, 32, 2),  # the sub-unit count, then each sub-unit's [e, j, v]
        (9, bf, _cdiv(rscr, 64) * 64, 1),  # the reader's scratch
        (10, bf, _cdiv(wscr, 64) * 64, 1),  # the writer's scratch
        (16, ttnn.float32, 4096, mb * sbd),  # out: a down block
        (24, bf, 2048, mb * itj),  # h
    ]
    if bias:
        specs.append((5, bf, 2048, sb))
    return dict(I=I, banks=banks, kt=kt, it=it, kw=kw, kwd=kwd, G=G, GW=GW, sb=sb, sbd=sbd, itj=itj, slices=slices,
                cpb=cpb, bias=bias, kblock=kblock, slot=slot, nslot=nslot, specs=specs)


def experts(xg, P, B, *, act="silu", fidelity="hifi2", kw=8, kwd=8, depth=2, nocs=1, rot=True):
    """Step 4 into B's yt: per unit (expert e, MB row tiles of gathered rows from t0) and part j of the I split, for
    each gathered row p of the unit, h_p = round_bf16(c_p * act(xg[p] G_e + bg_e, xg[p] U_e + bu_e)) and its partial
    h_p D_e (over part j's I rows) in float32 at yt's row r, partial s x NH + j. act: moe8.ACTS. kw, kwd: K tile rows
    a weight chunk for gate/up and down (fitted to a divisor of H / 32 and I / 32 as moe8._fit_kw); depth: chunks in
    flight; nocs: 1, or 2 (each chunk's requests alternate between the two NoCs, in the dynamic NoC mode); rot: each
    sub-unit starts its walks at bank v mod banks. Returns B's yt."""
    _check_opts(act, fidelity, nocs, depth)
    _check_pack(P, B, act=act)
    device = B["device"]
    S, ks, E, H, mb, nh, n, um = (B[k] for k in ("S", "ks", "E", "H", "mb", "nh", "n_max", "u_max"))
    if H != P["H"]:
        raise ValueError(f"moe_grouped: the buffers' H is {H}, the pack's {P['H']}")
    if xg.dtype != ttnn.bfloat16 or xg.layout != ttnn.TILE_LAYOUT or tuple(xg.shape)[-2:] != (n, H):
        raise ValueError("moe_grouped: xg must be gather()'s [1, 1, N_MAX, H] bf16 TILE")
    up_t, tab_t = _up_pair(P, act)
    _same_device(xg, up_t, B["yt"])
    L = _layout(P, S, ks, E, mb, nh, kw, kwd, depth, act=act)
    I, banks, kt, it, kw, kwd, G, GW, sb, sbd, itj, slices, cpb, bias, kblock, slot, nslot = (
        L[k] for k in ("I", "banks", "kt", "it", "kw", "kwd", "G", "GW", "sb", "sbd", "itj", "slices", "cpb", "bias",
                       "kblock", "slot", "nslot")
    )
    gx, gy = _grid(device)
    C = gx * gy
    ts = [B["units"], xg, B["coef"], tab_t, up_t, P["dn"], B["inv"], B["yt"]]
    tb = int(P.get("tb", TB))
    key = ("experts", id(device), S, ks, E, H, I, mb, nh, act, fidelity, kw, kwd, depth, nocs, rot, bias, kblock, banks, tb)
    key += (id(up_t), up_t.buffer_address(), P["dn"].buffer_address(), tab_t.buffer_address())
    key += tuple(B[k].buffer_address() for k in ("units", "coef", "inv", "yt"))
    prog = _PROGRAMS.get(key)
    cores = _cores(device, C)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        cbs = _cbs(device, crs, L["specs"], "experts")
        slt = [v for sl in slices for v in sl]
        reader_ct = [kt, kw, it, banks, cpb, mb, sb, sbd, kwd, nh, G, GW, int(bias), depth, nocs, int(rot), C, um, slot]
        reader_ct += [nslot, P["dn_width"], n, tb, int(act == "relu2")]
        for t in (B["units"], xg, B["coef"], tab_t):
            reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        writer_ct = [kt, ks * nh, banks, cpb, mb, sbd, nh, int(rot), C, um, n]
        for t in (B["units"], B["inv"], B["yt"]):
            writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        compute_ct = [kt, kw, it, banks, cpb, mb, sb, sbd, kwd, nh, int(bias), ACTS[act], int(kblock), int(rot)]
        compute_ct += [slot, itj]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        ra = [B["units"], xg, B["coef"], tab_t, up_t, P["dn"]]
        for i, c in enumerate(cores):
            rd[c.x][c.y] = [t.buffer_address() for t in ra] + [i] + slt
            wr[c.x][c.y] = [B["units"].buffer_address(), B["inv"].buffer_address(), B["yt"].buffer_address(), i] + slt
            cp[c.x][c.y] = list(slt)
        if nocs == 2:
            # (the processors and NoCs of ReaderConfigDescriptor and WriterConfigDescriptor, in the dynamic NoC mode)
            rcfg = ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
            )
            wcfg = ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1, noc_mode=ttnn.NOC_MODE.DM_DYNAMIC_NOC
            )
        else:
            rcfg, wcfg = ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()
        prog = ttnn.ProgramDescriptor(
            kernels=[
                _kernel(crs, "moe_grp_reader.cpp", reader_ct, rd, rcfg),
                _kernel(crs, "moe_grp_writer.cpp", writer_ct, wr, wcfg),
                _kernel(
                    crs,
                    "moe_grp_compute.cpp",
                    compute_ct,
                    cp,
                    ttnn.ComputeConfigDescriptor(
                        math_fidelity=FIDELITY[fidelity],
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=True,
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        for c in cores:
            rd[c.x][c.y][1] = xg.buffer_address()
    ttnn.generic_op(ts, prog)
    return B["yt"]


# --- step 5: combine --------------------------------------------------------------------------------------------------


def _combine_specs(q):
    return [(0, ttnn.float32, 4096, q), (16, ttnn.bfloat16, 2048, 2)]


def combine_sum(B):
    """Step 5: y [1, 1, S, H] bf16 TILE (DRAM, a fresh tensor), y[r] = the bf16 conversion (the packer's) of the float32
    sum of row r's k_s x NH partials of yt in partial order. Output tile (R, c) on core (R x H / 32 + c) mod C."""
    device = B["device"]
    S, ks, H, nh = B["S"], B["ks"], B["H"], B["nh"]
    q = ks * nh
    ht = H // TILE
    nt = (S // TILE) * ht
    gx, gy = _grid(device)
    C = min(gx * gy, nt)
    y = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, S, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                       ttnn.DRAM_MEMORY_CONFIG)
    key = ("combine", id(device), S, q, H, B["yt"].buffer_address())
    cores = _cores(device, C)
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        cbs = _cbs(device, crs, _combine_specs(q), "combine_sum")
        reader_ct = [ht, q, C, nt, *ttnn.TensorAccessorArgs(B["yt"]).get_compile_time_args()]
        writer_ct = [C, nt, *ttnn.TensorAccessorArgs(y).get_compile_time_args()]
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for i, c in enumerate(cores):
            rd[c.x][c.y] = [B["yt"].buffer_address(), i]
            wr[c.x][c.y] = [y.buffer_address(), i]
            cp[c.x][c.y] = [i]
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True
        )
        modes = [ttnn.UnpackToDestMode.Default] * CB_SLOTS
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        prog = ttnn.ProgramDescriptor(
            kernels=[
                _kernel(crs, "moe_grp_sum_reader.cpp", reader_ct, rd, ttnn.ReaderConfigDescriptor()),
                _kernel(crs, "moe_grp_sum_writer.cpp", writer_ct, wr, ttnn.WriterConfigDescriptor()),
                _kernel(crs, "moe_grp_sum_compute.cpp", [q, C, nt], cp, ccfg),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        wr = prog.kernels[1].runtime_args
        for c in cores:
            wr[c.x][c.y][0] = y.buffer_address()
    ttnn.generic_op([B["yt"], y], prog)
    return y


# --- the layer --------------------------------------------------------------------------------------------------------


def _buffers_cached(device, S, ks, E, H, mb, nh):
    key = (dev.cache_device_id(device), S, ks, E, H, mb, nh)
    if key not in _BUFFERS:
        _BUFFERS[key] = buffers(device, S, ks, E, H, mb, nh)
    return _BUFFERS[key]


def _check_route_kw(route_kw, P):
    route_kw = dict(route_kw or {})
    bad = [k for k in route_kw if k not in ROUTE_KW]
    if bad:
        raise ValueError(f"moe_grouped: route keywords {bad} (moe8.route's, without ids32)")
    if route_kw.get("slot") is not None and not 0 <= int(route_kw["slot"]) < P["E"]:
        raise ValueError(f"moe_grouped: slot {route_kw['slot']} is not one of the pack's {P['E']} experts")
    if route_kw.get("experts") is not None and route_kw["experts"] > P["E"]:
        raise ValueError(f"moe_grouped: {route_kw['experts']} routed experts, the pack holds {P['E']}")
    return route_kw


def _pad_rows(t, rows):
    """t [1, 1, S, W] TILE with `rows` zero rows more (padded in ROW_MAJOR: copies only)."""
    r = ttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT)
    r = ttnn.pad(r, [(0, 0), (0, 0), (0, rows), (0, 0)], 0.0)
    return ttnn.to_layout(r, ttnn.TILE_LAYOUT)


def moe(x, P, logits, k, *, mb=1, nh=1, act="silu", route_kw=None, fidelity="hifi2", rows_per_call=1024, **opts):
    """The whole layer for x [1, 1, S, H] bf16 TILE and logits [1, 1, S, W] float32 TILE: returns (y [1, 1, S, H] bf16
    TILE, B of the last call). x and the logits are padded with zero rows to a multiple of 32 (the padding rows are
    routed like any row; their outputs are cut off), and a chunk longer than rows_per_call (a multiple of 32) goes in
    calls of that many rows, each with the buffers of its size (kept for later calls). route_kw: moe8.route's keywords
    except ids32 (the shared expert's gate goes to B's shared). opts: experts()'s kw, kwd, depth, nocs and rot."""
    route_kw = _check_route_kw(route_kw, P)
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError("moe_grouped: x must be bf16 TILE")
    if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("moe_grouped: x must be interleaved")
    if route_kw.get("shared") not in (None, True):
        raise ValueError("moe_grouped.moe: shared=True puts the shared expert's gate into B['shared']")
    _check_pack(P, H=x.shape[-1], act=act)
    if rows_per_call <= 0 or rows_per_call % TILE:
        raise ValueError(f"moe_grouped: rows_per_call = {rows_per_call}, not a multiple of 32")
    _same_device(x, logits, _up_pair(P, act)[0])
    device = x.device()
    S0, H = x.shape[-2], x.shape[-1]
    if logits.shape[-2] != S0:
        raise ValueError("moe_grouped: x and logits have different rows")
    E = P["E"]  # (the plan's: every routed id, a fixed slot's too, is one of the pack's experts)
    ks = k + (route_kw.get("slot") is not None)
    S = _cdiv(S0, TILE) * TILE
    _check_opts(act, fidelity, opts.get("nocs", 1), opts.get("depth", 2))
    bad = set(opts) - {"kw", "kwd", "depth", "nocs", "rot"}
    if bad:
        raise ValueError(f"moe_grouped.moe: options {sorted(bad)}")
    _fit(device, _route_specs(route_kw.get("experts") or logits.shape[-1]), "route_rows")
    for s0 in range(0, S, rows_per_call):  # every call's sizes and circular buffers, before any device work
        n = min(rows_per_call, S - s0)
        _check_sizes(n, ks, E, H, mb, nh)
        _fit(device, _plan_specs(n, ks, E, mb), "plan")
        _fit(device, _layout(P, n, ks, E, mb, nh, opts.get("kw", 8), opts.get("kwd", 8), opts.get("depth", 2), act=act)["specs"],
             "experts")
    _fit(device, _combine_specs(ks * nh), "combine_sum")
    if S != S0:
        x, logits = _pad_rows(x, S - S0), _pad_rows(logits, S - S0)
    ys, B = [], None
    for s0 in range(0, S, rows_per_call):
        n = min(rows_per_call, S - s0)
        xs, ls = x, logits
        if n != S:
            xs = ttnn.slice(x, [0, 0, s0, 0], [1, 1, s0 + n, H])
            ls = ttnn.slice(logits, [0, 0, s0, 0], [1, 1, s0 + n, logits.shape[-1]])
        B = _buffers_cached(device, n, ks, E, H, mb, nh)
        kw_ = dict(route_kw)
        if kw_.get("shared"):
            kw_["shared"] = B["shared"]
        route_rows(ls, B["ids"], B["w"], k, **kw_)
        plan(B)
        xg = gather(xs, B)
        experts(xg, P, B, act=act, fidelity=fidelity, **opts)
        ttnn.deallocate(xg)
        ys.append(combine_sum(B))
    y = ys[0] if len(ys) == 1 else ttnn.concat(ys, dim=2)
    if S != S0:
        y = ttnn.slice(y, [0, 0, 0, 0], [1, 1, S0, H])
    return y, B


def add_down_bias(y, B, bias, k):
    """y + the routing-weighted down bias: sum over the top k slots (not a fixed slot) of w[r, s] bias[ids[r, s]],
    with stock ops: the weights scattered into a zero [1, 1, S, E] bf16 at their ids (ttnn.scatter), times bias [1, 1,
    E, H] bf16 TILE with float32 accumulation (ttnn.matmul, HiFi4), added to y (ttnn.add)."""
    S, E = B["S"], B["E"]
    if bias.dtype != ttnn.bfloat16 or bias.layout != ttnn.TILE_LAYOUT or tuple(bias.shape)[-2:] != (E, B["H"]):
        raise ValueError("moe_grouped.add_down_bias: bias [1, 1, E, H] bf16 TILE")
    if not 1 <= k <= B["ks"]:
        raise ValueError(f"moe_grouped.add_down_bias: k = {k}")
    ids = ttnn.slice(B["ids"], [0, 0, 0, 0], [1, 1, S, k])
    w = ttnn.slice(B["w"], [0, 0, 0, 0], [1, 1, S, k])
    ids = ttnn.typecast(ids, ttnn.uint32)
    zeros = ttnn.zeros([1, 1, S, E], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=B["device"],
                       memory_config=ttnn.DRAM_MEMORY_CONFIG)
    sw = ttnn.scatter(zeros, -1, ids, w)
    cfg = ttnn.init_device_compute_kernel_config(
        B["device"].arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    term = ttnn.matmul(sw, bias, compute_kernel_config=cfg)
    return ttnn.add(y, term)


# --- host references --------------------------------------------------------------------------------------------------


def plan_reference(ids, w_bits, E, mb):
    """ids [S, ks] int, w_bits [S, ks] uint16 (w's raw bf16 bits): the plan as the device must write it, (units [(e,
    t0)], gidx, coef, inv [N_MAX], dst [S, ks])."""
    ids = np.asarray(ids)
    w_bits = np.asarray(w_bits)
    S, ks = ids.shape
    cnt = np.zeros(E, np.int64)
    for e in ids.reshape(-1):
        if e < E:
            cnt[e] += 1
    first, units, tiles = np.zeros(E, np.int64), [], 0
    for e in range(E):
        te = -(-cnt[e] // TILE)
        te = -(-te // mb) * mb
        first[e] = tiles * TILE
        units += [(e, t0) for t0 in range(tiles, tiles + te, mb)]
        tiles += te
    n_max = n_max_rows(S, ks, E, mb)
    gidx = np.zeros(n_max, np.uint32)
    coef = np.zeros(n_max, np.uint16)
    inv = np.full(n_max, 0xFFFFFFFF, np.uint32)
    dst = np.zeros((S, ks), np.uint16)
    used = np.zeros(E, np.int64)
    for r in range(S):
        for s in range(ks):
            e = ids[r, s]
            if e >= E:
                continue
            p = first[e] + used[e]
            used[e] += 1
            gidx[p], coef[p], inv[p], dst[r, s] = r, w_bits[r, s], (r << 8) | s, p
    return units, gidx, coef, inv, dst


def _act64(g, u, kind):
    if kind == "silu":
        return g / (1 + np.exp(-g)) * u
    if kind == "gelu_tanh":
        return 0.5 * g * (1 + np.tanh(np.sqrt(2 / np.pi) * (g + 0.044715 * g**3))) * u
    if kind == "swiglu_oai":
        g = np.minimum(g, 7.0)
        return g / (1 + np.exp(-1.702 * g)) * (np.clip(u, -7.0, 7.0) + 1)
    raise ValueError(kind)


def reference(x, G, U, D, ids, w, kind, bg=None, bu=None):
    """float64 y [S, H]: x already rounded to bf16; G, U [E, H, I] and D [E, I, H] the pack's BFP4_b values; ids, w
    [S, ks] the device's routing; bg, bu [E, I] the gate/up bias (bf16 values) or None."""
    x = np.asarray(x, np.float64)
    S, H = x.shape
    y = np.zeros((S, H))
    for r in range(S):
        for s in range(ids.shape[1]):
            e = int(ids[r, s])
            g = x[r] @ G[e] + (0 if bg is None else bg[e])
            u = x[r] @ U[e] + (0 if bu is None else bu[e])
            y[r] += float(w[r, s]) * _act64(g, u, kind) @ D[e]
    return y


def combine_sum_f32(yt, ks_nh, H):
    """yt [S, ks_nh * H] float32 read back from the device: the exact float32 sum in partial order."""
    acc = yt[:, 0:H].astype(np.float32)
    for q in range(1, ks_nh):
        acc = (acc + yt[:, q * H : (q + 1) * H]).astype(np.float32)
    return acc


def bf16_neighbors(a):
    """The two bf16 values around float32 a: truncation toward zero and the next one away from zero."""
    bits = np.ascontiguousarray(a, np.float32).view(np.uint32)
    lo = bits & 0xFFFF0000
    hi = np.where((bits & 0xFFFF) != 0, lo + 0x10000, lo)
    return lo.astype(np.uint32).view(np.float32), hi.astype(np.uint32).view(np.float32)


def combine_ok(y_dev, yt, ks_nh, H):
    """y_dev: float32 copy of the device's bf16 y; True when every element is a bf16 neighbor of the f32 sum."""
    lo, hi = bf16_neighbors(combine_sum_f32(yt, ks_nh, H))
    return bool(np.all((y_dev == lo) | (y_dev == hi)))


def down_bias_reference(ids, w, bd, k):
    """float64 [S, H]: sum over the top k slots of w[r, s] bd[ids[r, s]]."""
    ids = np.asarray(ids)
    w = np.asarray(w, np.float64)
    return sum(w[:, s, None] * bd[ids[:, s]] for s in range(k))
