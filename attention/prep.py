# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""prep.py: an attention layer's decode-step head preparation and gated head join, one ttnn.generic_op dispatch each.

  q, k, v, gate = attention_prep(src, cos, sin, q_weight, k_weight, heads=H, kv_heads=G, head_dim=D, ...)
  y = gated_join(o, gate, heads=H, head_dim=D, gate_mode="vector", gate_offset=0)

attention_prep takes the q / k / v (and gate) projection row of each of T tokens (1 to 4) and returns the heads in the
decode SDPA's layout: q [1, T, H, D], k and v [1, T, G, D] (token t in batch slot t, head h in row h of the slot's tile
rows, rows past the heads zero), per head

  q'_h = rope(rms(q_h; w_q)),  k'_j = rope(rms(k_j; w_k)),  v'_j = rms(v_j; 1) (v_norm) or v_j,  gate'_h = gate_h

where rms(x; w) = x (mean x^2 + eps)^(-1/2) w and rope is the rotate-half rotation of the first R values with the
caller's cos and sin rows (one row a token). A role without its norm skips it; R = 0 skips the rotation. The gate copy
[1, 1, T, H D] is returned for the "interleaved" and "blocked" layouts. With cache=dict(k=, v=, pos=, page_table=,
ring=) (T = 1) the step's k' and v' rows go into bf16 KV caches instead, at the position the int32 device tensor `pos`
holds (a negative position writes nothing).

gated_join takes the decode SDPA's output o [1, T, H, D] (or [1, T, 32 n, D], rows past H unread) and returns
y [1, 1, T, H D] = the heads joined, times sigmoid of the gate per element ("vector"), per head ("scalar") or not at
all (gate None). Rows T to 31 are zero.

Work split (keyword arguments; every setting gives the same bits): heads_per_core (at most 32: heads of one token and
one of q, k, v per core), col_split (cores sharing one head group's tiles, by rotary pairs), gate_cores (cores of the
gate copy) and, for gated_join, cores. The sums of squares run over all of a head's tiles on every core of a column
split, in the same order. Kernels: kernels/prep_reader.cpp, prep_compute.cpp, prep_writer.cpp, prep_gate.cpp,
join_reader.cpp, join_compute.cpp, join_writer.cpp.
"""

import math
import struct
import sys
from pathlib import Path

import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as cdev  # noqa: E402
from common import source as src  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"
TILE = 32
TB = 2048  # a bf16 tile's bytes
FB = 4096  # an fp32 tile's bytes
GATES = ("none", "interleaved", "blocked")
MODES = ("vector", "scalar")
# Bytes of L1 left free besides the circular buffers (a plain setting; the tests raise it to check the refusal).
L1_RESERVE = 0
# CB indices of the prep kernels and of the join kernels.
P_CB = {"x": 0, "w": 1, "cos": 2, "sin": 3, "one": 4, "sq": 5, "f": 6, "y": 7, "scr": 8, "wscr": 9, "out": 16}
J_CB = {"o": 0, "g": 1, "scr": 8, "y": 16}


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _source(name):
    return src.load(KERNELS, name)


def _is_l1(t):
    return t.memory_config().buffer_type == ttnn.BufferType.L1


def _check_tile(op, name, t):
    """A bf16 TILE interleaved tensor (ValueError otherwise)."""
    if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"{op}: {name} must be bfloat16 in TILE layout, got {t.dtype} {t.layout}")
    if t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError(f"{op}: {name} must be interleaved")


def _rows_shape(op, name, t, T=None, width=None):
    """[1, 1, T, W]: returns (T, W)."""
    s = list(t.shape)
    if len(s) != 4 or s[0] != 1 or s[1] != 1:
        raise ValueError(f"{op}: {name} must be [1, 1, T, W], got {s}")
    if T is not None and s[2] != T:
        raise ValueError(f"{op}: {name} has {s[2]} rows, the call {T}")
    if width is not None and s[3] != width:
        raise ValueError(f"{op}: {name} is {s[3]} wide, {width} expected")
    return s[2], s[3]


def _grid(device):
    g = device.compute_with_storage_grid_size()
    return g.x, g.y


def _cores(device, n, op):
    """n logical cores, row-major over the worker grid (ValueError when the grid has fewer)."""
    gx, gy = _grid(device)
    if n > gx * gy:
        raise ValueError(f"{op}: the work split needs {n} cores, the worker grid has {gx * gy}")
    return [ttnn.CoreCoord(i % gx, i // gx) for i in range(n)]


def _crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def _fit(device, op, nbytes):
    """ValueError when nbytes of circular buffers per core (plus L1_RESERVE) exceed the free L1 at the call."""
    free = cdev.l1_free(device)
    if free is not None and nbytes + L1_RESERVE > free:
        raise ValueError(f"{op}: {nbytes} bytes of circular buffers per core do not fit the free L1 ({free} bytes)")


def _units(nt, rt):
    """A head group's work units: the rotary pairs (tile u with u + rt / 2, u < rt / 2), then the tiles past the
    rotation one each."""
    return rt // 2 + (nt - rt)


def _part(nt, rt, u0, u1):
    """The tiles of units u0 .. u1 - 1 as (pa, pb, sa, sb): pairs pa .. pb - 1 (and their partners) and single tiles
    sa .. sb - 1."""
    h = rt // 2
    pa, pb = min(u0, h), min(u1, h)
    sa, sb = rt + max(u0, h) - h, rt + max(u1, h) - h
    return pa, pb, sa, sb


def _split(n, parts):
    base, extra = divmod(n, parts)
    out, a = [], 0
    for i in range(parts):
        b = a + base + (1 if i < extra else 0)
        out.append((a, b))
        a = b
    return out


def _cb(index, fmt, page, pages, crs):
    return ttnn.CBDescriptor(
        total_size=page * pages,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=index, data_format=fmt, page_size=page)],
    )


def _kernel(name, crs, ct, rt, config):
    return ttnn.KernelDescriptor(
        kernel_source=_source(name),
        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
        core_ranges=crs,
        compile_time_args=ct,
        runtime_args=rt,
        config=config,
    )


def _compute_config(fp32_cbs):
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    utd = [ttnn.UnpackToDestMode.Default] * 64  # covers ttnn builds with up to 64 CB entries
    for i in fp32_cbs:  # fp32 intermediates reach Dst as stored (not at tf32)
        utd[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = utd  # a field, not a constructor argument
    return cfg


def _accessor(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _check_cache(cache, device, G, D):
    """The cache option's tensors (ValueError otherwise); returns (k, v, pos, page_table, ring, paged, rows a block)."""
    if not isinstance(cache, dict) or "k" not in cache or "v" not in cache or "pos" not in cache:
        raise ValueError("attention_prep: cache must be dict(k=, v=, pos=, page_table=None, ring=None)")
    ck, cv, pos = cache["k"], cache["v"], cache["pos"]
    pt, ring = cache.get("page_table"), cache.get("ring")
    for name, c in (("cache k", ck), ("cache v", cv)):
        if c.dtype != ttnn.bfloat16 or c.layout != ttnn.TILE_LAYOUT:
            raise ValueError(
                f"attention_prep: the {name} must be a bfloat16 TILE cache (block-float caches: the KV-row op)"
            )
        mc = c.memory_config()
        if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or mc.buffer_type != ttnn.BufferType.DRAM:
            raise ValueError(f"attention_prep: the {name} must be interleaved in DRAM")
        s = list(c.shape)
        if len(s) != 4 or s[1] != G or s[3] != D or s[2] % TILE:
            raise ValueError(
                f"attention_prep: the {name} {s} does not match {G} KV heads of {D} (rows a multiple of 32)"
            )
    if list(ck.shape) != list(cv.shape):
        raise ValueError(f"attention_prep: cache k {list(ck.shape)} and v {list(cv.shape)} differ")
    if pos.dtype != ttnn.int32 or math.prod(list(pos.shape)) != 1 or pos.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("attention_prep: pos must be one int32 value, row-major")
    try:
        on_device = pos.storage_type() == ttnn.StorageType.DEVICE and pos.device().id() == device.id()
        on_device = on_device and pos.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    except (AttributeError, RuntimeError, TypeError):
        on_device = False
    if not on_device:
        raise ValueError("attention_prep: pos must be an interleaved tensor on the op's device")
    rows = list(ck.shape)[2]
    paged = pt is not None
    if paged:
        s = list(pt.shape)
        if pt.dtype != ttnn.int32 or pt.layout != ttnn.ROW_MAJOR_LAYOUT or len(s) != 2 or s[0] != 1:
            raise ValueError("attention_prep: page_table must be int32 [1, max_blocks], row-major")
    elif list(ck.shape)[0] != 1:
        raise ValueError(f"attention_prep: an unpaged cache is [1, G, S, D], got {list(ck.shape)}")
    if ring is not None and (int(ring) < 1 or int(ring) != ring):
        raise ValueError(f"attention_prep: ring {ring} (a positive row count)")
    return ck, cv, pos, pt, int(ring or 0), paged, rows


def attention_prep(
    src,
    cos=None,
    sin=None,
    q_weight=None,
    k_weight=None,
    *,
    heads,
    kv_heads,
    head_dim,
    rotary_dim=None,
    gate="none",
    q_norm=None,
    k_norm=None,
    v_norm=False,
    kv_from_k=False,
    eps=1e-6,
    memory_config=ttnn.L1_MEMORY_CONFIG,
    cache=None,
    heads_per_core=32,
    col_split=1,
    gate_cores=None,
    gate_out=True,
):
    """(q, k, v, gate) for the T token rows of src (module docstring). Every refusal is a ValueError raised before
    any device allocation."""
    op = "attention_prep"
    H, G, D = int(heads), int(kv_heads), int(head_dim)
    R = D if rotary_dim is None else int(rotary_dim)
    if gate not in GATES:
        raise ValueError(f"{op}: gate {gate!r}, one of {GATES}")
    if not 1 <= H <= 64:
        raise ValueError(f"{op}: {H} heads (1 to 64)")
    if not 0 <= G <= 32:
        raise ValueError(f"{op}: {G} KV heads (0 to 32)")
    if D <= 0 or D % TILE:
        raise ValueError(f"{op}: head_dim {D} (a multiple of 32)")
    if R < 0 or R % 64 or R > D:
        raise ValueError(f"{op}: rotary_dim {R} (a multiple of 64, at most head_dim)")
    if kv_from_k and G == 0:
        raise ValueError(f"{op}: kv_from_k needs KV heads")
    nt, rt = D // TILE, R // TILE
    gq = 1 if gate == "none" else 2
    split = isinstance(src, (tuple, list))
    if split:
        if len(src) != 3:
            raise ValueError(f"{op}: a split source is (q_or_qg, k, v)")
        qs, ks, vs = src
    else:
        qs = ks = vs = src
    needed = {"q": (qs, 0, gq * H * D)}
    if G:
        kb = 0 if split else gq * H * D
        needed["k"] = (ks, kb, kb + G * D)
        if kv_from_k:
            vs = ks
            needed["v"] = needed["k"]
        else:
            vb = 0 if split else kb + G * D
            needed["v"] = (vs, vb, vb + G * D)
    T = None
    for role, (t, _, end) in needed.items():
        if t is None:
            raise ValueError(f"{op}: no source for {role}")
        _check_tile(op, f"the {role} source", t)
        tt, w = _rows_shape(op, f"the {role} source", t, T)
        T = tt
        if w < end:
            raise ValueError(f"{op}: the {role} source is {w} wide, its layout needs {end} columns")
    if not 1 <= T <= 4:
        raise ValueError(f"{op}: {T} token rows (1 to 4)")
    if R:
        for name, t in (("cos", cos), ("sin", sin)):
            if t is None:
                raise ValueError(f"{op}: {name} is needed for rotary_dim {R}")
            _check_tile(op, name, t)
            _rows_shape(op, name, t, T, R)
    q_norm = (q_weight is not None) if q_norm is None else bool(q_norm)
    k_norm = (k_weight is not None) if k_norm is None else bool(k_norm)
    if q_norm and q_weight is None:
        raise ValueError(f"{op}: q_norm=True requires q_weight")
    if k_norm and k_weight is None:
        raise ValueError(f"{op}: k_norm=True requires k_weight")
    for name, t in (("q_weight", q_weight), ("k_weight", k_weight)):
        if t is not None:
            _check_tile(op, name, t)
            s = list(t.shape)
            if s[-1] != D or len(s) != 4 or s[0] * s[1] * s[2] != 1:
                raise ValueError(f"{op}: {name} {s} must be [1, 1, 1, {D}]")
    device = qs.device()
    hpc, cs = int(heads_per_core), int(col_split)
    if not 1 <= hpc <= 32:
        raise ValueError(f"{op}: heads_per_core {hpc} (1 to 32)")
    if cs < 1:
        raise ValueError(f"{op}: col_split {cs}")
    ck = None
    if cache is not None:
        if T != 1:
            raise ValueError(f"{op}: the cache option writes one token a call, got {T}")
        if G == 0:
            raise ValueError(f"{op}: the cache option needs KV heads")
        ck, cv, pos, pt, ring, paged, crow = _check_cache(cache, device, G, D)

    # the roles: (name, heads, source, first tile column, tiles between heads, norm, weight, rotary tiles)
    roles = [("q", H, qs, 0, (2 if gate == "interleaved" else 1) * nt, q_norm, q_weight, rt)]
    if G:
        kcol = 0 if split else gq * H * nt
        roles.append(("k", G, ks, kcol, nt, k_norm, k_weight, rt))
        vcol = kcol if kv_from_k else (0 if split else kcol + G * nt)
        roles.append(("v", G, vs, vcol, nt, v_norm, None, 0))
    sets = []  # (role index, token, first head, end head, units u0, u1)
    for ri, (_, n, *_r, rot) in enumerate(roles):
        units = _units(nt, rot)
        if cs > units:
            raise ValueError(f"{op}: col_split {cs} over {units} column units (rotary pairs and single tiles)")
        for t in range(T):
            for row in range(0, n, TILE):
                end = min(row + TILE, n)
                for h in range(row, end, hpc):
                    for u0, u1 in _split(units, cs):
                        sets.append((ri, t, h, min(h + hpc, end), u0, u1))
    gout = (gate != "none") and bool(gate_out)
    gtiles = H * nt
    ng = 0
    if gout:
        ng = int(gate_cores) if gate_cores else min(gtiles, max(1, gtiles // 8))
        if not 1 <= ng <= gtiles:
            raise ValueError(f"{op}: gate_cores {ng} over {gtiles} gate tiles")
    cores = _cores(device, len(sets) + ng, op)
    # circular buffers per core (the largest role's)
    m = 2 * (rt // 2) + (nt - rt)
    cb_bytes = (nt + m + 2 * max(rt, 1) + 1) * TB + (nt + 1 + m) * FB + m * TB + nt * TB + (TB + 256 + 4 * 1024)
    _fit(device, op, cb_bytes)
    if cache is not None and paged and 4 * list(pt.shape)[-1] > 4 * 1024 - 64:
        raise ValueError(f"{op}: the page table holds more than {(4 * 1024 - 64) // 4} blocks")

    # outputs
    def alloc(shape):
        return ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config)

    outs = {"q": alloc([1, T, H, D])}
    if G and cache is None:
        outs["k"] = alloc([1, T, G, D])
        outs["v"] = alloc([1, T, G, D])
    gt = alloc([1, 1, T, H * D]) if gout else None

    kernels, ios = [], [qs, ks, vs]
    for ri, (name, n, s, col, stride, norm, weight, rot) in enumerate(roles):
        mine = [(cores[i], st) for i, st in enumerate(sets) if st[0] == ri]
        crs = _crs([c for c, _ in mine])
        compute = bool(norm) or rot > 0
        w = weight if weight is not None else s
        cs_t = cos if rot else s
        sn_t = sin if rot else s
        to_cache = cache is not None and name in ("k", "v")
        out = s if to_cache else outs[name]
        cache_t = (ck if name == "k" else cv) if to_cache else out
        pos_t = pos if to_cache else out
        pt_t = pt if (to_cache and paged) else out
        reader_ct = _accessor(s) + _accessor(w) + _accessor(cs_t) + _accessor(sn_t)
        writer_ct = _accessor(out) + _accessor(cache_t) + _accessor(pos_t) + _accessor(pt_t)
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        hr = -(-n // TILE)
        for c, (_, t, h0, h1, u0, u1) in mine:
            pa, pb, sa, sb = _part(nt, rot, u0, u1)
            rd[c.x][c.y] = [
                s.buffer_address(),
                col,
                stride,
                t,
                h0,
                h1,
                nt,
                rot,
                pa,
                pb,
                sa,
                sb,
                int(bool(norm)),
                weight.buffer_address() if (norm and weight is not None) else 0,
                cos.buffer_address() if rot else 0,
                sin.buffer_address() if rot else 0,
            ]
            r0 = h0 % TILE
            r1 = TILE if h1 == n else h1 - (h0 - r0)
            wr[c.x][c.y] = [
                out.buffer_address(),
                (t * hr + h0 // TILE) * nt,
                r0,
                r1,
                nt,
                rot,
                pa,
                pb,
                sa,
                sb,
                int(not compute),
                int(to_cache),
                cache_t.buffer_address() if to_cache else 0,
                pos.buffer_address() if to_cache else 0,
                pt.buffer_address() if (to_cache and paged) else 0,
                int(paged) if to_cache else 0,
                G,
                (crow // TILE) if to_cache else 0,
                ring if to_cache else 0,
                h0,
                h1 - h0,
                (4 * list(pt.shape)[-1]) if (to_cache and paged) else 0,
                (list(pt.shape)[-1]) if (to_cache and paged) else 0,
            ]
            cp[c.x][c.y] = [pa, pb, sa, sb, nt, rot, int(bool(norm)), _bits(eps), _bits(1.0 / D)]
        kernels.append(_kernel("prep_reader.cpp", crs, reader_ct, rd, ttnn.ReaderConfigDescriptor()))
        kernels.append(_kernel("prep_writer.cpp", crs, writer_ct, wr, ttnn.WriterConfigDescriptor()))
        if compute:
            kernels.append(_kernel("prep_compute.cpp", crs, [], cp, _compute_config([P_CB["f"], P_CB["y"]])))
        if to_cache:
            ios += [cache_t, pos] + ([pt] if paged else [])
    if gout:
        gcol = nt if gate == "interleaved" else H * nt
        gstride = 2 * nt if gate == "interleaved" else nt
        gcores = cores[len(sets) :]
        rd = ttnn.RuntimeArgs()
        for c, (a, b) in zip(gcores, _split(gtiles, ng)):
            rd[c.x][c.y] = [qs.buffer_address(), gcol, gstride, nt, T, a, b, gt.buffer_address()]
        kernels.append(
            _kernel("prep_gate.cpp", _crs(gcores), _accessor(qs) + _accessor(gt), rd, ttnn.ReaderConfigDescriptor())
        )
    allc = _crs(cores)
    bf, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        _cb(P_CB["x"], bf, TB, nt, allc),
        _cb(P_CB["w"], bf, TB, m, allc),
        _cb(P_CB["cos"], bf, TB, max(rt, 1), allc),
        _cb(P_CB["sin"], bf, TB, max(rt, 1), allc),
        _cb(P_CB["one"], bf, TB, 1, allc),
        _cb(P_CB["sq"], f32, FB, nt, allc),
        _cb(P_CB["f"], f32, FB, 1, allc),
        _cb(P_CB["y"], f32, FB, m, allc),
        _cb(P_CB["scr"], bf, TB, nt, allc),
        _cb(P_CB["wscr"], bf, TB + 256 + 4 * 1024, 1, allc),
        _cb(P_CB["out"], bf, TB, m, allc),
    ]
    program = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    io = list(ios) + [t for t in (q_weight, k_weight, cos, sin) if t is not None]
    io += list(outs.values()) + ([gt] if gt is not None else [])
    seen = set()
    io = [t for t in io if not (id(t) in seen or seen.add(id(t)))]
    ttnn.generic_op(io, program)
    return outs["q"], outs.get("k"), outs.get("v"), gt


def gated_join(
    o,
    gate=None,
    *,
    heads,
    head_dim,
    gate_mode="vector",
    gate_offset=0,
    memory_config=ttnn.L1_MEMORY_CONFIG,
    cores=None,
):
    """y [1, 1, T, H D]: o's heads joined into one row a token, times sigmoid(gate) (module docstring)."""
    op = "gated_join"
    H, D = int(heads), int(head_dim)
    if not 1 <= H <= 64:
        raise ValueError(f"{op}: {H} heads (1 to 64)")
    if D <= 0 or D % TILE:
        raise ValueError(f"{op}: head_dim {D} (a multiple of 32)")
    if gate_mode not in MODES:
        raise ValueError(f"{op}: gate_mode {gate_mode!r}, one of {MODES}")
    _check_tile(op, "o", o)
    s = list(o.shape)
    if len(s) != 4 or s[0] != 1 or s[2] < H or s[3] != D:
        raise ValueError(f"{op}: o must be [1, T, {H}, {D}] (rows past {H} unread), got {s}")
    T = s[1]
    if not 1 <= T <= 4:
        raise ValueError(f"{op}: {T} token rows (1 to 4)")
    nt = D // TILE
    off = int(gate_offset)
    if off < 0:
        raise ValueError(f"{op}: gate_offset {off}")
    if gate is not None:
        _check_tile(op, "gate", gate)
        _, wg = _rows_shape(op, "gate", gate, T)
        need = TILE * off + (H * D if gate_mode == "vector" else H)
        if wg < need:
            raise ValueError(f"{op}: the gate is {wg} wide, {need} columns are read")
    device = o.device()
    ntiles = H * nt
    g = device.compute_with_storage_grid_size()
    n = int(cores) if cores else min(ntiles, 64, int(g.x) * int(g.y))
    if not 1 <= n <= ntiles:
        raise ValueError(f"{op}: cores {n} over {ntiles} output tiles")
    cl = _cores(device, n, op)
    _fit(device, op, (2 * 2 + 2 + 4) * TB)
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, H * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config
    )
    crs = _crs(cl)
    mode = 0 if gate is None else (1 if gate_mode == "vector" else 2)
    g = gate if gate is not None else o
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    hr = -(-s[2] // TILE)
    for c, (a, b) in zip(cl, _split(ntiles, n)):
        rd[c.x][c.y] = [o.buffer_address(), g.buffer_address(), a, b, nt, T, hr, mode, off]
        wr[c.x][c.y] = [y.buffer_address(), a, b, int(mode == 0)]
        cp[c.x][c.y] = [b - a]
    kernels = [
        _kernel("join_reader.cpp", crs, _accessor(o) + _accessor(g), rd, ttnn.ReaderConfigDescriptor()),
        _kernel("join_writer.cpp", crs, _accessor(y), wr, ttnn.WriterConfigDescriptor()),
    ]
    if mode:
        kernels.append(_kernel("join_compute.cpp", crs, [], cp, _compute_config([])))
    bf = ttnn.bfloat16
    cbs = [
        _cb(J_CB["o"], bf, TB, 2, crs),
        _cb(J_CB["g"], bf, TB, 2, crs),
        _cb(J_CB["scr"], bf, TB, 4, crs),
        _cb(J_CB["y"], bf, TB, 2, crs),
    ]
    io = [o] + ([gate] if gate is not None else []) + [y]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y


def attention_prep_grouped(
    src,
    cos=None,
    sin=None,
    *,
    heads,
    kv_heads,
    head_dim,
    rotary_dim=None,
    caches,
    pos,
    page_table,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
):
    """Single-launch decode Q/K/V head prep + RoPE writing K/V into G separate 1-head paged caches.

    Returns a list of G query tensors [1, 1, H // G, D] ready for per-group decode SDPA.
    Uses the existing prep_reader/prep_compute/prep_writer kernels with one core per group per role.
    """
    op = "attention_prep_grouped"
    H, G, D = int(heads), int(kv_heads), int(head_dim)
    if H <= 0 or G <= 0 or H % G != 0:
        raise ValueError(f"{op}: heads={H} must be a positive multiple of kv_heads={G}")
    gqa = H // G
    if gqa > TILE:
        raise ValueError(f"{op}: group size {gqa} exceeds {TILE}")
    if D <= 0 or D % TILE:
        raise ValueError(f"{op}: head_dim {D} must be a multiple of {TILE}")
    R = D if rotary_dim is None else int(rotary_dim)
    if R < 0 or R > D or R % (2 * TILE):
        raise ValueError(f"{op}: rotary_dim {R} (0 or an even multiple of {TILE} up to {D})")
    _check_tile(op, "src", src)
    T, W = _rows_shape(op, "src", src, T=1)
    if W < (H + 2 * G) * D:
        raise ValueError(f"{op}: src width {W} < {(H + 2 * G) * D}")
    if len(caches) != G:
        raise ValueError(f"{op}: expected {G} (k, v) cache pairs, got {len(caches)}")
    if R:
        for name, t in (("cos", cos), ("sin", sin)):
            if t is None:
                raise ValueError(f"{op}: {name} is required for rotary_dim={R}")
            _check_tile(op, name, t)
            _rows_shape(op, name, t, T=1, width=R)

    device = src.device()
    nt, rt = D // TILE, R // TILE
    # Validate first cache pair + uniform memory configs across all G pairs
    ck0, cv0 = caches[0]
    _, _, pos_t, pt_t, ring, paged, crow = _check_cache(
        {"k": ck0, "v": cv0, "pos": pos, "page_table": page_table}, device, 1, D
    )
    if not paged:
        raise ValueError(f"{op}: grouped caches must be paged")
    for g, (ck_g, cv_g) in enumerate(caches[1:], 1):
        if (
            list(ck_g.shape) != list(ck0.shape)
            or list(cv_g.shape) != list(cv0.shape)
            or ck_g.memory_config() != ck0.memory_config()
            or cv_g.memory_config() != cv0.memory_config()
        ):
            raise ValueError(f"{op}: cache pair {g} differs in shape or memory_config from pair 0")
    if 4 * list(pt_t.shape)[-1] > 4 * 1024 - 64:
        raise ValueError(f"{op}: page table exceeds scratch limit")

    cores = _cores(device, 3 * G, op)
    m = 2 * (rt // 2) + (nt - rt)
    cb_bytes = (nt + m + 2 * max(rt, 1) + 1) * TB + (nt + 1 + m) * FB + m * TB + nt * TB + (TB + 256 + 4 * 1024)
    _fit(device, op, cb_bytes)

    q_list = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, gqa, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config
        )
        for _ in range(G)
    ]

    units = _units(nt, rt)
    pa, pb, sa, sb = _part(nt, rt, 0, units)
    pa_v, pb_v, sa_v, sb_v = _part(nt, 0, 0, _units(nt, 0))
    cs_t = cos if rt else src
    sn_t = sin if rt else src

    q_cores = cores[0:G]
    k_cores = cores[G : 2 * G]
    v_cores = cores[2 * G : 3 * G]

    kernels = []
    # Role 0: Q (G cores, each owns gqa heads of group g -> q_list[g])
    rd_q, wr_q, cp_q = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for g, c in enumerate(q_cores):
        rd_q[c.x][c.y] = [
            src.buffer_address(), g * gqa * nt, nt, 0, 0, gqa, nt, rt, pa, pb, sa, sb, 0, 0,
            cos.buffer_address() if rt else 0, sin.buffer_address() if rt else 0,
        ]
        wr_q[c.x][c.y] = [
            q_list[g].buffer_address(), 0, 0, TILE, nt, rt, pa, pb, sa, sb, int(rt == 0),
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ]
        cp_q[c.x][c.y] = [pa, pb, sa, sb, nt, rt, 0, _bits(1e-6), _bits(1.0 / D)]
    crs_q = _crs(q_cores)
    r_ct_q = _accessor(src) + _accessor(src) + _accessor(cs_t) + _accessor(sn_t)
    w_ct_q = _accessor(q_list[0]) + _accessor(q_list[0]) + _accessor(q_list[0]) + _accessor(q_list[0])
    kernels.append(_kernel("prep_reader.cpp", crs_q, r_ct_q, rd_q, ttnn.ReaderConfigDescriptor()))
    kernels.append(_kernel("prep_writer.cpp", crs_q, w_ct_q, wr_q, ttnn.WriterConfigDescriptor()))
    if rt > 0:
        kernels.append(_kernel("prep_compute.cpp", crs_q, [], cp_q, _compute_config([P_CB["f"], P_CB["y"]])))

    # Role 1: K (G cores, each owns 1 K head -> caches[g][0])
    rd_k, wr_k, cp_k = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    pt_n = list(pt_t.shape)[-1]
    for g, c in enumerate(k_cores):
        rd_k[c.x][c.y] = [
            src.buffer_address(), (H + g) * nt, nt, 0, 0, 1, nt, rt, pa, pb, sa, sb, 0, 0,
            cos.buffer_address() if rt else 0, sin.buffer_address() if rt else 0,
        ]
        wr_k[c.x][c.y] = [
            src.buffer_address(), 0, 0, 1, nt, rt, pa, pb, sa, sb, int(rt == 0),
            1, caches[g][0].buffer_address(), pos_t.buffer_address(), pt_t.buffer_address(),
            1, 1, crow // TILE, ring, 0, 1, 4 * pt_n, pt_n,
        ]
        cp_k[c.x][c.y] = [pa, pb, sa, sb, nt, rt, 0, _bits(1e-6), _bits(1.0 / D)]
    crs_k = _crs(k_cores)
    w_ct_k = _accessor(src) + _accessor(ck0) + _accessor(pos_t) + _accessor(pt_t)
    kernels.append(_kernel("prep_reader.cpp", crs_k, r_ct_q, rd_k, ttnn.ReaderConfigDescriptor()))
    kernels.append(_kernel("prep_writer.cpp", crs_k, w_ct_k, wr_k, ttnn.WriterConfigDescriptor()))
    if rt > 0:
        kernels.append(_kernel("prep_compute.cpp", crs_k, [], cp_k, _compute_config([P_CB["f"], P_CB["y"]])))

    # Role 2: V (G cores, pure copy of 1 V head -> caches[g][1])
    rd_v, wr_v = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for g, c in enumerate(v_cores):
        rd_v[c.x][c.y] = [
            src.buffer_address(), (H + G + g) * nt, nt, 0, 0, 1, nt, 0, pa_v, pb_v, sa_v, sb_v, 0, 0, 0, 0,
        ]
        wr_v[c.x][c.y] = [
            src.buffer_address(), 0, 0, 1, nt, 0, pa_v, pb_v, sa_v, sb_v, 1,
            1, caches[g][1].buffer_address(), pos_t.buffer_address(), pt_t.buffer_address(),
            1, 1, crow // TILE, ring, 0, 1, 4 * pt_n, pt_n,
        ]
    crs_v = _crs(v_cores)
    r_ct_v = _accessor(src) + _accessor(src) + _accessor(src) + _accessor(src)
    w_ct_v = _accessor(src) + _accessor(cv0) + _accessor(pos_t) + _accessor(pt_t)
    kernels.append(_kernel("prep_reader.cpp", crs_v, r_ct_v, rd_v, ttnn.ReaderConfigDescriptor()))
    kernels.append(_kernel("prep_writer.cpp", crs_v, w_ct_v, wr_v, ttnn.WriterConfigDescriptor()))

    allc = _crs(cores)
    bf, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        _cb(P_CB["x"], bf, TB, nt, allc),
        _cb(P_CB["w"], bf, TB, m, allc),
        _cb(P_CB["cos"], bf, TB, max(rt, 1), allc),
        _cb(P_CB["sin"], bf, TB, max(rt, 1), allc),
        _cb(P_CB["one"], bf, TB, 1, allc),
        _cb(P_CB["sq"], f32, FB, nt, allc),
        _cb(P_CB["f"], f32, FB, 1, allc),
        _cb(P_CB["y"], f32, FB, m, allc),
        _cb(P_CB["scr"], bf, TB, nt, allc),
        _cb(P_CB["wscr"], bf, TB + 256 + 4 * 1024, 1, allc),
        _cb(P_CB["out"], bf, TB, m, allc),
    ]
    io = [src, pos_t, pt_t] + [t for t in (cos, sin) if t is not None]
    for ck_g, cv_g in caches:
        io.extend((ck_g, cv_g))
    io.extend(q_list)
    seen = set()
    io = [t for t in io if not (id(t) in seen or seen.add(id(t)))]
    ttnn.generic_op(io, ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return q_list


def gated_join_grouped(o_list, *, heads, head_dim, memory_config=ttnn.L1_MEMORY_CONFIG):
    """Join G per-group decode SDPA outputs [1, 1, H // G, D] into [1, 1, 1, H * D] in one launch."""
    op = "gated_join_grouped"
    G = len(o_list)
    H, D = int(heads), int(head_dim)
    if G <= 0 or H <= 0 or H % G != 0:
        raise ValueError(f"{op}: heads={H} must be divisible by len(o_list)={G}")
    if D <= 0 or D % TILE:
        raise ValueError(f"{op}: head_dim {D} must be a multiple of {TILE}")
    gqa = H // G
    o0 = o_list[0]
    _check_tile(op, "o_list[0]", o0)
    s0 = list(o0.shape)
    if len(s0) != 4 or s0[0] != 1 or s0[1] != 1 or s0[2] < gqa or s0[3] != D:
        raise ValueError(f"{op}: o_list[0] must be [1, 1, {gqa}, {D}], got {s0}")
    for g, og in enumerate(o_list[1:], 1):
        _check_tile(op, f"o_list[{g}]", og)
        if list(og.shape) != s0 or og.memory_config() != o0.memory_config():
            raise ValueError(f"{op}: o_list[{g}] differs in shape or memory_config from o_list[0]")

    device = o0.device()
    nt = D // TILE
    gtiles = gqa * nt
    # Split each group across up to 2 cores when grid allows to maximize join parallelism
    grid = device.compute_with_storage_grid_size()
    per_grp = 2 if (gtiles >= 2 and 2 * G <= grid.x * grid.y) else 1
    cl = _cores(device, G * per_grp, op)
    _fit(device, op, (2 * 2 + 2 + 4) * TB)
    y = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, H * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config
    )
    crs = _crs(cl)
    hr = -(-s0[2] // TILE)
    rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    idx = 0
    for g, og in enumerate(o_list):
        base = g * gtiles
        for a, b in _split(gtiles, per_grp):
            c = cl[idx]
            idx += 1
            rd[c.x][c.y] = [og.buffer_address(), og.buffer_address(), a, b, nt, 1, hr, 0, 0]
            wr[c.x][c.y] = [y.buffer_address(), base + a, base + b, 1]
    kernels = [
        _kernel("join_reader.cpp", crs, _accessor(o0) + _accessor(o0), rd, ttnn.ReaderConfigDescriptor()),
        _kernel("join_writer.cpp", crs, _accessor(y), wr, ttnn.WriterConfigDescriptor()),
    ]
    bf = ttnn.bfloat16
    cbs = [
        _cb(J_CB["o"], bf, TB, 2, crs),
        _cb(J_CB["g"], bf, TB, 2, crs),
        _cb(J_CB["scr"], bf, TB, 4, crs),
        _cb(J_CB["y"], bf, TB, 2, crs),
    ]
    ttnn.generic_op(list(o_list) + [y], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return y
