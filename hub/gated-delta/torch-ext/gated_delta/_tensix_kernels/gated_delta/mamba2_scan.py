# SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run a prompt block with Mamba-2 State-Space Duality through ttNN generic_op."""

import math

import torch
import ttnn
from .gdn_scan import TILE, _opt_level, f32_bits, source, tile_bytes

CHUNK = 64

# CB plan matching kernels/mamba2_scan_{reader,compute,writer}.cpp.
CB = {
    "C": 0,
    "B": 1,
    "x": 2,
    "dt_raw": 3,
    "valid": 4,
    "tril": 5,
    "ones": 6,
    "S0": 7,
    "sa": 8,
    "dt": 9,
    "g": 10,
    "decay": 11,
    "dexp": 12,
    "dfac": 13,
    "lmask": 14,
    "xdt": 15,
    "M": 16,
    "Cdec": 17,
    "Bdect": 18,
    "s1": 19,
    "s2": 20,
    "s3": 21,
    "strict_lower": 22,
    "strict_upper": 23,
    "out": 24,
    "final": 25,
    "wbound": 26,
    "wout": 27,
}

def validate_geometry(num_heads, num_v_heads, head_k_dim, head_v_dim, chunk=CHUNK):
    """Validate Mamba-2 head geometry and return (ct, kt, vt, half_tile)."""
    H, HV, N, P = int(num_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
    if H <= 0 or HV <= 0 or HV % H != 0:
        raise ValueError(f"mamba2_scan: invalid heads H={H}, HV={HV}")
    if N <= 0 or N % TILE != 0:
        raise ValueError(f"mamba2_scan: head_k_dim={N} must be a positive multiple of {TILE}")
    if P <= 0 or P % 16 != 0:
        raise ValueError(f"mamba2_scan: head_v_dim={P} must be a positive multiple of 16")
    if chunk <= 0 or chunk % TILE != 0:
        raise ValueError(f"mamba2_scan: chunk={chunk} must be a positive multiple of {TILE}")
    half_tile = (P % TILE) == 16
    if half_tile and HV % 2 != 0:
        raise ValueError(f"mamba2_scan: half-tile P={P} requires even num_v_heads, got HV={HV}")
    return chunk // TILE, N // TILE, (P + TILE - 1) // TILE, half_tile


def plan_heads(grid_x, grid_y, bh, *, half_tile=False):
    """Distribute bh heads over a (grid_x, grid_y) core grid in column-major order.

    Returns [(x, y, h0, nh), ...]. When half_tile is True, heads are assigned in consecutive
    even/odd pairs (2k, 2k+1) so each shared flat output tile belongs to one core.
    """
    if grid_x <= 0 or grid_y <= 0:
        raise ValueError(f"mamba2_scan: invalid grid ({grid_x}, {grid_y})")
    unit = 2 if half_tile else 1
    if bh <= 0 or bh % unit != 0:
        raise ValueError(f"mamba2_scan: bh={bh} must be a positive multiple of {unit}")
    units = bh // unit
    ncores = min(units, grid_x * grid_y)
    base, extra = divmod(units, ncores)
    out, u0 = [], 0
    for idx in range(ncores):
        nu = base + (1 if idx < extra else 0)
        out.append((idx // grid_y, idx % grid_y, u0 * unit, nu * unit))
        u0 += nu
    return out


def cb_tiles(ct, kt, vt, *, t_tiles=1, half_tile=False, out_flat=True):
    """Tiles per CB matching kernels/mamba2_scan_{reader,compute,writer}.cpp."""
    cc, ck, cv, kv = ct * ct, ct * kt, ct * vt, kt * vt
    scr = max(cc, ck, cv, kv)
    merge = bool(half_tile and out_flat)
    return {
        "C": ck,
        "B": ck,
        "x": cv,
        "dt_raw": ct,
        "valid": ct,
        "tril": cc,
        "ones": cc,
        "S0": kv,
        "sa": kv,
        "dt": ct,
        "g": ct,
        "decay": ct,
        "dexp": ct,
        "dfac": ct,
        "lmask": cc,
        "xdt": cv,
        "M": cc,
        "Cdec": ck,
        "Bdect": kt * ct,
        "s1": scr,
        "s2": scr,
        "s3": scr,
        "strict_lower": cc,
        "strict_upper": cc,
        "out": 2 * cv,
        "final": kv,
        "wbound": max(1, int(t_tiles)) if merge else 1,
        "wout": vt if merge else 1,
    }


def l1_bytes(tiles, page_bytes):
    """Return total circular-buffer L1 bytes per core for a tile-count map and page-byte map."""
    return sum(tiles[name] * page_bytes[name] for name in CB)


def _buffer_formats(x, b, c, state_in, state_out, output):
    fmt = dict.fromkeys(CB, ttnn.float32)
    fmt.update(C=c, B=b, x=x, S0=state_in, final=state_out, out=output,
               wbound=output, wout=output)
    return fmt


def prefill_l1_bytes(rows, heads, value_heads, n, p, chunk, out_dtype, *, state_dtype=None):
    """Workspace for a flat BF16 fused projection."""
    ct, kt, vt, half = validate_geometry(heads, value_heads, n, p, chunk)
    tiles = cb_tiles(ct, kt, vt, t_tiles=-(-rows // TILE), half_tile=half)
    bf16, fp32 = ttnn.bfloat16, ttnn.float32
    state = fp32 if state_dtype is None else state_dtype
    fmt = _buffer_formats(bf16, bf16, bf16, state, state, out_dtype)
    return l1_bytes(tiles, {name: tile_bytes(dtype) for name, dtype in fmt.items()})


def _rows(t):
    s, p = list(t.shape), list(t.padded_shape)
    return math.prod(s[:-2]), s[-2], p[-2], p[-1]


def scan_constants(chunk):
    """Return the host TILE tensor for the four decay masks of a scan chunk."""
    ones = torch.ones(chunk, chunk, dtype=torch.float32)
    masks = torch.stack((ones.tril(), ones, ones.tril(-1), ones.triu(1)))
    return ttnn.from_torch(masks, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)


def _buffer_key(tensor):
    return tensor.memory_config().buffer_type, tensor.buffer_address()


def _require_l1(device, need):
    try:
        view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
        available = view.largest_contiguous_bytes_free_per_bank
    except (AttributeError, RuntimeError):
        return
    if available is not None and need > available:
        raise MemoryError(
            f"mamba2_scan: circular buffers need {need} L1 bytes per worker with {available} available"
        )


def mamba2_scan(
    x,
    B_in,
    C_in,
    dt,
    initial_state=None,
    *,
    num_heads,
    num_v_heads,
    head_k_dim=128,
    head_v_dim=64,
    raw_gates,
    ssm_d,
    ssm_floor=None,
    chunk=CHUNK,
    flat=True,
    x_col=0,
    b_col=0,
    c_col=0,
    dt_col=0,
    out_flat=None,
    out_dtype=ttnn.bfloat16,
    state_dtype=ttnn.float32,
    memory_config=None,
    out_state=None,
    out=None,
    constants=None,
    prepare=False,
):
    """Run chunked Mamba-2 SSD scan on device; returns (y, final_state).

    x, B_in, C_in:
      - flat=True: [B, T, W] bf16/fp32 TILE interleaved (may all be the same fused conv output).
        x_col, b_col, c_col are starting tile columns (multiples of 32 elements).
      - flat=False: x is [B*HV, T, P], B_in and C_in are [B*H, T, N].
    dt: [B, T, W_dt] bf16/fp32 TILE interleaved; head hv is at element column dt_col + hv.
    initial_state: [B, HV, N, P] (or [B*HV, N, P]) fp32/bf16 TILE interleaved, or None (zeros).
    raw_gates: (a_neg, dt_bias), HV floats each (-exp(A_log) <= 0 and dt_bias).
    ssm_d: HV floats (skip connection D per head).
    ssm_floor: optional positive float lower clamp on dt (None or <= 0 disables clamp).
    out_state: optional destination tensor for final state (may be initial_state).
    prepare: finalize the descriptor without enqueueing. Supply allocated output, state and constants.
    """
    device = x.device()
    H, HV, N, P = num_heads, num_v_heads, head_k_dim, head_v_dim
    ct, kt, vt, half_tile = validate_geometry(H, HV, N, P, chunk)
    if out_flat is None:
        out_flat = flat
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if mc.is_sharded():
        raise ValueError("mamba2_scan: output memory must be interleaved")
    if prepare and (out is None or out_state is None or constants is None):
        raise ValueError("mamba2_scan: prepare requires allocated output, state and constants")

    a_neg, dt_bias = (list(map(float, arr)) for arr in raw_gates)
    d_list = list(map(float, ssm_d))
    if len(a_neg) != HV or len(dt_bias) != HV or len(d_list) != HV:
        raise ValueError(f"mamba2_scan: expected HV={HV} gate/D parameters")
    floor = 0.0 if ssm_floor is None else float(ssm_floor)
    if not all(map(math.isfinite, (*a_neg, *dt_bias, *d_list, floor))):
        raise ValueError("mamba2_scan: gate parameters, D and the dt floor must be finite")
    if any(a > 0 for a in a_neg):
        raise ValueError("mamba2_scan: a_neg must be nonpositive")
    floor_bits = f32_bits(max(0.0, floor))

    for name, ten in (
        ("x", x),
        ("B_in", B_in),
        ("C_in", C_in),
        ("dt", dt),
        ("initial_state", initial_state),
        ("out_state", out_state),
        ("out", out),
        ("constants", constants),
    ):
        if ten is None:
            continue
        if (
            ten.device() != device
            or ten.layout != ttnn.TILE_LAYOUT
            or ten.memory_config().is_sharded()
            or ten.dtype not in (ttnn.bfloat16, ttnn.float32)
        ):
            raise ValueError(
                f"mamba2_scan: {name} must be an interleaved BF16 or FP32 tile tensor on the input device"
            )
        if len(ten.shape) < 2 or list(ten.padded_shape)[-2:] != [
            -(-size // TILE) * TILE for size in list(ten.shape)[-2:]
        ]:
            raise ValueError(f"mamba2_scan: {name} needs canonical tile pitches")

    for name, ten in (("x", x), ("B_in", B_in), ("C_in", C_in), ("dt", dt)):
        if len(ten.shape) < 2:
            raise ValueError(f"mamba2_scan: {name} shape={ten.shape} must have rank >= 2")

    B, T, Tp, dt_w = _rows(dt)
    if T <= 0:
        raise ValueError(f"mamba2_scan: T={T} must be positive")
    if dt_col < 0 or dt_col + HV > dt.shape[-1]:
        raise ValueError(f"mamba2_scan: dt_col={dt_col} + HV={HV} exceeds dt width {dt.shape[-1]}")
    Tt = Tp // TILE
    for name, ten in (("x", x), ("B_in", B_in), ("C_in", C_in)):
        _, t_len, tp_len, _ = _rows(ten)
        if t_len != T or tp_len != Tp:
            raise ValueError(f"mamba2_scan: {name} T={t_len}/{tp_len} differs from dt T={T}/{Tp}")
    if flat:
        x_tiles_total = (HV * P) // TILE
        pitches = [_rows(ten)[3] // TILE for ten in (x, B_in, C_in)]
        for name, ten, col, need in (
            ("x", x, x_col, x_tiles_total),
            ("B_in", B_in, b_col, H * kt),
            ("C_in", C_in, c_col, H * kt),
        ):
            lead, _, _, w_pad = _rows(ten)
            if lead != B or col < 0 or (col + need) * TILE > ten.shape[-1]:
                raise ValueError(
                    f"mamba2_scan: {name} shape={ten.shape} padded={ten.padded_shape} "
                    f"cannot hold col={col} + {need} tiles for B={B}"
                )
    else:
        pitches = [vt, kt, kt]
        if _rows(x)[0] != B * HV or _rows(B_in)[0] != B * H or _rows(C_in)[0] != B * H:
            raise ValueError("mamba2_scan: head-major leading dimensions do not match B*HV / B*H")
        if x.shape[-1] != P or B_in.shape[-1] != N or C_in.shape[-1] != N:
            raise ValueError(
                f"mamba2_scan: flat=False expects trailing dims x={P}, B_in={N}, C_in={N}; "
                f"got x={x.shape[-1]}, B_in={B_in.shape[-1]}, C_in={C_in.shape[-1]}"
            )

    BH = B * HV
    for name, st in (("initial_state", initial_state), ("out_state", out_state)):
        if st is None:
            continue
        shape = tuple(st.shape)
        if len(shape) < 2 or shape[-2:] != (N, P) or math.prod(shape[:-2]) != BH:
            raise ValueError(
                f"mamba2_scan: {name} shape={st.shape} does not match "
                f"leading {BH} and trailing ({N}, {P})"
            )

    reads = {_buffer_key(ten) for ten in (x, B_in, C_in, dt, constants) if ten is not None}
    if out_state is not None and _buffer_key(out_state) in reads:
        raise ValueError("mamba2_scan: out_state aliases a scan input")
    if out is not None and (
        _buffer_key(out) in reads
        or any(_buffer_key(out) == _buffer_key(ten) for ten in (initial_state, out_state) if ten is not None)
    ):
        raise ValueError("mamba2_scan: out aliases a scan buffer")

    NC = -(-T // chunk)
    tiles = cb_tiles(ct, kt, vt, t_tiles=Tt, half_tile=half_tile, out_flat=out_flat)
    state_in = initial_state.dtype if initial_state is not None else ttnn.float32
    fmt = _buffer_formats(x.dtype, B_in.dtype, C_in.dtype, state_in, state_dtype, out_dtype)
    f32s = int(state_dtype == ttnn.float32)
    page_bytes = {name: tile_bytes(fmt[name]) for name in CB}
    if constants is not None and (
        list(constants.shape) != [4, chunk, chunk] or constants.dtype != ttnn.float32
    ):
        raise ValueError("mamba2_scan: constants must be [4, chunk, chunk] FP32 tiles")
    cb_bytes = l1_bytes(tiles, page_bytes)
    _require_l1(device, cb_bytes)
    o_shape = [B, T, HV * P] if out_flat else [BH, T, P]
    if out is not None and (list(out.shape) != o_shape or out.dtype != out_dtype):
        raise ValueError(f"mamba2_scan: out must have shape {o_shape} and dtype {out_dtype}")
    o = out if out is not None else ttnn.allocate_tensor_on_device(
        ttnn.Shape(o_shape), out_dtype, ttnn.TILE_LAYOUT, device, mc
    )
    if out_state is not None:
        if out_state.dtype != state_dtype:
            raise ValueError(
                f"mamba2_scan: out_state dtype={out_state.dtype} does not match state_dtype={state_dtype}"
            )
        s_out = out_state
    else:
        s_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([B, HV, N, P]), state_dtype, ttnn.TILE_LAYOUT, device, mc
        )

    if mc.buffer_type == ttnn.BufferType.L1 and (out is None or out_state is None):
        _require_l1(device, cb_bytes)
    consts = constants if constants is not None else ttnn.to_device(
        scan_constants(chunk), device, ttnn.DRAM_MEMORY_CONFIG
    )

    g = device.compute_with_storage_grid_size()
    work = plan_heads(g.x, g.y, BH, half_tile=half_tile)
    coords = [(ttnn.CoreCoord(cx, cy), h0, nh) for cx, cy, h0, nh in work]
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in coords])

    cbs = [
        ttnn.CBDescriptor(
            total_size=tiles[name] * page_bytes[name],
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=CB[name], data_format=fmt[name], page_size=page_bytes[name]
                )
            ],
        )
        for name in CB
    ]

    state_t = initial_state if initial_state is not None else consts
    reader_ct = [ct, kt, vt, int(half_tile)]
    for t in (x, B_in, C_in, dt, consts, state_t):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [ct, kt, vt, int(half_tile)]
    for t in (o, s_out):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    max_nh = max(nh for _, _, nh in coords)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, h0, nh in coords:
        rd[c.x][c.y] = [
            h0,
            nh,
            NC,
            T,
            Tt,
            H,
            HV,
            int(flat),
            pitches[0],
            pitches[1],
            pitches[2],
            x_col,
            b_col,
            c_col,
            dt_w // TILE,
            dt_col,
            tile_bytes(dt.dtype),
            x.buffer_address(),
            B_in.buffer_address(),
            C_in.buffer_address(),
            dt.buffer_address(),
            consts.buffer_address(),
            state_t.buffer_address(),
            int(initial_state is not None),
        ]
        wr[c.x][c.y] = [
            h0,
            nh,
            NC,
            Tt,
            HV,
            int(out_flat),
            o.buffer_address(),
            s_out.buffer_address(),
        ]
        per_head = []
        for bh in range(h0, h0 + nh):
            hv = bh % HV
            per_head.extend([f32_bits(a_neg[hv]), f32_bits(dt_bias[hv]), f32_bits(d_list[hv])])
        per_head.extend([0, 0, 0] * (max_nh - nh))
        cp[c.x][c.y] = [nh, NC, *per_head]

    def compute_config():
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        )
        if f32s:
            utd = [ttnn.UnpackToDestMode.Default] * 64
            utd[CB["sa"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if fmt["S0"] == ttnn.float32:
                utd[CB["S0"]] = ttnn.UnpackToDestMode.UnpackToDestFp32
            cfg.unpack_to_dest_mode = utd
        return cfg

    def kernel(name, ct_args, rt, config, opt=None, defines=""):
        kw = {} if opt is None else {"opt_level": opt}
        return ttnn.KernelDescriptor(
            kernel_source=defines + source(name),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=ct_args,
            runtime_args=rt,
            config=config,
            **kw,
        )

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("mamba2_scan_reader.cpp", reader_ct, rd, ttnn.ReaderConfigDescriptor()),
            kernel("mamba2_scan_writer.cpp", writer_ct, wr, ttnn.WriterConfigDescriptor()),
            kernel(
                "mamba2_scan_compute.cpp",
                # Include max_nh so program caches distinguish variable per-core runtime-arg lengths.
                [ct, kt, vt, tiles["s1"], 4, f32s, floor_bits, max_nh],
                cp,
                compute_config(),
                _opt_level("O2"),
                "#define INP_FLOAT32 1\n",
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )

    seen = {id(o), id(s_out)}
    io = []
    for t in (x, B_in, C_in, dt, consts):
        if id(t) not in seen:
            seen.add(id(t))
            io.append(t)
    if initial_state is not None and id(initial_state) not in seen:
        seen.add(id(initial_state))
        io.append(initial_state)

    if prepare:
        ttnn.experimental.prepare_generic_op([*io, o, s_out], program)
    else:
        ttnn.generic_op([*io, o, s_out], program)
    return o, s_out


def torch_recurrent(x, B_in, C_in, dt_raw, a_neg, dt_bias, ssm_d, initial_state=None, *, dt_floor=0.0):
    """Exact sequential Mamba-2 recurrence in float64.

    x: [B, T, HV, P], B_in/C_in: [B, T, H, N], dt_raw: [B, T, HV],
    a_neg/dt_bias/ssm_d: [HV], initial_state: [B, HV, N, P] or None.
    Returns (y [B, T, HV, P], final_state [B, HV, N, P]) in float64.
    """
    x64 = x.to(torch.float64)
    B64 = B_in.to(torch.float64)
    C64 = C_in.to(torch.float64)
    dt64 = dt_raw.to(torch.float64)
    a64 = torch.as_tensor(a_neg, dtype=torch.float64, device=x.device)
    db64 = torch.as_tensor(dt_bias, dtype=torch.float64, device=x.device)
    d64 = torch.as_tensor(ssm_d, dtype=torch.float64, device=x.device)

    bsz, t_len, hv, p_dim = x64.shape
    h_grp, n_dim = B64.shape[2], B64.shape[3]
    g_rep = hv // h_grp
    B_exp = B64.repeat_interleave(g_rep, dim=2)
    C_exp = C64.repeat_interleave(g_rep, dim=2)

    dt = torch.nn.functional.softplus(dt64 + db64.view(1, 1, hv))
    if dt_floor and dt_floor > 0.0:
        dt = torch.clamp(dt, min=float(dt_floor))
    decay = torch.exp(dt * a64.view(1, 1, hv))

    state = (
        torch.zeros((bsz, hv, n_dim, p_dim), dtype=torch.float64, device=x.device)
        if initial_state is None
        else initial_state.to(torch.float64).clone()
    )
    ys = []
    for t in range(t_len):
        dec_t = decay[:, t, :, None, None]
        dt_t = dt[:, t, :, None, None]
        x_t = x64[:, t]  # [B, HV, P]
        b_t = B_exp[:, t]  # [B, HV, N]
        c_t = C_exp[:, t]  # [B, HV, N]
        state = state * dec_t + b_t.unsqueeze(-1) * (x_t.unsqueeze(-2) * dt_t)
        y_t = torch.einsum("bhn,bhnp->bhp", c_t, state) + x_t * d64.view(1, hv, 1)
        ys.append(y_t)
    return torch.stack(ys, dim=1), state
