# SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run prompt causal conv1d with four taps, optional bias/fp32 accumulation, and SiLU on fused channels.

Default mode (bias=None, fp32_acc=False, split_state=True):
The device kernel (kernels/gdn_pconv_*.cpp) matches upstream's _causal_conv1d_fir
(tenstorrent/tt-metal v0.81.1, models/experimental/gated_attention_gated_deltanet/tt/
ttnn_gated_deltanet.py, Apache-2.0): the same SFPU steps in the same order (mul_binary_tile,
three addcmul_tile, silu_tile, Dst in 16-bit mode), with the shifted copies of x made by exact
0/1 matmuls instead of the concat, slices and layout conversions around them. It reads x in place
from the fused projection output's columns and also writes the new conv state, whole and split
into q, k, and v, as required by the prefill interface.

  out, state, conv_q, conv_k, conv_v = prefill_conv(x, state, taps, channels=C, q_dim=.., k_dim=..)

Opt-in Mamba-2 mode (fp32_acc=True, optional bias, split_state=False, optional in-place out_state):
Accumulates the four tap products and optional bias in fp32 Dst in gdn_conv / fold_conv order
before SiLU, supports T = 1 .. 2048 tokens in one launch, and updates the fused conv state [1, 3, C]
in place when out_state is state (disjoint channel tiles per core; each tile's old state is read
before its new state is written). Returns (out, fused_state).

x: [1, T, W] bf16 TILE (x = its columns x_col .. x_col + C); state: [1, 3, C] bf16 TILE or
None (zeros); taps: 4 tensors [1, 1, C] bf16 TILE (tap k for x(t - 3 + k)); bias: optional
[1, 1, C] bf16 TILE (requires fp32_acc=True). The taps (and bias) are row-replicated on the host
once per tensor tuple (the first call reads them back, so it must run before a trace capture), as
gdn_conv does."""

import ttnn
from .gdn_conv import plan
from .gdn_scan import TILE, source

CB = {"x": 0, "s": 1, "w": 2, "k": 3, "out": 16, "ns": 17}
CB_SH = 4  # CB index for four staged BF16 tiles in the FP32 path
MAX_RT = 64  # T up to 2048 a call (cb_x holds 2 RT tiles)


CALLS = [0]  # prefill_conv calls; tests use this to check dispatch
_WREP = {}
_CONSTS = {}


def _mesh_shards(device, t):
    n = int(device.get_num_devices()) if callable(getattr(device, "get_num_devices", None)) else 1
    if n <= 1:
        return [ttnn.to_torch(t)]
    devs = list(ttnn.get_device_tensors(t))
    if len(devs) == n:
        return [ttnn.to_torch(dt) for dt in devs]
    base = ttnn.to_torch(devs[0] if devs else t)
    return [base for _ in range(n)]


def _wrep(device, taps, C, bias=None, *, retain=True):
    """The taps (and optional bias) with row 0 copied to all 32 rows: [(4 or 5) * 32, C] bf16, page k * C / 32 + ct."""
    items = (*taps, bias) if bias is not None else taps
    key = (id(device), *(id(t) for t in items), C)
    if not retain or key not in _WREP:
        import torch

        n_chips = int(device.get_num_devices()) if callable(getattr(device, "get_num_devices", None)) else 1
        w_per_chip = list(zip(*(_mesh_shards(device, t) for t in items)))
        nw = len(items)
        reps = [
            torch.stack([wk.flatten()[:C].expand(TILE, C) for wk in w_per_chip[r]])
            .reshape(nw * TILE, C)
            .contiguous()
            for r in range(n_chips)
        ]
        if n_chips > 1:
            dev = ttnn.from_torch(
                torch.cat(reps, dim=0),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
            )
        else:
            dev = ttnn.from_torch(
                reps[0],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        if not retain:
            return dev
        _WREP[key] = (items, dev)  # held with the source tensors, so their ids are not reused
    return _WREP[key][1]


def consts(T):
    """The 12 constant 0/1 tiles (torch [12, 32, 32]) and (NS_PREV, NS_STATE) for T tokens."""
    import torch

    k = torch.zeros(12, TILE, TILE)
    for s in (1, 2, 3):
        for r in range(TILE):
            if r >= s:
                k[s - 1, r, r - s] = 1  # L_s: row r <- x's row r - s, this row tile
            else:
                k[3 + s - 1, r, TILE + r - s] = 1  # C_s: the previous row tile's row 32 + r - s
                k[6 + s - 1, r, 3 + r - s] = (
                    1  # P_s: the conv state's row 3 + r - s (x(r - s), r - s < 0)
                )
    last = (T - 1) // TILE
    prev = state = False
    for j in range(3):
        u = (
            T - 3 + j
        )  # the new state's row j is x(u); x(-1) .. x(-3) are the old state's rows 2 .. 0
        if u >= last * TILE:
            k[9, j, u - last * TILE] = 1
        elif u >= 0:
            k[10, j, u - (last - 1) * TILE] = 1
            prev = True
        else:
            k[11, j, 3 + u] = 1
            state = True
    return k, prev, state


def _consts(device, T):
    # the tiles depend on T only through (T - 1) mod 32 and T < 3 (the old state's rows): at most 34 tensors
    key = (id(device), min(T, 3), (T - 1) % TILE)
    if key not in _CONSTS:
        k, prev, state = consts(T)
        dev = ttnn.from_torch(
            k.reshape(12 * TILE, TILE),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        _CONSTS[key] = (dev, prev, state)
    return _CONSTS[key]


def convolution_constants():
    """Host TILE tensor for FP32 convolution's nine shift selectors."""
    k, _, _ = consts(3)
    return ttnn.from_torch(k[:9].reshape(9 * TILE, TILE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def convolution_weights(taps, bias):
    """Host TILE tensor of FP32 convolution's row-replicated BF16 taps and bias."""
    import torch

    rows = (*taps, bias) if bias is not None else taps
    packed = torch.cat([row.flatten().expand(TILE, -1) for row in rows]).contiguous()
    return ttnn.from_torch(packed, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def _conv_tiles(rows, bias, fp32_acc):
    nw = 5 if bias else 4
    rt = -(-rows // TILE)
    return {"x": 2 * rt, "s": 2, "w": 2 * nw, "k": 9 if fp32_acc else 12, "out": 2, "ns": 2}


def prefill_l1_bytes(rows, *, has_bias):
    """Circular buffer space per worker for FP32 prompt convolution."""
    return 2 * TILE * TILE * (sum(_conv_tiles(rows, has_bias, True).values()) + 4)


def fits(x, state, taps, C, bias=None, *, fp32_acc=False, allow_t1=False):
    """Whether prefill_conv takes this call (else the stock path)."""
    shape = list(x.shape)
    t_min = 1 if allow_t1 else 2  # default T = 1 is the DeltaNet decode step's conv
    bias_ok = (
        bias is None
        if not fp32_acc
        else (
            bias is None
            or (
                list(bias.shape) == [1, 1, C]
                and bias.dtype == ttnn.bfloat16
                and bias.layout == ttnn.TILE_LAYOUT
            )
        )
    )
    return (
        bias_ok
        and len(taps) == 4
        and all(
            list(t.shape) == [1, 1, C] and t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT
            for t in taps
        )
        and len(shape) == 3
        and shape[0] == 1
        and t_min <= shape[1] <= MAX_RT * TILE
        and C % TILE == 0
        and x.dtype == ttnn.bfloat16
        and x.layout == ttnn.TILE_LAYOUT
        and not x.memory_config().is_sharded()
        and (
            state is None
            or (
                not isinstance(state, (list, tuple))  # the stock path also takes [B, 1, D] rows
                and list(state.shape) == [1, 3, C]
                and state.dtype == ttnn.bfloat16
                and state.layout == ttnn.TILE_LAYOUT
                and not state.memory_config().is_sharded()
            )
        )
    )


def _buffer_key(tensor):
    return tensor.memory_config().buffer_type, tensor.buffer_address()


def prefill_conv(
    x,
    state,
    taps,
    *,
    channels,
    q_dim=None,
    k_dim=None,
    x_col=0,
    bias=None,
    fp32_acc=False,
    split_state=True,
    out_state=None,
    memory_config=None,
    out=None,
    replica=None,
    kernel_constants=None,
    prepare=False,
):
    """Run prompt convolution on batch 1 and 2 to 2048 tokens (1 to 2048 when split_state=False or fp32_acc=True).

    x is interleaved bf16 TILE; state is None or interleaved bf16 TILE [1, 3, C].
    Four bf16 TILE taps have shape [1, 1, C]; optional bias [1, 1, C] bf16 TILE requires
    fp32_acc=True. C and x_col are multiples of 32.
    When split_state=True (default), q_dim and k_dim are multiples of 32 with q_dim + k_dim < C,
    and (out, fused, cq, ck, cv) is returned.
    When split_state=False, only (out, fused) is returned, and out_state may be passed (including
    state itself for race-free in-place state update across disjoint channel tiles).
    The FP32 path accepts a caller-owned weight replica, selector tensor and destinations.
    With prepare=True, finalize using those buffers without enqueueing.
    """
    device = x.device()
    C = channels
    T = x.shape[1]
    use_bias = bias is not None
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if mc.is_sharded():
        raise ValueError("gdn_pconv: output memory must be interleaved")
    if use_bias and not fp32_acc:
        raise ValueError("gdn_pconv: bias requires fp32_acc=True")
    allow_t1 = bool(fp32_acc or not split_state)
    assert fits(x, state, taps, C, bias=bias, fp32_acc=fp32_acc, allow_t1=allow_t1), (
        "gdn_pconv: this call is not supported (use the stock path)"
    )
    if fp32_acc:
        if x_col % TILE or not 0 <= x_col <= x.shape[-1] - C:
            raise ValueError("gdn_pconv: convolution columns exceed the logical input")
        if list(x.padded_shape)[-2:] != [-(-dim // TILE) * TILE for dim in list(x.shape)[-2:]]:
            raise ValueError("gdn_pconv: input needs canonical tile pitches")
        if state is not None and list(state.padded_shape) != [1, TILE, C]:
            raise ValueError("gdn_pconv: invalid convolution state pitch")
    else:
        CALLS[0] += 1
        assert x_col % TILE == 0
    if prepare and (split_state or not fp32_acc or any(
        buf is None for buf in (replica, kernel_constants, out, out_state)
    )):
        raise ValueError("gdn_pconv: prepare requires the allocated FP32 convolution buffers")
    if fp32_acc or out is not None or out_state is not None:
        for ten in (state, replica, kernel_constants, out, out_state):
            if ten is not None and ten.device() != device:
                raise ValueError("gdn_pconv: kernel buffers must be on the input device")
    if out is not None or out_state is not None:
        reads = {_buffer_key(ten) for ten in (x, replica, kernel_constants) if ten is not None}
        reads.update(
            _buffer_key(ten) for ten in (*taps, bias)
            if ten is not None and ttnn.is_tensor_storage_on_device(ten) and ten.device() == device
        )
        if out_state is not None and _buffer_key(out_state) in reads:
            raise ValueError("gdn_pconv: out_state aliases a convolution input")
        if out is not None and (
            _buffer_key(out) in reads
            or any(_buffer_key(out) == _buffer_key(ten) for ten in (state, out_state) if ten is not None)
        ):
            raise ValueError("gdn_pconv: out aliases a convolution buffer")
    if split_state:
        assert (
            q_dim is not None
            and k_dim is not None
            and q_dim % TILE == 0
            and k_dim % TILE == 0
            and q_dim + k_dim < C
        )
    RT, CT = -(-T // TILE), C // TILE
    nw = 5 if use_bias else 4
    if out_state is not None and (
        list(out_state.shape) != [1, 3, C]
        or list(out_state.padded_shape) != [1, TILE, C]
        or out_state.dtype != ttnn.bfloat16
        or out_state.layout != ttnn.TILE_LAYOUT
        or out_state.memory_config().is_sharded()
    ):
        raise ValueError("gdn_pconv: invalid convolution output state tensor")
    if fp32_acc:
        wrep = replica if replica is not None else _wrep(device, taps, C, bias=bias, retain=False)
        kdev = kernel_constants if kernel_constants is not None else ttnn.to_device(
            convolution_constants(), device, ttnn.DRAM_MEMORY_CONFIG
        )
        for ten, shape in ((wrep, [nw * TILE, C]), (kdev, [9 * TILE, TILE])):
            if (list(ten.shape) != shape or list(ten.padded_shape) != shape
                    or ten.dtype != ttnn.bfloat16 or ten.layout != ttnn.TILE_LAYOUT
                    or ten.memory_config().is_sharded()):
                raise ValueError(f"gdn_pconv: expected interleaved BF16 tiles of shape {shape}")
        compute_ct = [RT]
    else:
        wrep = _wrep(device, taps, C, bias=bias)
        kdev, ns_prev, ns_state = _consts(device, T)
        compute_ct = [RT, int(ns_prev), int(ns_state)]

    def alloc(shape):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
        )

    if out is None:
        out = alloc([1, T, C])
    elif (list(out.shape) != [1, T, C] or list(out.padded_shape) != [1, RT * TILE, C]
            or out.dtype != ttnn.bfloat16 or out.layout != ttnn.TILE_LAYOUT
            or out.memory_config().is_sharded()):
        raise ValueError("gdn_pconv: invalid convolution output tensor")
    fused = out_state if out_state is not None else alloc([1, 3, C])
    if split_state:
        cq, ck, cv = (
            alloc([1, 3, q_dim]),
            alloc([1, 3, k_dim]),
            alloc([1, 3, C - q_dim - k_dim]),
        )
    work = plan(device, CT)
    tb = 2 * TILE * TILE
    tiles = _conv_tiles(T, use_bias, fp32_acc)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=tiles[n] * tb,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=CB[n], data_format=ttnn.bfloat16, page_size=tb)
            ],
        )
        for n in CB
    ]
    if fp32_acc:
        cbs.append(
            ttnn.CBDescriptor(
                total_size=4 * tb,
                core_ranges=cores,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=CB_SH, data_format=ttnn.bfloat16, page_size=tb)
                ],
            )
        )
    s_in = state if state is not None else x  # a placeholder accessor when there is no state
    reader_ct = [RT, int(state is not None)]
    for t in (x, s_in, wrep, kdev):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [RT]
    writer_tensors = (out, fused, cq, ck, cv) if split_state else (out, fused)
    for t in writer_tensors:
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    x_pitch = list(x.padded_shape)[-1] // TILE
    for c, i0, n in work:
        reader_args = [
            i0,
            n,
            CT,
            x_pitch,
            x_col // TILE,
            x.buffer_address(),
            s_in.buffer_address(),
            wrep.buffer_address(),
            kdev.buffer_address(),
        ]
        if fp32_acc:
            reader_args.append(T)
        rd[c.x][c.y] = reader_args
        if split_state:
            wr[c.x][c.y] = [
                i0,
                n,
                CT,
                q_dim // TILE,
                k_dim // TILE,
                out.buffer_address(),
                fused.buffer_address(),
                cq.buffer_address(),
                ck.buffer_address(),
                cv.buffer_address(),
            ]
        else:
            wr[c.x][c.y] = [
                i0,
                n,
                CT,
                out.buffer_address(),
                fused.buffer_address(),
            ]
        cp[c.x][c.y] = [n]

    conv_defines = (
        ("#define PCONV_FP32_ACC 1\n" if fp32_acc else "")
        + ("#define PCONV_BIAS 1\n" if use_bias else "")
    )
    wr_defines = "" if split_state else "#define PCONV_SPLIT_STATE 0\n"

    def kernel(name, ct_args, rt, config, defines=""):
        return ttnn.KernelDescriptor(
            kernel_source=defines + source(name),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=ct_args,
            runtime_args=rt,
            config=config,
        )

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("gdn_pconv_reader.cpp", reader_ct, rd, ttnn.ReaderConfigDescriptor(), conv_defines),
            kernel("gdn_pconv_writer.cpp", writer_ct, wr, ttnn.WriterConfigDescriptor(), wr_defines),
            kernel(
                "gdn_pconv_compute.cpp",
                compute_ct,
                cp,
                # default: Dst in 16-bit mode (matches stock FIR); fp32_acc: fp32 Dst (matches gdn_conv)
                ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=bool(fp32_acc),
                ),
                conv_defines,
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    io = [x, wrep, kdev]
    if state is not None and (out_state is None or _buffer_key(state) != _buffer_key(fused)):
        io.append(state)
    if split_state:
        ttnn.generic_op([*io, out, fused, cq, ck, cv], program)
        if fp32_acc:
            CALLS[0] += 1
        return out, fused, cq, ck, cv
    if prepare:
        ttnn.experimental.prepare_generic_op([*io, out, fused], program)
    else:
        ttnn.generic_op([*io, out, fused], program)
        if fp32_acc:
            CALLS[0] += 1
    return out, fused


def stock(x, state, taps, *, channels, q_dim, k_dim, x_col=0, dram=False):
    """Run the reference prompt convolution through upstream ops.

    dram places FIR intermediates in DRAM instead of L1 for T <= 512. This keeps the same
    arithmetic while allowing wide tensors to coexist with the test's other allocations.
    """
    from models.experimental.gated_attention_gated_deltanet.tt import ttnn_gated_deltanet as m

    C, T = channels, x.shape[1]
    mc = None if dram else m._seq_memory_config(T)
    qkv = ttnn.to_layout(x[:, :, x_col : x_col + C], ttnn.TILE_LAYOUT)
    out, cs = m._causal_conv1d_fir(
        qkv,
        None,
        None,
        4,
        x.device(),
        memory_config=mc,
        conv_state=state,
        weight_taps=taps,
        bias_dev=None,
        valid_len=None,
    )
    cq = ttnn.to_layout(cs[:, :, :q_dim], ttnn.TILE_LAYOUT)
    ck = ttnn.to_layout(cs[:, :, q_dim : q_dim + k_dim], ttnn.TILE_LAYOUT)
    cv = ttnn.to_layout(cs[:, :, q_dim + k_dim :], ttnn.TILE_LAYOUT)
    return out, cs, cq, ck, cv


# --- the prompt's gates (gdn_pgates_*.cpp) ---------------------------------------------------------------------------
GCB = {"a": 0, "b": 1, "db": 2, "an": 3, "k": 4, "g": 16, "beta": 17}
GCALLS = [0]  # calls of prefill_gates (the checks read it)
_GCONSTS = {}


def _gconsts(device, dt_bias, A_neg, HV, off):
    """dt_bias's and A_neg's rows copied to all 32 rows (NT tiles each), then M (column c -> c - off) and M2
    (c -> c + 32 - off): [2 NT + 2, 32, 32] bf16 pages. Read back once per tensor pair (A_neg as the stock path makes
    it: a device op's bf16 values), held with them."""
    key = (id(device), id(dt_bias), id(A_neg), HV, off)
    if key not in _GCONSTS:
        import torch

        n_chips = int(device.get_num_devices()) if callable(getattr(device, "get_num_devices", None)) else 1
        db_s = _mesh_shards(device, dt_bias)
        an_s = _mesh_shards(device, A_neg)
        NT = -(-HV // TILE)

        def _make_pages(db_t, an_t):
            db = db_t.flatten()[:HV]
            an = an_t.flatten()[:HV]
            pages = torch.zeros(2 * NT + 2, TILE, TILE, dtype=torch.bfloat16)
            for t in range(NT):
                w = min(TILE, HV - t * TILE)
                pages[t, :, :w] = db[t * TILE : t * TILE + w]
                pages[NT + t, :, :w] = an[t * TILE : t * TILE + w]
            for c in range(TILE):
                if c >= off:
                    pages[2 * NT, c, c - off] = 1
                else:
                    pages[2 * NT + 1, c, c + TILE - off] = 1
            return pages.reshape((2 * NT + 2) * TILE, TILE)

        if n_chips > 1:
            dev = ttnn.from_torch(
                torch.cat([_make_pages(db_s[r], an_s[r]) for r in range(n_chips)], dim=0),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
            )
        else:
            dev = ttnn.from_torch(
                _make_pages(db_s[0], an_s[0]),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        _GCONSTS[key] = (dt_bias, A_neg, dev)
    return _GCONSTS[key][2]


def gates_fit(x, a_col, b_col, HV, dt_bias, A_neg):
    shape = list(x.shape)
    return (
        len(shape) == 3
        and shape[0] == 1
        and 2 <= shape[1] <= MAX_RT * TILE
        and x.dtype == ttnn.bfloat16
        and x.layout == ttnn.TILE_LAYOUT
        and not x.memory_config().is_sharded()
        and a_col % TILE == 0
        and b_col == a_col + HV
        and 1 <= HV
        and all(t.dtype == ttnn.bfloat16 for t in (dt_bias, A_neg))
    )


def prefill_gates(x, *, a_col, b_col, HV, dt_bias, A_neg):
    """Compute prompt gates from raw a and b columns in the fused projection output.

    beta = sigmoid(b), g = A_neg * softplus(a + dt_bias). The kernel matches the stock
    slices, layout conversions, sigmoid, add, softplus, and multiply bit for bit.
    x is interleaved bf16 TILE with batch 1 and 2 to 2048 tokens. a_col is
    tile-aligned, b_col = a_col + HV, and dt_bias and A_neg are bf16.
    Return g, beta as [1, T, HV] bf16 TILE in DRAM. Padding columns may differ.
    """
    device = x.device()
    T = x.shape[1]
    assert gates_fit(x, a_col, b_col, HV, dt_bias, A_neg), (
        "gdn_pconv: these gates are not supported (stock path)"
    )
    GCALLS[0] += 1
    RT, NT = -(-T // TILE), -(-HV // TILE)
    off = b_col % TILE
    b_t0 = b_col // TILE
    NB = (b_col + HV - 1) // TILE - b_t0 + 1
    kdev = _gconsts(device, dt_bias, A_neg, HV, off)
    dram = ttnn.DRAM_MEMORY_CONFIG
    g = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, T, HV]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
    )
    beta = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, T, HV]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, dram
    )
    work = plan(device, RT)
    tb = 2 * TILE * TILE
    tiles = {"a": 2 * NT, "b": 2 * NB, "db": NT, "an": NT, "k": 2, "g": 2, "beta": 2}
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
    cbs = [
        ttnn.CBDescriptor(
            total_size=tiles[n] * tb,
            core_ranges=cores,
            format_descriptors=[
                ttnn.CBFormatDescriptor(
                    buffer_index=GCB[n], data_format=ttnn.bfloat16, page_size=tb
                )
            ],
        )
        for n in GCB
    ]
    reader_ct = [NT, NB]
    for t in (x, kdev):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [NT]
    for t in (g, beta):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    x_pitch = list(x.padded_shape)[-1] // TILE
    for c, i0, n in work:
        rd[c.x][c.y] = [
            i0,
            n,
            x_pitch,
            a_col // TILE,
            b_t0,
            x.buffer_address(),
            kdev.buffer_address(),
        ]
        wr[c.x][c.y] = [i0, n, g.buffer_address(), beta.buffer_address()]
        cp[c.x][c.y] = [n]

    def kernel(name, ct_args, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=source(name),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=cores,
            compile_time_args=ct_args,
            runtime_args=rt,
            config=config,
        )

    program = ttnn.ProgramDescriptor(
        kernels=[
            kernel("gdn_pgates_reader.cpp", reader_ct, rd, ttnn.ReaderConfigDescriptor()),
            kernel("gdn_pgates_writer.cpp", writer_ct, wr, ttnn.WriterConfigDescriptor()),
            kernel(
                "gdn_pgates_compute.cpp",
                [NT, int(off != 0), NB],
                cp,
                ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4,
                    math_approx_mode=False,
                    fp32_dest_acc_en=False,
                ),
            ),
        ],
        semaphores=[],
        cbs=cbs,
    )
    ttnn.generic_op([x, kdev, g, beta], program)
    return g, beta


def stock_gates(x, *, a_col, b_col, HV, dt_bias, A_neg, dram=False):
    """Compute prompt gates with stock ttnn ops for comparison."""
    T = x.shape[1]
    mc = None if (dram or T > 512) else ttnn.L1_MEMORY_CONFIG
    a_raw = ttnn.to_layout(x[:, :, a_col : a_col + HV], ttnn.TILE_LAYOUT)
    b_raw = ttnn.to_layout(x[:, :, b_col : b_col + HV], ttnn.TILE_LAYOUT)
    beta = ttnn.sigmoid(b_raw, memory_config=mc)
    sp = ttnn.softplus(ttnn.add(a_raw, dt_bias, memory_config=mc), memory_config=mc)
    g = ttnn.multiply(A_neg, sp, memory_config=mc)
    return g, beta
