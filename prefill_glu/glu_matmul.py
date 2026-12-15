# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""glu_matmul.py: the gate and up projections of a GLU MLP for prompt rows in one 2-D multicast matmul program per
column block, h = act(x Wg) * (x Wu) written straight into its columns of a preallocated [M, N] output, on Tenstorrent
Tensix devices through ttnn.generic_op.

The program follows the layout of the stock 2-D multicast matmul for the given
MatmulMultiCoreReuseMultiCastProgramConfig: core (cx, cy) of an ncol x nrow grid owns row tiles [cy per_core_M, ...) and
block column tiles [cx per_core_N, ...). Each core runs its columns in NP passes of PW columns (PW =
round_up(ceil(per_core_N / 2), out_subblock_w)): in a pass the weight block of a K block is in0_block_w x 2 PW tiles,
the gate's PW columns then the up's. The first core of each core row reads x and multicasts it along the row; the first
core of each core column reads the weight block and multicasts it down the column (kernels/glu_x.cpp on one
data-movement core, kernels/glu_w.cpp with the output writes on the other). The compute (kernels/glu_compute.cpp) runs
the stock blocked matmul's K loop (float32 dest, packer L1 accumulation of the K blocks' partials, the reload of the
last block), then the epilogue of the mode:
- "exact": g and u packed to bf16 as the stock matmul packs its output, then h as the stock elementwise ops compute it
  on bf16 tensors (the SFPU functions with the 16-bit-dest parameters): bit for bit `stock()`'s chain;
- "fp32": every K block accumulated in float32 in L1, act and the product at float32, h rounded to bf16 once;
- "raw": g into out[:, col0 : col0 + Nb] and u into out[:, col0 + Nb : col0 + 2 Nb], each bit for bit ttnn.linear.
"""

import math
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev  # noqa: E402
from common import source as src  # noqa: E402

KERNELS = Path(__file__).resolve().parent / "kernels"
TILE = 32
MODES = {"exact": 0, "fp32": 1, "raw": 2}
ACTS = {"silu": 0, "gelu": 1, "gelu_tanh": 2}
WEIGHT_DTYPES = ("bfloat4_b", "bfloat8_b", "bfloat16")
SEG_MAX = 4  # shard segments a pass's columns may span (width-sharded weights)
L1_MARGIN = 32 * 1024
CB_SLOTS = 64  # tt-metal's host count of circular buffers (the length of unpack_to_dest_mode)
VALID = 1

_PROGRAMS = {}


def _source(name):
    return src.load(KERNELS, name)


def _cdiv(a, b):
    return -(-a // b)


def _tile_bytes(dtype):
    return {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}[dtype]


def _shape2(t):
    """[rows, cols] of a [r, c] or [1, 1, r, c] tensor; ValueError for a batch dimension above 1."""
    s = tuple(t.shape)
    if len(s) == 2:
        return s
    if len(s) == 4 and s[0] == 1 and s[1] == 1:
        return s[2], s[3]
    raise ValueError(f"glu_matmul: one matrix per call (leading dimensions 1), got shape {s}")


def _interleaved(t):
    mc = t.memory_config()
    return mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _dram(t):
    return t.memory_config().buffer_type == ttnn.BufferType.DRAM


def _width_sharded_dram(t):
    mc = t.memory_config()
    return mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and mc.buffer_type == ttnn.BufferType.DRAM


def _config(pc):
    """The program config's fields as plain ints."""
    g = pc.compute_with_storage_grid_size
    return dict(
        gx=g.x, gy=g.y, ibw=pc.in0_block_w, sh=pc.out_subblock_h, sw=pc.out_subblock_w, obh=pc.out_block_h,
        obw=pc.out_block_w, pM=pc.per_core_M, pN=pc.per_core_N, transpose=bool(pc.transpose_mcast),
        fused=pc.fused_activation is not None,
    )


def _compute_config(cc):
    return dict(
        fidelity=cc.math_fidelity, approx=bool(cc.math_approx_mode), fp32=bool(cc.fp32_dest_acc_en),
        l1acc=bool(cc.packer_l1_acc), full=bool(getattr(cc, "dst_full_sync_en", False)),
    )


def _segments(c0, n, swt):
    """Columns c0 .. c0 + n - 1 of a weight width-sharded with swt tile columns a bank, cut at the shard boundaries:
    [(bank, first column in the shard, tiles, first column of the run)]."""
    out, j = [], 0
    while j < n:
        c = c0 + j
        b, lc = divmod(c, swt)
        cnt = min(n - j, swt - lc)
        out.append((b, lc, cnt, j))
        j += cnt
    return out


def _check(x, gate, up, out, col0, wcol0, nb, act, mode, pc, cc):
    """Every refusal, before any device work; returns the plan's sizes (a dict)."""
    if act not in ACTS:
        raise ValueError(f"glu_matmul: act {act!r} (silu, gelu or gelu_tanh)")
    if mode not in MODES:
        raise ValueError(f"glu_matmul: mode {mode!r} (exact, fp32 or raw)")
    if type(pc).__name__ != "MatmulMultiCoreReuseMultiCastProgramConfig":
        raise ValueError("glu_matmul: program_config must be a MatmulMultiCoreReuseMultiCastProgramConfig")
    c = _config(pc)
    k = _compute_config(cc)
    if not k["fp32"] or not k["l1acc"]:
        raise ValueError("glu_matmul: fp32_dest_acc_en=True and packer_l1_acc=True are required")
    if k["approx"]:
        raise ValueError("glu_matmul: math_approx_mode must be False")
    if c["transpose"] or c["fused"]:
        raise ValueError("glu_matmul: a program config with transpose_mcast or a fused activation")
    if c["obw"] != c["pN"]:
        raise ValueError("glu_matmul: out_block_w must equal per_core_N")
    if c["sh"] * c["sw"] > 4:
        raise ValueError("glu_matmul: out_subblock_h x out_subblock_w at most 4")
    if c["obh"] % c["sh"] or c["pN"] % c["sw"] or c["pM"] % c["obh"]:
        raise ValueError("glu_matmul: out_block_h a multiple of out_subblock_h dividing per_core_M, per_core_N a "
                         "multiple of out_subblock_w")
    M, K = _shape2(x)
    Kg, Nw = _shape2(gate)
    if _shape2(up) != (Kg, Nw):
        raise ValueError("glu_matmul: gate and up of different shapes")
    if gate.dtype != up.dtype:
        raise ValueError("glu_matmul: gate and up of different dtypes")
    if gate.dtype not in (ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16):
        raise ValueError("glu_matmul: weights bfloat4_b, bfloat8_b or bfloat16")
    if str(gate.memory_config()) != str(up.memory_config()):
        raise ValueError("glu_matmul: gate and up of different memory configs")
    if gate.layout != ttnn.TILE_LAYOUT or up.layout != ttnn.TILE_LAYOUT:
        raise ValueError("glu_matmul: weights TILE")
    sharded = _width_sharded_dram(gate)
    if not sharded and not (_interleaved(gate) and _dram(gate)):
        raise ValueError("glu_matmul: weights DRAM interleaved or DRAM width-sharded")
    if Kg != K:
        raise ValueError(f"glu_matmul: weight rows {Kg}, x has K = {K}")
    nb = Nw - wcol0 if nb is None else nb
    for name, v in (("K", K), ("Nb", nb), ("col0", col0), ("wcol0", wcol0)):
        if v % TILE or v < 0:
            raise ValueError(f"glu_matmul: {name} = {v}, not a multiple of 32")
    if nb <= 0 or wcol0 + nb > Nw:
        raise ValueError(f"glu_matmul: columns [{wcol0}, {wcol0 + nb}) of a weight {Nw} wide")
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or not _interleaved(x) or not _dram(x):
        raise ValueError("glu_matmul: x must be bf16 TILE, DRAM interleaved")
    Mo, Nout = _shape2(out)
    if out.dtype != ttnn.bfloat16 or out.layout != ttnn.TILE_LAYOUT or not _interleaved(out) or not _dram(out):
        raise ValueError("glu_matmul: out must be bf16 TILE, DRAM interleaved")
    width = 2 * nb if mode == "raw" else nb
    if Nout < col0 + width or Mo != M:
        raise ValueError(f"glu_matmul: out [{Mo}, {Nout}] too narrow for columns [{col0}, {col0 + width}) of {M} rows")
    devs = {
        (tuple(d.get_device_ids()) if hasattr(d, "get_device_ids") else (d.id() if hasattr(d, "id") else id(d)))
        for t in (x, gate, up, out)
        for d in (t.device(),)
    }
    if len(devs) > 1:
        raise ValueError(f"glu_matmul: tensors on different devices: {devs}")
    Mt, Kt, Nbt = _cdiv(M, TILE), K // TILE, nb // TILE
    if Kt % c["ibw"]:
        raise ValueError("glu_matmul: in0_block_w must divide K / 32")
    ncol, nrow = _cdiv(Nbt, c["pN"]), _cdiv(Mt, c["pM"])
    gx, gy = c["gx"], c["gy"]
    dg = x.device().compute_with_storage_grid_size()
    if ncol > gx or nrow > gy or gx > dg.x or gy > dg.y:
        raise ValueError(f"glu_matmul: the program config's grid {gx} x {gy} cannot hold {ncol} x {nrow} cores")
    pw = _cdiv(_cdiv(c["pN"], 2), c["sw"]) * c["sw"]
    npass = _cdiv(c["pN"], pw)
    swt = 0
    if sharded:
        spec = gate.memory_config().shard_spec
        swt = spec.shape[1] // TILE
        for cx in range(ncol):
            for p in range(npass):
                vn = min(pw, c["pN"] - p * pw, Nbt - cx * c["pN"] - p * pw)
                if vn > 0 and len(_segments(wcol0 // TILE + cx * c["pN"] + p * pw, vn, swt)) > SEG_MAX:
                    raise ValueError(f"glu_matmul: a pass spans more than {SEG_MAX} shard segments")
    return dict(M=M, K=K, Nw=Nw, nb=nb, Nout=Nout, Mt=Mt, Kt=Kt, Nbt=Nbt, ncol=ncol, nrow=nrow, pw=pw, npass=npass,
                sharded=sharded, swt=swt, cfg=c, comp=k)


def _specs(c, pw, obh, wdtype, tb):
    """The circular buffers [(index, dtype, page, pages)] of a row block of obh tiles."""
    nblk = 2  # x and the weights double-buffered (more than one K block or pass always follows)
    bf = ttnn.bfloat16
    return [
        (0, bf, 2048, obh * c["ibw"] * nblk),  # x
        (1, wdtype, tb, c["ibw"] * 2 * pw * nblk),  # weights: the gate's PW columns, then the up's
        (16, bf, 2048, obh * 2 * pw),  # g and u in bf16 (the last K block), subblock order
        (17, bf, 2048, obh * pw),  # h
        (24, ttnn.float32, 4096, obh * 2 * pw),  # the float32 partials
    ]


def _row_block(device, c, pw, wdtype, tb):
    """out_block_h, or the largest smaller multiple of out_subblock_h dividing per_core_M whose circular buffers fit the
    free L1; ValueError if none fits."""
    free = dev.l1_free(device)
    for obh in [c["obh"]] + [h for h in range(c["obh"] - 1, 0, -1) if h % c["sh"] == 0 and c["pM"] % h == 0]:
        total = sum(page * pages for _, _, page, pages in _specs(c, pw, obh, wdtype, tb))
        if free is None or total <= free - L1_MARGIN:
            return obh
    raise ValueError(
        f"glu_matmul: the circular buffers do not fit the free L1 ({free} B) even at the smallest row block"
    )


def plan(x, gate, up, out, col0=0, *, act="silu", mode="exact", wcol0=0, nb=None, program_config,
         compute_kernel_config):
    """The program's plan for these arguments, after every check: ncol, nrow, pw (columns a pass), npass, obh (the row
    block used), l1_bytes (the circular buffers at out_block_h) and l1_bytes_small (at the smallest row block)."""
    P = _check(x, gate, up, out, col0, wcol0, nb, act, mode, program_config, compute_kernel_config)
    c, tb = P["cfg"], _tile_bytes(gate.dtype)
    sizes = {h: sum(pg * n for _, _, pg, n in _specs(c, P["pw"], h, gate.dtype, tb)) for h in (c["obh"], c["sh"])}
    return dict(ncol=P["ncol"], nrow=P["nrow"], pw=P["pw"], npass=P["npass"],
                obh=_row_block(x.device(), c, P["pw"], gate.dtype, tb), l1_bytes=sizes[c["obh"]],
                l1_bytes_small=sizes[c["sh"]])


def _mcast_rect(device, a, b, noc):
    """The NoC rectangle from logical core a to b (inclusive) as the kernel's NoC addresses it: (x_start, y_start,
    x_end, y_end), the start the far corner on NoC 1."""
    pa, pb = device.worker_core_from_logical_core(a), device.worker_core_from_logical_core(b)
    lo = (min(pa.x, pb.x), min(pa.y, pb.y))
    hi = (max(pa.x, pb.x), max(pa.y, pb.y))
    return (lo[0], lo[1], hi[0], hi[1]) if noc == 0 else (hi[0], hi[1], lo[0], lo[1])


def glu_matmul(x, gate, up, out, col0=0, *, act="silu", mode="exact", wcol0=0, nb=None, program_config,
               compute_kernel_config):
    """h = act(x gate[:, wcol0 : wcol0 + Nb]) * (x up[:, wcol0 : wcol0 + Nb]) into out[:, col0 : col0 + Nb] (raw: g
    and u into out[:, col0 : col0 + 2 Nb]); every other word of out keeps its value. Returns out."""
    P = _check(x, gate, up, out, col0, wcol0, nb, act, mode, program_config, compute_kernel_config)
    device = x.device()
    c, k = P["cfg"], P["comp"]
    pw, npass, ncol, nrow = P["pw"], P["npass"], P["ncol"], P["nrow"]
    tb = _tile_bytes(gate.dtype)
    obh = _row_block(device, c, pw, gate.dtype, tb)
    nrb = c["pM"] // obh
    nblocks = P["Kt"] // c["ibw"]
    key = ("glu", id(device), P["M"], P["K"], P["Nw"], P["nb"], P["Nout"], col0, wcol0, str(gate.dtype), P["sharded"],
           str(gate.memory_config()), act, mode, repr(program_config), str(k["fidelity"]), k["full"], obh)
    addrs = [x.buffer_address(), gate.buffer_address(), up.buffer_address(), out.buffer_address()]
    prog = _PROGRAMS.get(key)
    cores = [(cx, cy) for cy in range(nrow) for cx in range(ncol)]
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ncol - 1, nrow - 1))])
        specs = _specs(c, pw, obh, gate.dtype, tb)
        cbs = [
            ttnn.CBDescriptor(
                total_size=page * pages,
                core_ranges=crs,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dt, page_size=page)],
            )
            for i, dt, page, pages in specs
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=crs, initial_value=0)
            for i in range(4)
        ]
        x_ct = [P["Kt"], c["ibw"], obh, nrb, npass, nblocks, *ttnn.TensorAccessorArgs(x).get_compile_time_args()]
        w_ct = [P["Kt"], c["ibw"], pw, npass, nblocks, nrb, obh, c["pN"], MODES[mode], int(P["sharded"]), tb, SEG_MAX]
        w_ct += [c["sh"], c["sw"], P["Nw"] // TILE, P["Nout"] // TILE, P["swt"]]
        for t in (gate, up, out):
            w_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        cp_ct = [c["ibw"], c["sh"], c["sw"], obh, pw, nblocks, nrb, npass, MODES[mode], ACTS[act]]
        xr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for cx, cy in cores:
            # x: along core row cy from (0, cy) (NoC 0, the reader's); weights: down core column cx from (cx, 0) (NoC 1)
            sx = device.worker_core_from_logical_core(ttnn.CoreCoord(0, cy))
            rx = _mcast_rect(device, ttnn.CoreCoord(1, cy), ttnn.CoreCoord(ncol - 1, cy), 0) if ncol > 1 else (0,) * 4
            xr[cx][cy] = [x.buffer_address(), int(cx == 0), cy * c["pM"], P["Mt"], ncol - 1, *rx, sx.x, sx.y]
            sw_ = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, 0))
            rw = _mcast_rect(device, ttnn.CoreCoord(cx, 1), ttnn.CoreCoord(cx, nrow - 1), 1) if nrow > 1 else (0,) * 4
            vcols = min(c["pN"], P["Nbt"] - cx * c["pN"])
            args = [gate.buffer_address(), up.buffer_address(), out.buffer_address(), int(cy == 0), nrow - 1, *rw]
            args += [sw_.x, sw_.y, wcol0 // TILE + cx * c["pN"], col0 // TILE + cx * c["pN"], vcols]
            args += [cy * c["pM"], P["Mt"], P["Nbt"]]
            for p in range(npass):  # the pass's weight columns: shard segments (sharded) or one run (interleaved)
                vn = max(0, min(pw, vcols - p * pw))
                first = wcol0 // TILE + cx * c["pN"] + p * pw
                segs = _segments(first, vn, P["swt"]) if (P["sharded"] and vn) else ([(0, first, vn, 0)] if vn else [])
                segs = segs + [(0, 0, 0, 0)] * (SEG_MAX - len(segs))
                args += [len([s for s in segs if s[2]])] + [v for s in segs for v in s]
            wr[cx][cy] = args
        ccfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=k["fidelity"], math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=k["full"]
        )
        modes = [ttnn.UnpackToDestMode.Default] * CB_SLOTS
        modes[24] = ttnn.UnpackToDestMode.UnpackToDestFp32
        ccfg.unpack_to_dest_mode = modes
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("glu_x.cpp"), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=x_ct, runtime_args=xr,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("glu_w.cpp"), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=w_ct, runtime_args=wr,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("glu_compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs, compile_time_args=cp_ct, runtime_args=ttnn.RuntimeArgs(), config=ccfg,
                ),
            ],
            semaphores=sems,
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        xr, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        for cx, cy in cores:
            xr[cx][cy][0] = addrs[0]
            for i in range(3):
                wr[cx][cy][i] = addrs[1 + i]
    ttnn.generic_op([x, gate, up, out], prog)
    return out


def stock(x, gate, up, *, act, program_config, compute_kernel_config):
    """The stock chain on the same configs: (g, u, h), h None for gelu_tanh (no stock op computes it)."""
    g = ttnn.linear(x, gate, program_config=program_config, compute_kernel_config=compute_kernel_config)
    u = ttnn.linear(x, up, program_config=program_config, compute_kernel_config=compute_kernel_config)
    if act == "silu":
        h = ttnn.mul(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
    elif act == "gelu":
        h = ttnn.mul(ttnn.gelu(g, fast_and_approximate_mode=False), u)
    elif act == "gelu_tanh":
        h = None
    else:
        raise ValueError(f"glu_matmul.stock: act {act!r}")
    return g, u, h


def act64(g, act):
    """act in float64 (torch)."""
    if act == "silu":
        return g / (1.0 + torch.exp(-g))
    if act == "gelu":
        return 0.5 * g * (1.0 + torch.erf(g / math.sqrt(2.0)))
    if act == "gelu_tanh":
        return 0.5 * g * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (g + 0.044715 * g**3)))
    raise ValueError(act)


def reference(x, gate, up, act):
    """float64 act(x @ gate) * (x @ up) from the values given (x [M, K], gate and up [K, Nb], as the device holds
    them)."""
    x, gate, up = (torch.as_tensor(t).double() for t in (x, gate, up))
    return act64(x @ gate, act) * (x @ up)


def bf16(t):
    """float64 -> bf16 (round to nearest even) -> float64."""
    return t.to(torch.bfloat16).double()


def host16(g_bf16, u_bf16, act):
    """The 16-bit path from bf16 g and u: bf16(bf16(act(g)) * u)."""
    return bf16(bf16(act64(g_bf16.double(), act)) * u_bf16.double())


def mean_rel(h, ref):
    return ((h.double() - ref).abs().mean() / ref.abs().mean()).item()


def words_equal(a, b):
    return torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))
