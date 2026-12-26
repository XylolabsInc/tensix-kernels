# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""fast_head.py: single-dispatch K-innermost TRID-ring BFP4 LoFi LM head + SWAR top-k scan.

Replaces multi-chunk dense-reader LM head calls for single-tile decode (rows in 1..32) with one
linear-streaming dispatch per step:
- Packs [vocab, dim] BF16 head weights subblock-major [n_sb, KT, SBW] (SBW in {4, 8}) as BFP4_b
  tiles DRAM width-sharded over the device's banks (default: all banks from resolve_banks).
  Per-bank subblock counts are rounded up to a multiple of 6 so one packed weight serves
  cpb in {1, 2, 3, 6} without repacking.
- Loads x [1, 1, rows, dim] (1 <= rows <= 32, padded to one 32-row tile) once into L1 (cb_x),
  overlapped with the first DRAM weight reads (XROWS=0 automatically when rows > 1).
- Accumulates K-innermost directly in FP32 Dst registers with zero L1 accumulator traffic,
  reusing the same DRAM weight stream across all rows in the tile.
- Overlaps a NaN-safe SWAR top-k scan over rows 0..rows-1 inside the writer's TRID-ring loop
  and emits one candidate record per core in dense_reader's topk_result layout for head_pick.pick
  (exact BF16 rescore).
"""

from fractions import Fraction
import math
import sys
from pathlib import Path

import numpy as np
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev_mod  # noqa: E402
from common import source as src_mod  # noqa: E402
from dense_reader import linear  # noqa: E402
from lm_head_topk import head_pick, lmhead  # noqa: E402
from moe import moe8  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"
TILE = dev_mod.TILE
BFP4_TILE = 576
BFP8_TILE = 1088
BF_TILE = 2048
TILE_BYTES = {
    ttnn.bfloat4_b: BFP4_TILE,
    ttnn.bfloat8_b: BFP8_TILE,
    ttnn.bfloat16: BF_TILE,
}

_PROGRAMS = {}


def _num_chips(device):
    fn = getattr(device, "get_num_devices", None)
    return int(fn()) if callable(fn) else 1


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


def extended_split_arg(share):
    """Encode reader weight-chunk share in [0.0, 1.0] as 0 (reader-only), 1 (50/50), or (P << 24) | MASK."""
    s = float(share)
    if not 0.0 <= s <= 1.0:
        raise ValueError(f"fast_head: share must be in [0.0, 1.0], got {share!r}")
    if s >= 0.999:
        return 0
    if s <= 0.001:
        return (1 << 24) | 1
    if not 0.05 <= s <= 0.95:
        raise ValueError(f"fast_head: unsupported share={share!r} (use 0.0, [0.05, 0.95], or 1.0)")
    if abs(s - 0.5) < 1e-6:
        return 1
    if s > 0.5:
        f = Fraction(1.0 - s).limit_denominator(24)
        if f == Fraction(1, 2):
            return 1
        p, nw = f.denominator, f.numerator
        pos = [(2 * i + 1) * p // (2 * nw) for i in range(nw)]
        mask = sum(1 << q for q in pos)
        if not (3 <= p <= 24 and nw >= 1 and (mask & 1) == 0 and (mask & (mask >> 1)) == 0 and mask != 0):
            raise ValueError(f"fast_head: invalid reader-heavy split for share={share!r}")
        return (p << 24) | mask
    f = Fraction(s).limit_denominator(24)
    if f == Fraction(1, 2):
        return 1
    p, nr = f.denominator, f.numerator
    rpos = [i * p // nr for i in range(nr)]
    rmask = sum(1 << q for q in rpos)
    mask = ((1 << p) - 1) ^ rmask
    if not (3 <= p <= 24 and nr >= 1 and (mask & 1) == 0 and mask != 0):
        raise ValueError(f"fast_head: invalid writer-heavy split for share={share!r}")
    return (p << 24) | mask


def pack_lmhead_subblock(
    device,
    weight_vh=None,
    *,
    rows_fn=None,
    vocab=None,
    dim=None,
    sbw=4,
    banks=None,
    max_banks=None,
    cpb_lcm=6,
    cache_path=None,
    dtype=ttnn.bfloat4_b,
):
    """Pack [vocab, dim] BF16 head weight into DRAM width-sharded subblock-major BFP4_b.

    Accepts either an in-memory weight_vh tensor or a streaming rows_fn(r0, r1) plus (vocab, dim).
    Each bank stores bank_nsb subblocks (rounded up to a multiple of cpb_lcm, default 6 so one pack
    serves cpb in {1, 2, 3, 6}), each subblock [KT, sbw] tiles contiguous in DRAM.
    """
    if weight_vh is not None:
        if weight_vh.ndim != 2:
            raise ValueError(f"pack_lmhead_subblock: expected 2D weight, got {tuple(weight_vh.shape)}")
        vocab, dim = int(weight_vh.shape[0]), int(weight_vh.shape[1])
    else:
        if rows_fn is None or vocab is None or dim is None:
            raise ValueError("pack_lmhead_subblock: provide weight_vh or (rows_fn, vocab, dim)")
        vocab, dim = int(vocab), int(dim)
    if vocab <= 0 or dim <= 0 or dim % TILE:
        raise ValueError(f"pack_lmhead_subblock: vocab={vocab} must be > 0 and dim={dim} a positive multiple of 32")
    if sbw not in (4, 8):
        raise ValueError(f"pack_lmhead_subblock: sbw must be 4 or 8, got {sbw!r}")
    if cpb_lcm < 1:
        raise ValueError(f"pack_lmhead_subblock: cpb_lcm must be >= 1, got {cpb_lcm!r}")

    n_chips = _num_chips(device)
    if n_chips > 1 and vocab % (n_chips * TILE) != 0:
        raise ValueError(
            f"pack_lmhead_subblock: vocab={vocab} must be a multiple of n_chips*32={n_chips * TILE} on mesh"
        )
    shard_vocab = vocab // n_chips
    banks = dev_mod.resolve_banks(device, banks, max_banks)
    kt = dim // TILE
    nt_real = math.ceil(shard_vocab / TILE)
    bank_nt_min = math.ceil(nt_real / banks)
    bank_nsb = math.ceil(math.ceil(bank_nt_min / sbw) / cpb_lcm) * cpb_lcm
    bank_nt = bank_nsb * sbw
    if dtype not in TILE_BYTES:
        raise ValueError(f"pack_lmhead_subblock: unsupported dtype {dtype!r}")
    tb = TILE_BYTES[dtype]
    shard_bytes = bank_nsb * kt * sbw * tb
    if shard_bytes % 64 != 0:
        raise ValueError(f"pack_lmhead_subblock: shard_bytes {shard_bytes} not a multiple of 64")

    bank_t0 = [b * bank_nt for b in range(banks)]
    bank_valid = [max(0, min(bank_nt, nt_real - t0)) for t0 in bank_t0]
    page_w = 16384 if (n_chips > 1 and shard_bytes >= 16384) else 64
    padded_sb = ((shard_bytes + page_w - 1) // page_w) * page_w
    rows = padded_sb // page_w
    grid = dev_mod.bank_grid(banks)
    spec = ttnn.ShardSpec(grid, (rows, page_w), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)

    def _pack_one_shard(v_off):
        arr = np.zeros((banks, shard_bytes), dtype=np.uint8)
        for b in range(banks):
            t0 = bank_t0[b]
            nv = bank_valid[b]
            if nv == 0:
                continue
            r0 = v_off + t0 * TILE
            r1 = min(v_off + shard_vocab, v_off + (t0 + nv) * TILE)
            sub = torch.zeros((bank_nt * TILE, dim), dtype=torch.bfloat16)
            src = weight_vh[r0:r1] if weight_vh is not None else rows_fn(r0, r1)
            sub[: r1 - r0] = src.to(torch.bfloat16)
            del src
            if dtype == ttnn.bfloat4_b:
                tiles = moe8.bfp4_tiles(sub.T.contiguous())
            else:
                from dense_reader import fast_linear as _fl
                tiles = _fl._pack_tiles_nk(sub, dtype).numpy()
            sb_tiles = tiles.reshape(kt, bank_nsb, sbw, tb).transpose(1, 0, 2, 3)
            arr[b] = np.ascontiguousarray(sb_tiles).reshape(-1)
            del sub, tiles, sb_tiles
        return arr

    if n_chips == 1:
        cpath = Path(cache_path) if cache_path else None
        data = None
        if cpath is not None and cpath.is_file() and cpath.stat().st_size == banks * shard_bytes:
            data = np.fromfile(cpath, dtype=np.uint8).reshape(banks, shard_bytes)
        if data is None:
            data = _pack_one_shard(0)
            if cpath is not None:
                cpath.parent.mkdir(parents=True, exist_ok=True)
                tmp_p = cpath.with_suffix(cpath.suffix + ".tmp")
                data.tofile(tmp_p)
                tmp_p.replace(cpath)
        t = torch.from_numpy(
            np.ascontiguousarray(data.reshape(banks, rows, 64).transpose(1, 0, 2))
        ).reshape(rows, banks * 64)
        w_dev = ttnn.from_torch(
            t.contiguous(), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc
        )
        del data, t
    else:
        parts = []
        for rank in range(n_chips):
            arr = _pack_one_shard(rank * shard_vocab)
            if padded_sb > shard_bytes:
                buf = np.zeros((banks, padded_sb), dtype=np.uint8)
                buf[:, :shard_bytes] = arr
                del arr
                arr = buf
            parts.append(
                torch.from_numpy(
                    np.ascontiguousarray(arr.reshape(banks, rows, page_w).transpose(1, 0, 2))
                ).reshape(rows, banks * page_w)
            )
            del arr
        stacked = torch.cat(parts, dim=0).contiguous()
        del parts
        w_dev = ttnn.from_torch(
            stacked,
            dtype=ttnn.uint8,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=mc,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
        )
        if hasattr(ttnn, "synchronize_device"):
            ttnn.synchronize_device(device)
        del stacked
    return {
        "w": w_dev,
        "vocab": vocab,
        "shard_vocab": shard_vocab,
        "n_chips": n_chips,
        "dim": dim,
        "kt": kt,
        "sbw": sbw,
        "banks": banks,
        "bank_nsb": bank_nsb,
        "bank_nt": bank_nt,
        "bank_t0": bank_t0,
        "bank_valid": bank_valid,
        "bytes": banks * shard_bytes,
        "dtype": dtype,
        "tb": tb,
    }


def lmhead_topk_op(
    x,
    packed,
    *,
    k=8,
    rows=1,
    cpb=2,
    kw=8,
    ring=3,
    share=0.60,
    max_req=16384,
    xrows=0,
    r_out=None,
    fidelity=None,
):
    """Run single-dispatch K-innermost LM head top-k scan for 1..32 rows, returning (r_out, n_cores)."""
    device = x.device()
    banks = packed["banks"]
    sbw = packed["sbw"]
    kt = packed["kt"]
    bank_nsb = packed["bank_nsb"]
    if not 1 <= k <= 16:
        raise ValueError(f"lmhead_topk_op: k must be in 1..16, got {k!r}")
    if type(rows) is not int or not 1 <= rows <= TILE:
        raise ValueError(f"lmhead_topk_op: rows must be an int in 1..{TILE}, got {rows!r}")
    if rows > int(x.shape[-2]):
        raise ValueError(f"lmhead_topk_op: rows={rows} exceeds x rows {int(x.shape[-2])}")
    rbytes = 2 * rows * k * 4
    if rows > 1 and rbytes % 32 != 0:
        raise ValueError(
            f"lmhead_topk_op: record size 2*rows*k*4={rbytes} must be 32-byte aligned (rows={rows}, k={k})"
        )
    if cpb < 1 or bank_nsb % cpb != 0:
        raise ValueError(f"lmhead_topk_op: cpb={cpb} must divide bank_nsb={bank_nsb}")
    if kw < 1 or kt % kw != 0:
        raise ValueError(f"lmhead_topk_op: kw={kw} must divide kt={kt}")
    if not 1 <= ring <= 6:
        raise ValueError(f"lmhead_topk_op: ring must be in 1..6, got {ring!r}")
    if int(x.shape[-1]) != packed["dim"]:
        raise ValueError(f"lmhead_topk_op: x dim {x.shape[-1]} != packed dim {packed['dim']}")
    if x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"lmhead_topk_op: x must be bfloat16 TILE, got {x.dtype} {x.layout}")

    n_sb_core = bank_nsb // cpb
    n_cores = banks * cpb
    g = dev_mod.worker_grid(device)
    if n_cores > g.x * g.y:
        raise ValueError(f"lmhead_topk_op: need {n_cores} cores (banks={banks} * cpb={cpb}), grid has {g.x * g.y}")

    # XROWS > 0 copies only row 0 of each activation tile in fast_head_reader.cpp;
    # multi-row batches must read full 32x32 tiles so rows 0..rows-1 are present in cb_x.
    eff_xrows = xrows if rows == 1 else 0

    sa = extended_split_arg(share)
    wch = ring + 1
    chunks = kt // kw
    period = 1 if sa == 0 else (2 if sa == 1 else (sa >> 24) & 0x3F)
    sb_gap = math.ceil(period / chunks)
    out_sb_depth = max(16 if sbw == 4 else 12, sb_gap + 4)

    if r_out is None:
        if linear.RECORDS_BF16:
            r_dt, r_w = ttnn.bfloat16, 4 * rows * k
        else:
            r_dt, r_w = ttnn.uint32, 2 * rows * k
        r_out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, n_cores, r_w]), r_dt, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.L1_MEMORY_CONFIG
        )
    else:
        got_bytes = int(r_out.shape[-1]) * (2 if r_out.dtype == ttnn.bfloat16 else 4)
        if int(r_out.shape[-2]) != n_cores or got_bytes != rbytes:
            raise ValueError(
                f"lmhead_topk_op: r_out shape {tuple(r_out.shape)} dtype {r_out.dtype} does not match "
                f"n_cores={n_cores} rows={rows} k={k} (expected {rbytes} B/record)"
            )

    core_banks = [b for b in range(banks) for _ in range(cpb)]
    coords = list(dev_mod.place(device, core_banks, sharded=True))
    vcs = dev_mod.read_vcs([(c, (b,)) for c, b in zip(coords, core_banks)])
    w_dtype = packed.get("dtype", ttnn.bfloat4_b)
    tb = packed.get("tb", BFP4_TILE)
    if fidelity is None:
        fidelity = "lofi" if w_dtype == ttnn.bfloat4_b else "hifi2"
    if fidelity not in dev_mod.FIDELITY:
        raise ValueError(f"lmhead_topk_op: unknown fidelity {fidelity!r}")
    ch_tiles = kw * sbw
    sb_bytes = kt * sbw * tb
    shard_vocab = int(packed.get("shard_vocab", packed["vocab"]))
    bank_t0 = tuple(packed["bank_t0"])
    bank_valid = tuple(packed["bank_valid"])

    key = (
        dev_mod.cache_device_id(device),
        kt,
        kw,
        sbw,
        sa,
        ring,
        wch,
        max_req,
        eff_xrows,
        k,
        rows,
        cpb,
        banks,
        bank_nsb,
        shard_vocab,
        bank_t0,
        bank_valid,
        out_sb_depth,
        tb,
        fidelity,
        str(x.memory_config()),
        str(r_out.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in coords])
        cbs = [
            _cb(crs, 0, ttnn.bfloat16, BF_TILE, kt),
            _cb(crs, 1, w_dtype, tb, wch * ch_tiles),
            _cb(crs, 7, ttnn.uint32, -(-rbytes // 64) * 64, 1),
            _cb(crs, 16, ttnn.bfloat16, BF_TILE, out_sb_depth * sbw),
        ]
        if sa != 0:
            cbs.append(_cb(crs, 4, w_dtype, tb, wch * ch_tiles))

        ct_r = [kt, kw, sbw, sa, ring, wch, max_req, eff_xrows, tb] + list(
            ttnn.TensorAccessorArgs(x).get_compile_time_args()
        )
        ct_w = [kt, kw, sbw, sa, ring, wch, max_req, k, tb, rows] + list(
            ttnn.TensorAccessorArgs(r_out).get_compile_time_args()
        )
        ct_c = [kt, kw, sbw, sa]

        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        x_addr = x.buffer_address()
        w_addr = packed["w"].buffer_address()
        r_addr = r_out.buffer_address()
        for idx, (c, b, vc) in enumerate(zip(coords, core_banks, vcs)):
            j = idx % cpb
            w_off = j * n_sb_core * sb_bytes
            col_tile0 = bank_t0[b] + j * n_sb_core * sbw
            nv_bank = bank_valid[b]
            nv_core = max(0, min(n_sb_core * sbw, nv_bank - j * n_sb_core * sbw))
            rd[c.x][c.y] = [x_addr, w_addr, b, w_off, n_sb_core, vc]
            wr[c.x][c.y] = [r_addr, idx, w_addr, b, w_off, n_sb_core, col_tile0, nv_core, shard_vocab, vc]
            cp[c.x][c.y] = [n_sb_core]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_head_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_head_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("fast_head_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct_c,
                    runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=dev_mod.FIDELITY[fidelity],
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=(sbw > 4),
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd = prog.kernels[0].runtime_args
        wr = prog.kernels[1].runtime_args
        x_addr = x.buffer_address()
        w_addr = packed["w"].buffer_address()
        r_addr = r_out.buffer_address()
        for c in coords:
            rd[c.x][c.y][0] = x_addr
            rd[c.x][c.y][1] = w_addr
            wr[c.x][c.y][0] = r_addr
            wr[c.x][c.y][2] = w_addr

    ttnn.generic_op([x, packed["w"], r_out], prog)
    return r_out, n_cores


class FastDeviceHead:
    """Single-dispatch rows=1..32 replacement for DeviceHead using lmhead_topk_op + head_pick.

    Supports both device_pick=True (exact BF16 rescore via head_pick.pick on device) and
    device_pick=False (host rescore via lmhead.pick_token).
    """

    API_VERSION = 2  # logits_topk and device_pick accept up to 32 rows.

    def __init__(
        self,
        device,
        weight=None,
        *,
        packed=None,
        rows=None,
        sbw=4,
        banks=None,
        max_banks=None,
        k=8,
        top=16,
        logits="bf16",
        device_pick=True,
        rescore=True,
        cpb=2,
        kw=8,
        ring=3,
        share=0.60,
        max_req=16384,
        xrows=0,
        cache_path=None,
        dtype=ttnn.bfloat4_b,
        fidelity=None,
    ):
        if logits not in ("bf16", "float32"):
            raise ValueError(f"FastDeviceHead: logits must be 'bf16' or 'float32', got {logits!r}")
        if packed is None:
            if weight is None:
                raise ValueError("FastDeviceHead: provide weight or packed")
            packed = pack_lmhead_subblock(
                device, weight, sbw=sbw, banks=banks, max_banks=max_banks, cache_path=cache_path, dtype=dtype
            )
            self._own_packed = True
        else:
            self._own_packed = False

        self.device = device
        self.packed = packed
        self.vocab = packed["vocab"]
        self.n_chips = int(packed.get("n_chips", 1))
        self.shard_vocab = int(packed.get("shard_vocab", self.vocab))
        self.dim = packed["dim"]
        self.k = k
        self.top = top
        self.logits = logits
        self.round = logits == "bf16"
        self.device_pick = bool(device_pick)
        self.rescore = bool(rescore)
        self.opts = dict(cpb=cpb, kw=kw, ring=ring, share=share, max_req=max_req, xrows=xrows, fidelity=fidelity)
        self.results = {}
        self.picks = {}
        self.miss = 0
        self.rows_t = None
        self.own_rows = False
        self.host = None

        if self.device_pick:
            if self.rescore:
                if not 1 <= top <= 32:
                    raise ValueError(f"FastDeviceHead: device_pick requires 1 <= top <= 32, got {top!r}")
                if rows is not None:
                    head_pick.check_rows(rows, self.dim, self.shard_vocab)
                    self.rows_t = rows
                elif weight is not None:
                    self.rows_t = (
                        head_pick.head_rows_mesh(device, weight, self.n_chips)
                        if self.n_chips > 1
                        else head_pick.head_rows(device, weight)
                    )
                    self.own_rows = True
                else:
                    raise ValueError("FastDeviceHead: device_pick=True with rescore=True requires rows or weight")
        else:
            if self.rescore and weight is None:
                raise ValueError("FastDeviceHead: host rescore requires weight")
            if weight is not None:
                self.host = weight.to(torch.bfloat16)

    def logits_topk(self, x, rows=1, ids_out=None):
        if type(rows) is not int or not 1 <= rows <= TILE:
            raise ValueError(f"FastDeviceHead supports 1 <= rows <= {TILE}, got {rows!r}")
        if rows > int(x.shape[-2]):
            raise ValueError(f"FastDeviceHead: rows={rows} exceeds x rows {int(x.shape[-2])}")
        if ids_out is not None and rows != 1:
            raise ValueError(f"FastDeviceHead: ids_out is supported for rows=1 only, got rows={rows}")
        xb, mc = x, x.memory_config()
        if mc.buffer_type != ttnn.BufferType.L1 or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            xb = ttnn.to_memory_config(x, ttnn.L1_MEMORY_CONFIG)
        r = self.results.get(rows)
        r, _nc = lmhead_topk_op(xb, self.packed, k=self.k, rows=rows, r_out=r, **self.opts)
        self.results[rows] = r
        if self.device_pick:
            if self.rescore:
                self.picks[rows] = head_pick.pick(
                    r,
                    xb,
                    self.rows_t,
                    rows,
                    self.k,
                    top=self.top,
                    logits=self.logits,
                    out=self.picks.get(rows),
                    valid=self.shard_vocab,
                    ids_out=ids_out,
                )
            else:
                self.picks[rows] = head_pick.pick_records(
                    r,
                    rows,
                    self.k,
                    self.shard_vocab,
                    out=self.picks.get(rows),
                    ids_out=ids_out,
                )
        if xb is not x:
            ttnn.deallocate(xb)
        return r

    def collect(self, x, rows=1, xh=None):
        if type(rows) is not int or not 1 <= rows <= TILE:
            raise ValueError(f"FastDeviceHead supports 1 <= rows <= {TILE}, got {rows!r}")
        if self.device_pick:
            tok, best, _ = (
                head_pick.mesh_tokens(self.picks[rows], rows, self.shard_vocab)
                if self.n_chips > 1
                else head_pick.tokens(self.picks[rows], rows)
            )
            self.miss += int((best != tok).sum())
            return tok
        vh, ids = linear.topk_records(self.results[rows], rows, self.k)
        # Empty slots sort below every valid BF16 score, including negative infinity.
        ranked = vh.masked_fill(torch.isneginf(vh) & (ids >= 0), torch.finfo(vh.dtype).min)
        if not self.rescore or self.host is None:
            best = ranked.argmax(dim=1)
            return ids[torch.arange(rows), best].clamp_min(0)
        take = min(self.top, int(ids.shape[1]))
        # Match the reader's candidate order when approximate scores tie.
        order = ranked.argsort(dim=1, descending=True, stable=True)[:, :take]
        cand_ids = ids.gather(1, order)
        cand_valid = cand_ids >= 0
        cand_ids_safe = cand_ids.clamp(min=0, max=self.vocab - 1)
        xv = xh if xh is not None else ttnn.to_torch(x)
        xv = xv.reshape(-1, self.dim)[:rows].to(torch.bfloat16).float()
        w_sel = self.host[cand_ids_safe.reshape(-1)].float().reshape(rows, take, self.dim)
        exact = torch.einsum("rd,rcd->rc", xv, w_sel)
        if self.round:
            exact = exact.to(torch.bfloat16).float()
        exact = torch.where(cand_valid, exact, torch.full_like(exact, float("-inf")))
        tok = lmhead.pick_token(exact, cand_ids.masked_fill(~cand_valid, self.vocab), self.vocab)
        tok = tok.masked_fill(tok == self.vocab, 0)
        dev_best = cand_ids_safe[:, 0]
        self.miss += int((dev_best != tok).sum())
        return tok

    def read_pick(self, pick_t, rows=1):
        if self.n_chips > 1:
            tok, _, _ = head_pick.mesh_tokens(pick_t, rows, self.shard_vocab)
        else:
            tok, _, _ = head_pick.tokens(pick_t, rows)
        return [int(t) for t in tok]

    def __call__(self, x, rows=1):
        self.logits_topk(x, rows)
        return self.collect(x, rows)

    def deallocate(self):
        for t in self.picks.values():
            ttnn.deallocate(t)
        self.picks = {}
        for r in self.results.values():
            ttnn.deallocate(r)
        self.results = {}
        if self.own_rows and self.rows_t is not None:
            ttnn.deallocate(self.rows_t)
            self.rows_t = None
            self.own_rows = False
        if self._own_packed and self.packed is not None and self.packed.get("w") is not None:
            ttnn.deallocate(self.packed["w"])
            self.packed["w"] = None
