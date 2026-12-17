# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""moe_fast.py: TRID-ring + XROWS + compact fast decode ops for moe8.pack() experts.

Consumes the exact P = moe8.pack(...) tensors (P["gu"], P["gu_table"], P["dn"]) with zero
repacking and zero extra DRAM, reusing moe_gu_compute.cpp / moe_dn_compute.cpp (and adding
compact exact-width moe_fast_gu_compute.cpp for SiLU SwiGLU).
"""

from fractions import Fraction
import sys
from pathlib import Path

import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev_mod  # noqa: E402
from common import source as src_mod  # noqa: E402
from moe import moe8  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"
TILE = dev_mod.TILE
TB = 576
BF_TILE = 2048

_PROGRAMS = {}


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



def _interleaved_mode(t):
    mc = t.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return 0
    return 2 if mc.buffer_type == ttnn.BufferType.DRAM else 1

def split_arg(share):
    """Encode reader weight-chunk share in [0.5, 0.95] or 1.0 (reader-only 0) for split.h."""
    s = float(share)
    if s >= 0.999:
        return 0
    if not 0.5 <= s <= 0.95:
        raise ValueError(f"moe_fast: unsupported share={share!r} (use [0.5, 0.95] or 1.0)")
    f = Fraction(1.0 - s).limit_denominator(24)
    if f == Fraction(1, 2):
        return 1
    p, nw = f.denominator, f.numerator
    pos = [(2 * i + 1) * p // (2 * nw) for i in range(nw)]
    mask = sum(1 << q for q in pos)
    if not (3 <= p <= 24 and nw >= 1 and (mask & 1) == 0 and (mask & (mask >> 1)) == 0 and mask != 0):
        raise ValueError(f"moe_fast: invalid split encoding for share={share!r}")
    return (p << 24) | mask


def gate_up_fast(
    x,
    P,
    ids,
    w,
    k,
    *,
    cpb=None,
    kw=8,
    ring=None,
    share=0.5714285714285714,
    contig=True,
    max_req=16384,
    xrows=0,
    fidelity="lofi",
    ids32=False,
    memory_config=None,
    act="silu",
    swap_noc=False,
    split_last=False,
    compact=False,
):
    """Bit-exact TRID-ring decode gate_up consuming P = moe8.pack(...) (supports G >= 1, gu_bias, kblock)."""
    device = x.device()
    H, I, banks = P["H"], P["I"], P["banks"]
    kt, it = H // TILE, I // TILE
    G, ncmax = moe8.gu_groups(it, banks)
    has_bias = bool(P.get("gu_bias", False))
    is_kblock = bool(P.get("kblock", False))
    if not 1 <= k <= 16:
        raise ValueError(f"gate_up_fast: k must be in 1..16, got {k!r}")
    if kw < 1 or kt % kw != 0:
        raise ValueError(f"gate_up_fast: kw={kw} must divide H//32={kt}")
    if ring is None:
        ring = 2 if bool(P.get("gu_bias", False)) else 1
    if not 1 <= ring <= 4:
        raise ValueError(f"gate_up_fast: ring must be in 1..4, got {ring!r}")
    if fidelity not in dev_mod.FIDELITY:
        raise ValueError(f"gate_up_fast: unknown fidelity {fidelity!r}")
    w_dtype = P.get("dtype", ttnn.bfloat4_b)
    tb = int(P.get("tb", TB))
    if fidelity == "hifi4" and w_dtype == ttnn.bfloat4_b:
        fidelity = "hifi3"
    if act not in moe8.ACTS:
        raise ValueError(f"gate_up_fast: unknown act {act!r}")

    eff_cpb = P["cpb"] if cpb is None else int(cpb)
    if eff_cpb < 1:
        raise ValueError(f"gate_up_fast: cpb must be >= 1, got {eff_cpb!r}")
    sa = split_arg(share)
    wch = ring + 1
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    h = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, k * I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
    )
    work = moe8._work(device, P, eff_cpb)
    use_split_last = bool(split_last) and eff_cpb == 2 and (k % 2 == 1) and G == 1
    use_group_split = (G > 1) and (eff_cpb > k) and not use_split_last
    use_compact = bool(compact) and (act in ("silu", "gelu_tanh")) and (ncmax <= 8) and G == 1 and not has_bias and not is_kblock
    max_units = -(-k // eff_cpb)
    max_total = -(-(k * G) // eff_cpb) if use_group_split else max_units * G
    if has_bias and max_total * ncmax > 96:
        raise ValueError(
            f"gate_up_fast: bias CB needs {max_total * ncmax} tiles (> 96) for k={k}, cpb={eff_cpb}, G={G}, nc={ncmax}"
        )

    key = (
        "gu_fast",
        dev_mod.cache_device_id(device),
        H,
        I,
        banks,
        k,
        bool(ids32),
        kw,
        eff_cpb,
        ring,
        wch,
        sa,
        bool(contig),
        max_req,
        xrows,
        fidelity,
        act,
        bool(swap_noc),
        use_split_last,
        use_group_split,
        use_compact,
        G,
        has_bias,
        is_kblock,
        tb,
        str(x.memory_config()),
        str(ids.memory_config()),
        str(w.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        out_pages = max(ncmax, max_total * (ncmax // 2))
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, BF_TILE, kt),
            _cb(cores, 1, w_dtype, tb, wch * kw * ncmax),
            _cb(cores, 9, ttnn.bfloat16, BF_TILE, 1),
            _cb(cores, 10, ttnn.bfloat16, BF_TILE, 1),
            _cb(cores, 16, ttnn.bfloat16, BF_TILE, out_pages),
        ]
        if use_compact:
            cbs.append(_cb(cores, 3, ttnn.bfloat16, BF_TILE, 1))
        else:
            cbs.append(_cb(cores, 2, ttnn.bfloat16, BF_TILE, max_total))
        if sa != 0:
            cbs.append(_cb(cores, 4, w_dtype, tb, wch * kw * ncmax))
        if has_bias:
            bst_pages = -(-(max_total * ncmax * 64) // BF_TILE)
            cbs.append(_cb(cores, 5, ttnn.bfloat16, BF_TILE, max_total * ncmax))
            cbs.append(_cb(cores, 6, ttnn.bfloat16, BF_TILE, bst_pages))

        x_mode = _interleaved_mode(x)
        x_incr = 1
        ct_r = [
            kt, kw, ncmax, k, eff_cpb, banks, it, int(ids32), int(contig), sa, ring, wch, max_req, xrows,
            int(use_split_last), int(use_compact), G, int(has_bias), tb, int(use_group_split), x_mode, x_incr,
        ]
        for t in (x, ids, w, P["gu_table"]):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [
            ncmax, k, eff_cpb, banks, it, int(ids32), sa, kt, kw, int(contig), ring, wch, max_req,
            int(use_split_last), int(use_compact), G, tb, int(use_group_split),
        ]
        for t in (h, ids, P["gu_table"]):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        if use_compact:
            ct_c = [kt, kw, ncmax, 2, sa, x_incr, moe8.ACTS[act]]
            c_src = _source("moe_fast_gu_compute.cpp")
        else:
            ct_c = [
                kt, kw, ncmax, 2 if moe8.ROWS_SFPU else 0, 0, sa,
                moe8.ACTS[act], int(has_bias), int(is_kblock), x_incr,
            ]
            c_src = moe8.source("moe_gu_compute.cpp")

        vcs = dev_mod.read_vcs([(c, (b,)) for c, b, _ in work])
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (c, b, j), vc in zip(work, vcs):
            total_u = len(range(j, k * G, eff_cpb)) if use_group_split else (max_units if use_split_last else len(range(j, k, eff_cpb))) * G
            rd[c.x][c.y] = [
                x.buffer_address(),
                P["gu"].buffer_address(),
                P["gu_table"].buffer_address(),
                ids.buffer_address(),
                w.buffer_address(),
                b,
                j,
                vc,
            ]
            wr[c.x][c.y] = [
                h.buffer_address(),
                ids.buffer_address(),
                b,
                j,
                P["gu"].buffer_address(),
                P["gu_table"].buffer_address(),
                vc,
            ]
            cp[c.x][c.y] = [total_u]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("moe_fast_gu_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.WriterConfigDescriptor() if swap_noc else ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("moe_fast_gu_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.ReaderConfigDescriptor() if swap_noc else ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=c_src,
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_c,
                    runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=dev_mod.FIDELITY[fidelity],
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
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        x_addr = x.buffer_address()
        gu_addr = P["gu"].buffer_address()
        tbl_addr = P["gu_table"].buffer_address()
        ids_addr = ids.buffer_address()
        w_addr = w.buffer_address()
        h_addr = h.buffer_address()
        for c, _, _ in work:
            r_args = rd[c.x][c.y]
            r_args[0] = x_addr
            r_args[1] = gu_addr
            r_args[2] = tbl_addr
            r_args[3] = ids_addr
            r_args[4] = w_addr
            w_args = wr[c.x][c.y]
            w_args[0] = h_addr
            w_args[1] = ids_addr
            w_args[4] = gu_addr
            w_args[5] = tbl_addr

    ttnn.generic_op([x, P["gu"], P["gu_table"], ids, w, h], prog)
    return h


def down_fast(
    h,
    P,
    ids,
    k,
    *,
    kw=8,
    ring=2,
    share=0.60,
    contig=True,
    max_req=16384,
    xrows=1,
    fidelity="lofi",
    ids32=False,
    memory_config=None,
    swap_noc=False,
    compact=False,
    residual=None,
    down_bias=None,
    scores=None,
    dense_out=False,
    ep_skip=False,
):
    """Bit-exact TRID-ring + XROWS decode down projection consuming P = moe8.pack(...)."""
    device = h.device()
    H, I, width = P["H"], P["I"], P["dn_width"]
    if P.get("dn8", False):
        raise ValueError(f"down_fast requires BFP4 pack (got dn8={P.get('dn8', False)})")
    is_kblock = bool(P.get("kblock", False))
    if not 1 <= k <= 16:
        raise ValueError(f"down_fast: k must be in 1..16, got {k!r}")
    it = I // TILE
    if kw < 1 or kw > it:
        raise ValueError(f"down_fast: kw={kw} must be in 1..{it}")
    if not 1 <= ring <= 4:
        raise ValueError(f"down_fast: ring must be in 1..4, got {ring!r}")
    if fidelity not in dev_mod.FIDELITY:
        raise ValueError(f"down_fast: unknown fidelity {fidelity!r}")
    w_dtype = P.get("dtype", ttnn.bfloat4_b)
    tb = int(P.get("tb", TB))
    if fidelity == "hifi4" and w_dtype == ttnn.bfloat4_b:
        fidelity = "hifi3"

    sa = split_arg(share)
    wch = ring + 1
    x_pages = (2 if sa != 0 else 1) * wch * kw
    ncmax = max(c for core in P["dn_core"] for _, c in core)
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    use_dense_out = bool(dense_out)
    if use_dense_out:
        if mc.buffer_type != ttnn.BufferType.L1 or mc.is_sharded():
            raise ValueError("down_fast: dense_out requires L1 interleaved memory_config")
        np_out = (H // TILE + 31) // 32
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, TILE, np_out * TILE]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
        )
    else:
        y = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
        )
    work = moe8._work(device, P)
    use_compact = bool(compact)
    has_res = residual is not None
    has_bias = down_bias is not None
    if has_bias:
        if scores is None:
            raise ValueError("down_fast: down_bias requires scores")
        if down_bias.dtype != ttnn.bfloat16 or down_bias.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"down_fast: down_bias must be bf16 TILE, got {down_bias.dtype} {down_bias.layout}")
        if scores.dtype != ttnn.bfloat16 or scores.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"down_fast: scores must be bf16 TILE, got {scores.dtype} {scores.layout}")
        e_dim = int(down_bias.shape[-2])
        if e_dim <= 0 or e_dim % TILE != 0:
            raise ValueError(f"down_fast: down_bias E={e_dim} must be a positive multiple of {TILE}")
        et = e_dim // TILE
    else:
        et = 0
    if has_res:
        if residual.dtype != ttnn.bfloat16 or residual.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"down_fast: residual must be bf16 TILE, got {residual.dtype} {residual.layout}")
    nt = H // TILE
    res_t = residual if has_res else y
    db_t = down_bias if has_bias else y
    sc_t = scores if has_bias else ids

    use_ep_skip = bool(ep_skip)
    if use_ep_skip and (it % kw != 0):
        raise ValueError(f"down_fast: ep_skip requires kw={kw} to divide I//32={it}")
    h_mode = 0 if use_ep_skip else _interleaved_mode(h)
    key = (
        "dn_fast",
        dev_mod.cache_device_id(device),
        H,
        I,
        P["banks"],
        P["cpb"],
        k,
        bool(ids32),
        kw,
        ring,
        wch,
        sa,
        bool(contig),
        max_req,
        xrows,
        fidelity,
        bool(swap_noc),
        use_compact,
        is_kblock,
        tb,
        use_ep_skip,
        str(h.memory_config()),
        str(ids.memory_config()),
        str(mc),
        int(use_dense_out),
        int(has_res),
        str(residual.memory_config()) if has_res else "",
        int(has_bias),
        et,
        str(down_bias.memory_config()) if has_bias else "",
        str(scores.memory_config()) if has_bias else "",
    )
    entry = _PROGRAMS.get(key)
    if entry is None:
        vcs = dev_mod.read_vcs([(c, (b,)) for c, b, _ in work])
        estride = it * width * tb
        if use_compact:
            groups = {}
            for item, vc in zip(work, vcs):
                c, b, j = item
                _, ncols = P["dn_core"][b][j]
                groups.setdefault(ncols, []).append((c, b, j, vc))
            cbs = []
            kernels = []
            grp_meta = []
            for nc_grp in sorted(groups):
                gitems = groups[nc_grp]
                gcores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _, _ in gitems])
                cbs.extend(
                    [
                        _cb(gcores, 0, ttnn.bfloat16, BF_TILE, x_pages),
                        _cb(gcores, 1, w_dtype, tb, wch * kw * nc_grp),
                        _cb(gcores, 9, ttnn.bfloat16, BF_TILE, 1),
                        _cb(gcores, 16, ttnn.bfloat16, BF_TILE, nc_grp),
                    ]
                )
                if sa != 0:
                    cbs.append(_cb(gcores, 4, w_dtype, tb, wch * kw * nc_grp))
                    cbs.append(_cb(gcores, 10, ttnn.bfloat16, BF_TILE, 1))
                if use_ep_skip:
                    cbs.append(_cb(gcores, 3, ttnn.bfloat16, BF_TILE, 1))
                if has_res:
                    cbs.append(_cb(gcores, 8, ttnn.bfloat16, BF_TILE, nc_grp))
                if has_bias:
                    cbs.append(_cb(gcores, 6, ttnn.bfloat16, BF_TILE, et))
                    cbs.append(_cb(gcores, 7, ttnn.bfloat16, BF_TILE, et * nc_grp))
                ct_r = [k, it, kw, nc_grp, int(ids32), int(contig), sa, ring, wch, x_pages, max_req, xrows, tb, int(has_bias), et, h_mode, int(use_ep_skip)]
                for t in (h, ids, sc_t):
                    ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
                ct_w = [nc_grp, sa, k, it, kw, int(contig), int(ids32), ring, wch, max_req, tb, int(has_res), int(has_bias), et, nt, int(use_dense_out), int(use_ep_skip)]
                for t in (y, ids, res_t, db_t):
                    ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
                full = nc_grp > 4
                ct_c = [k * it, kw, nc_grp, int(use_ep_skip), sa, int(full), int(is_kblock), int(has_res), int(has_bias), et, it]
                rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
                for c, b, j, vc in gitems:
                    b0 = P["dn_cols"][b][0]
                    c0, ncols = P["dn_core"][b][j]
                    coff = c0 * it * tb
                    rd[c.x][c.y] = [
                        h.buffer_address(), P["dn"].buffer_address(), ids.buffer_address(),
                        b, coff, ncols, estride, vc,
                    ] + ([scores.buffer_address()] if has_bias else [])
                    wr[c.x][c.y] = [
                        y.buffer_address(), b0 + c0, ncols, P["dn"].buffer_address(),
                        ids.buffer_address(), b, coff, estride, vc,
                    ] + ([residual.buffer_address()] if has_res else []) + ([down_bias.buffer_address()] if has_bias else [])
                r_idx = len(kernels)
                w_idx = r_idx + 1
                kernels.extend(
                    [
                        ttnn.KernelDescriptor(
                            kernel_source=_source("moe_fast_dn_reader.cpp"),
                            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                            core_ranges=gcores,
                            compile_time_args=ct_r,
                            runtime_args=rd,
                            config=ttnn.WriterConfigDescriptor() if swap_noc else ttnn.ReaderConfigDescriptor(),
                        ),
                        ttnn.KernelDescriptor(
                            kernel_source=_source("moe_fast_dn_writer.cpp"),
                            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                            core_ranges=gcores,
                            compile_time_args=ct_w,
                            runtime_args=wr,
                            config=ttnn.ReaderConfigDescriptor() if swap_noc else ttnn.WriterConfigDescriptor(),
                        ),
                        ttnn.KernelDescriptor(
                            kernel_source=_source("moe_fast_dn_compute.cpp"),
                            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                            core_ranges=gcores,
                            compile_time_args=ct_c,
                            runtime_args=ttnn.RuntimeArgs(),
                            config=ttnn.ComputeConfigDescriptor(
                                math_fidelity=dev_mod.FIDELITY[fidelity],
                                math_approx_mode=False,
                                fp32_dest_acc_en=True,
                                dst_full_sync_en=full,
                            ),
                        ),
                    ]
                )
                grp_meta.append((r_idx, w_idx, [c for c, _, _, _ in gitems]))
            entry = (ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs), grp_meta)
            _PROGRAMS[key] = entry
        else:
            cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
            cbs = [
                _cb(cores, 0, ttnn.bfloat16, BF_TILE, x_pages),
                _cb(cores, 1, w_dtype, tb, wch * kw * ncmax),
                _cb(cores, 9, ttnn.bfloat16, BF_TILE, 1),
                _cb(cores, 16, ttnn.bfloat16, BF_TILE, ncmax),
            ]
            if sa != 0:
                cbs.append(_cb(cores, 4, w_dtype, tb, wch * kw * ncmax))
                cbs.append(_cb(cores, 10, ttnn.bfloat16, BF_TILE, 1))
            if use_ep_skip:
                cbs.append(_cb(cores, 3, ttnn.bfloat16, BF_TILE, 1))
            if has_res:
                cbs.append(_cb(cores, 8, ttnn.bfloat16, BF_TILE, ncmax))
            if has_bias:
                cbs.append(_cb(cores, 6, ttnn.bfloat16, BF_TILE, et))
                cbs.append(_cb(cores, 7, ttnn.bfloat16, BF_TILE, et * ncmax))

            ct_r = [k, it, kw, ncmax, int(ids32), int(contig), sa, ring, wch, x_pages, max_req, xrows, tb, int(has_bias), et, h_mode, int(use_ep_skip)]
            for t in (h, ids, sc_t):
                ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct_w = [ncmax, sa, k, it, kw, int(contig), int(ids32), ring, wch, max_req, tb, int(has_res), int(has_bias), et, nt, int(use_dense_out), int(use_ep_skip)]
            for t in (y, ids, res_t, db_t):
                ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            full = ncmax > 4
            ct_c = [k * it, kw, ncmax, int(use_ep_skip), sa, int(full), int(is_kblock), int(has_res), int(has_bias), et, it]

            rd, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
            for (c, b, j), vc in zip(work, vcs):
                b0 = P["dn_cols"][b][0]
                c0, ncols = P["dn_core"][b][j]
                coff = c0 * it * tb
                rd[c.x][c.y] = [
                    h.buffer_address(), P["dn"].buffer_address(), ids.buffer_address(),
                    b, coff, ncols, estride, vc,
                ] + ([scores.buffer_address()] if has_bias else [])
                wr[c.x][c.y] = [
                    y.buffer_address(), b0 + c0, ncols, P["dn"].buffer_address(),
                    ids.buffer_address(), b, coff, estride, vc,
                ] + ([residual.buffer_address()] if has_res else []) + ([down_bias.buffer_address()] if has_bias else [])

            pdesc = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=_source("moe_fast_dn_reader.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=ct_r,
                        runtime_args=rd,
                        config=ttnn.WriterConfigDescriptor() if swap_noc else ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("moe_fast_dn_writer.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=ct_w,
                        runtime_args=wr,
                        config=ttnn.ReaderConfigDescriptor() if swap_noc else ttnn.WriterConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=_source("moe_fast_dn_compute.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                        core_ranges=cores,
                        compile_time_args=ct_c,
                        runtime_args=ttnn.RuntimeArgs(),
                        config=ttnn.ComputeConfigDescriptor(
                            math_fidelity=dev_mod.FIDELITY[fidelity],
                            math_approx_mode=False,
                            fp32_dest_acc_en=True,
                            dst_full_sync_en=full,
                        ),
                    ),
                ],
                semaphores=[],
                cbs=cbs,
            )
            entry = (pdesc, [(0, 1, [c for c, _, _ in work])])
            _PROGRAMS[key] = entry
    else:
        pdesc, grp_meta = entry
        h_addr = h.buffer_address()
        dn_addr = P["dn"].buffer_address()
        ids_addr = ids.buffer_address()
        y_addr = y.buffer_address()
        res_addr = residual.buffer_address() if has_res else 0
        db_addr = down_bias.buffer_address() if has_bias else 0
        sc_addr = scores.buffer_address() if has_bias else 0
        for r_idx, w_idx, gcoords in grp_meta:
            rd, wr = pdesc.kernels[r_idx].runtime_args, pdesc.kernels[w_idx].runtime_args
            for c in gcoords:
                r_args = rd[c.x][c.y]
                r_args[0] = h_addr
                r_args[1] = dn_addr
                r_args[2] = ids_addr
                if has_bias:
                    r_args[8] = sc_addr
                w_args = wr[c.x][c.y]
                w_args[0] = y_addr
                w_args[3] = dn_addr
                w_args[4] = ids_addr
                wi = 9
                if has_res:
                    w_args[wi] = res_addr
                    wi += 1
                if has_bias:
                    w_args[wi] = db_addr

    ios = [h, P["dn"], ids, y]
    if has_res:
        ios.append(residual)
    if has_bias:
        ios.append(down_bias)
        ios.append(scores)
    ttnn.generic_op(ios, entry[0])
    return y
