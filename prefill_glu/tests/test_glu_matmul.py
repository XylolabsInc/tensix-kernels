# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Correctness of glu_matmul (prefill_glu/glu_matmul.py) on a Tensix device or ttsim.

  python -s prefill_glu/tests/test_glu_matmul.py [test names]     # or: pytest -s prefill_glu/tests

Every random tensor is seeded with the case's index: x ~ N(0, 1) in bf16, weights ~ N(0, 0.02) converted to their
device format; the references use the device's own values (ttnn.to_torch of x and of the weights). out is filled with
a NaN word pattern before each call. Each case runs with weights in bfloat4_b and bfloat8_b (the first case also
bfloat16), interleaved and DRAM width-sharded, at LoFi and HiFi4 (the first case also HiFi2), with col0 64 inside a
wider out, for every mode its act supports, against:
- raw: g and u word for word against ttnn.linear on the same configs;
- exact: h word for word against stock() (silu, gelu); gelu_tanh: mean relative error against float64 at most 1.05 x
  that of the host 16-bit model on the device's own g and u (raw mode's), plus 1e-6;
- fp32: mean relative error against float64 at most 1.05 x the stock chain's (silu, gelu) or the host 16-bit model's
  (gelu_tanh), plus 1e-6;
- every mode at HiFi4 against float64: relative L2 error at most 1 %, PCC above 0.9999;
- the columns outside the written range: every word unchanged;
- two identical calls, and a cached program with new tensors against a freshly built one: every word equal.
The in-place column block, the joined product and the forced smaller row block cases compare as their rows of the
specification say. The trace check prints SKIP under slow dispatch (ttsim). The refusals are host tests
(tests/test_host_guards.py).
"""

import os
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import device as cdev  # noqa: E402
from common.testing import main  # noqa: E402
from prefill_glu import glu_matmul as gm  # noqa: E402

BF = torch.bfloat16
NAN_WORD = 0x7FC1  # a quiet NaN with a payload, in every word of out before a call
COL0 = 64
FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi4": ttnn.MathFidelity.HiFi4}
DT = {"bfloat4_b": ttnn.bfloat4_b, "bfloat8_b": ttnn.bfloat8_b, "bfloat16": ttnn.bfloat16}
MODES_OF = {"silu": ("exact", "fp32", "raw"), "gelu": ("exact", "fp32", "raw"), "gelu_tanh": ("exact", "fp32", "raw")}


def pcfg(grid, ibw, sh, sw, obh, pM, pN):
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=grid, in0_block_w=ibw, out_subblock_h=sh, out_subblock_w=sw, out_block_h=obh,
        out_block_w=pN, per_core_M=pM, per_core_N=pN, transpose_mcast=False, fused_activation=None,
    )


def ccfg(device, fid):
    return ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=FID[fid], math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


def words(t):
    return ttnn.to_torch(t).contiguous().view(torch.int16)


def filled_out(device, M, N):
    w = torch.full((1, 1, M, N), NAN_WORD, dtype=torch.int16).view(BF)
    return ttnn.from_torch(w, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def weight(device, w, dtype, sharded):
    k, n = w.shape
    mc = cdev.sharded_memcfg(device, k, n) if sharded else ttnn.DRAM_MEMORY_CONFIG
    return ttnn.from_torch(w.reshape(1, 1, k, n), dtype=DT[dtype], layout=ttnn.TILE_LAYOUT, device=device,
                           memory_config=mc)


def report(ok, text):
    print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)
    assert ok, text


def rel_pcc(h, ref):
    h, ref = h.double().flatten(), ref.double().flatten()
    e = ((h - ref).norm() / ref.norm()).item()
    p = torch.corrcoef(torch.stack([h, ref]))[0, 1].item()
    return e, p


class Layer:
    """x, gate and up of one case on the device, and their device values."""

    def __init__(self, device, seed, M, K, Nw, dtype, sharded):
        torch.manual_seed(seed)
        self.device, self.M, self.K, self.Nw, self.dtype, self.sharded = device, M, K, Nw, dtype, sharded
        self.x = torch.randn(M, K).to(BF)
        g, u = torch.randn(K, Nw) * 0.02, torch.randn(K, Nw) * 0.02
        self.tx = ttnn.from_torch(self.x.reshape(1, 1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                  device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.tg, self.tu = weight(device, g, dtype, sharded), weight(device, u, dtype, sharded)
        self.gv = ttnn.to_torch(self.tg).reshape(K, Nw).double()
        self.uv = ttnn.to_torch(self.tu).reshape(K, Nw).double()

    def ref(self, act, w0, nb):
        return gm.reference(self.x.double(), self.gv[:, w0 : w0 + nb], self.uv[:, w0 : w0 + nb], act)


def run_block(name, L, act, pc, cc, wcol0=0, nb=None, modes=None, stock_ref=None, checks_cache=False):
    """One weight format, placement and fidelity of a case: every mode against its references. stock_ref: (g, u, h)
    of the stock chain for these columns (words), computed here when None."""
    M, nb = L.M, (L.Nw - wcol0 if nb is None else nb)
    nout = COL0 + 2 * nb + 64
    if stock_ref is None:
        g, u, h = gm.stock(L.tx, L.tg, L.tu, act=act, program_config=pc, compute_kernel_config=cc)
        stock_ref = (words(g).reshape(M, -1), words(u).reshape(M, -1), None if h is None else words(h).reshape(M, -1))
    sg, su, sh = stock_ref
    ref = L.ref(act, wcol0, nb)
    hifi4 = cc.math_fidelity == ttnn.MathFidelity.HiFi4
    out = {}
    for mode in modes or MODES_OF[act]:
        o = filled_out(L.device, M, nout)
        gm.glu_matmul(L.tx, L.tg, L.tu, o, COL0, act=act, mode=mode, wcol0=wcol0, nb=nb, program_config=pc,
                      compute_kernel_config=cc)
        w = words(o).reshape(M, nout)
        width = 2 * nb if mode == "raw" else nb
        outside = torch.cat([w[:, :COL0], w[:, COL0 + width :]], dim=1)
        report(bool((outside == NAN_WORD).all()),
               f"{name} {mode}: the columns outside [{COL0}, {COL0 + width}) unchanged")
        out[mode] = w[:, COL0 : COL0 + width]
    if "raw" in out:
        report(torch.equal(out["raw"][:, :nb], sg), f"{name} raw: g word for word against ttnn.linear")
        report(torch.equal(out["raw"][:, nb:], su), f"{name} raw: u word for word against ttnn.linear")
        if hifi4:
            for half, ref_t, what in ((0, L.x.double() @ L.gv[:, wcol0 : wcol0 + nb], "g"),
                                      (1, L.x.double() @ L.uv[:, wcol0 : wcol0 + nb], "u")):
                v = out["raw"][:, half * nb : (half + 1) * nb].contiguous().view(BF)
                e, p = rel_pcc(v, ref_t)
                report(e <= 0.01 and p > 0.9999,
                       f"{name} raw {what} at HiFi4 against float64: {100 * e:.4f} %, pcc {p:.6f}")
    g16 = sg.contiguous().view(BF).double()
    u16 = su.contiguous().view(BF).double()
    floor16 = gm.mean_rel(gm.host16(g16, u16, act), ref)
    stock_err = None if sh is None else gm.mean_rel(sh.contiguous().view(BF), ref)
    for mode in ("exact", "fp32"):
        if mode not in out:
            continue
        h = out[mode].contiguous().view(BF)
        if mode == "exact" and sh is not None:
            report(torch.equal(out[mode], sh), f"{name} exact: h word for word against the stock chain")
        else:
            base = stock_err if (mode == "fp32" and stock_err is not None) else floor16
            what = "the stock chain's" if base is stock_err else "the host 16-bit model's"
            err = gm.mean_rel(h, ref)
            report(err <= 1.05 * base + 1e-6,
                   f"{name} {mode}: mean relative error {err:.6g} against float64, at most 1.05 x {what} "
                   f"{base:.6g} + 1e-6")
        if hifi4:
            e, p = rel_pcc(h, ref)
            report(e <= 0.01 and p > 0.9999, f"{name} {mode} at HiFi4 against float64: {100 * e:.4f} %, pcc {p:.6f}")
    if checks_cache:
        mode = "exact"
        o1 = filled_out(L.device, M, nout)
        gm.glu_matmul(L.tx, L.tg, L.tu, o1, COL0, act=act, mode=mode, wcol0=wcol0, nb=nb, program_config=pc,
                      compute_kernel_config=cc)
        report(torch.equal(words(o1).reshape(M, nout)[:, COL0 : COL0 + nb], out[mode]), f"{name}: two identical calls")
        # new tensors through the cached program, then a freshly built program
        tx2 = ttnn.from_torch(L.x.reshape(1, 1, M, L.K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                              device=L.device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        tg2 = weight(L.device, L.gv.float(), L.dtype, L.sharded)
        tu2 = weight(L.device, L.uv.float(), L.dtype, L.sharded)
        o2 = filled_out(L.device, M, nout)
        gm.glu_matmul(tx2, tg2, tu2, o2, COL0, act=act, mode=mode, wcol0=wcol0, nb=nb, program_config=pc,
                      compute_kernel_config=cc)
        gm._PROGRAMS.clear()
        o3 = filled_out(L.device, M, nout)
        gm.glu_matmul(tx2, tg2, tu2, o3, COL0, act=act, mode=mode, wcol0=wcol0, nb=nb, program_config=pc,
                      compute_kernel_config=cc)
        report(torch.equal(words(o2), words(o3)), f"{name}: a cached program with new tensors against a fresh one")
    return out, stock_ref


def sweep(device, name, seed, M, K, N, pc, acts=("silu",), dtypes=("bfloat4_b", "bfloat8_b"), fids=("lofi", "hifi4")):
    for act in acts:
        for dtype in dtypes:
            for sharded in (False, True):
                L = Layer(device, seed, M, K, N, dtype, sharded)
                for fid in fids:
                    label = f"{name} [{act}, {dtype}, {'sharded' if sharded else 'interleaved'}, {fid}]"
                    run_block(label, L, act, pc, ccfg(device, fid), checks_cache=(fid == fids[0] and not sharded))


def grid(device, x, y):
    g = device.compute_with_storage_grid_size()
    assert x <= g.x and y <= g.y, (x, y, g)
    return ttnn.CoreCoord(x, y)


def test_one_k_block(device):
    # 128 x 256 x 640: in0_block_w equal to K (one K block); the case with bfloat16 weights and HiFi2 too
    sweep(device, "one K block", 1, 128, 256, 640, pcfg(grid(device, 5, 4), 8, 1, 2, 1, 1, 4),
          dtypes=("bfloat4_b", "bfloat8_b", "bfloat16"), fids=("lofi", "hifi2", "hifi4"))


def test_k_blocks_partial_column(device):
    # 128 x 512 x 832: four K blocks (the reload of the last), the last core column with 2 of 4 columns
    sweep(device, "K blocks, partial column", 2, 128, 512, 832, pcfg(grid(device, 7, 4), 4, 1, 2, 1, 1, 4))


def test_uneven_passes(device):
    # 256 x 1024 x 1088: per_core_N 5 (passes of 3 and 2 columns), the last core column with 4 of 5
    sweep(device, "uneven passes", 3, 256, 1024, 1088, pcfg(grid(device, 7, 4), 4, 2, 1, 2, 2, 5))


def test_row_blocks_row_tail(device):
    # 200 x 512 x 1024: two row blocks of 2 tiles a core (out_block_h below per_core_M), M not a multiple of 32
    sweep(device, "row blocks, row tail", 4, 200, 512, 1024, pcfg(grid(device, 8, 2), 4, 1, 2, 2, 4, 4))


def test_wide_block(device):
    # 512 x 512 x 4352: Qwen3.8-27B's intermediate (17408) in four column blocks, K scaled down
    sweep(device, "wide block", 5, 512, 512, 4352, pcfg(grid(device, 8, 8), 4, 2, 1, 2, 2, 17))


def test_qwen35_like(device):
    # 256 x 512 x 3072: Qwen3.5-9B's intermediate (12288) in four blocks, K scaled down
    sweep(device, "Qwen3.5-9B-like", 6, 256, 512, 3072, pcfg(grid(device, 8, 8), 4, 1, 2, 1, 1, 12))


def test_gemma4_geglu(device):
    # 256 x 512 x 1280: the E4B and 31B GeGLU MLPs scaled down, gelu (erf) and gelu_tanh
    sweep(device, "Gemma 4 GeGLU", 7, 256, 512, 1280, pcfg(grid(device, 8, 8), 4, 1, 1, 1, 1, 5),
          acts=("gelu", "gelu_tanh"))


def test_in_place_column_block(device):
    # 256 x 512, Nw 2560, wcol0 1280, Nb 1280: weights read in place, compared with columns [1280, 2560) of the
    # whole-width stock ops (in0_block_w the whole matrix's)
    whole = pcfg(grid(device, 8, 8), 4, 1, 2, 1, 1, 10)
    block = pcfg(grid(device, 8, 8), 4, 1, 1, 1, 1, 5)
    for dtype in ("bfloat4_b", "bfloat8_b"):
        for sharded in (False, True):
            L = Layer(device, 8, 256, 512, 2560, dtype, sharded)
            for fid in ("lofi", "hifi4"):
                cc = ccfg(device, fid)
                g, u, h = gm.stock(L.tx, L.tg, L.tu, act="silu", program_config=whole, compute_kernel_config=cc)
                sr = tuple(words(t).reshape(256, 2560)[:, 1280:] for t in (g, u, h))
                label = f"in-place column block [{dtype}, {'sharded' if sharded else 'interleaved'}, {fid}]"
                run_block(label, L, "silu", block, cc, wcol0=1280, nb=1280, stock_ref=sr)


def test_joined_product(device):
    # 256 x 512, N 2048 in four blocks: four calls into one out (weights read in place) against the stock chain on
    # each block's weights followed by ttnn.concat
    pc = pcfg(grid(device, 8, 8), 4, 1, 2, 1, 1, 2)
    for dtype in ("bfloat4_b", "bfloat8_b"):
        for sharded in (False, True):
            L = Layer(device, 9, 256, 512, 2048, dtype, sharded)
            for fid in ("lofi", "hifi4"):
                cc = ccfg(device, fid)
                o = filled_out(device, 256, 2048 + 128)
                hs = []
                for j in range(4):
                    gm.glu_matmul(L.tx, L.tg, L.tu, o, COL0 + 512 * j, act="silu", wcol0=512 * j, nb=512,
                                  program_config=pc, compute_kernel_config=cc)
                    gj = weight(device, ttnn.to_torch(L.tg).reshape(512, 2048)[:, 512 * j : 512 * (j + 1)].float(),
                                dtype, sharded)
                    uj = weight(device, ttnn.to_torch(L.tu).reshape(512, 2048)[:, 512 * j : 512 * (j + 1)].float(),
                                dtype, sharded)
                    hs.append(gm.stock(L.tx, gj, uj, act="silu", program_config=pc, compute_kernel_config=cc)[2])
                joined = ttnn.concat(hs, dim=-1)
                w = words(o).reshape(256, -1)
                label = f"joined product [{dtype}, {'sharded' if sharded else 'interleaved'}, {fid}]"
                report(torch.equal(w[:, COL0 : COL0 + 2048], words(joined).reshape(256, 2048)),
                       f"{label}: four calls into one out against the stock chain and ttnn.concat")
                outside = torch.cat([w[:, :COL0], w[:, COL0 + 2048 :]], dim=1)
                report(bool((outside == NAN_WORD).all()), f"{label}: the columns outside the blocks unchanged")


def test_forced_row_block(device):
    # as "row blocks, row tail", with a large L1 tensor allocated first: the fallback row block, bits equal
    pc = pcfg(grid(device, 8, 2), 4, 1, 2, 2, 4, 4)
    for dtype in ("bfloat4_b", "bfloat8_b"):
        for sharded in (False, True):
            L = Layer(device, 10, 200, 512, 1024, dtype, sharded)
            for fid in ("lofi", "hifi4"):
                cc = ccfg(device, fid)
                label = f"forced row block [{dtype}, {'sharded' if sharded else 'interleaved'}, {fid}]"
                base, _ = run_block(label + " unforced", L, "silu", pc, cc, modes=("exact",))
                o = filled_out(device, 200, COL0 + 1024 + 64)
                plan0 = gm.plan(L.tx, L.tg, L.tu, o, COL0, program_config=pc, compute_kernel_config=cc)
                hog = hog_l1(device, plan0)
                try:
                    plan1 = gm.plan(L.tx, L.tg, L.tu, o, COL0, program_config=pc, compute_kernel_config=cc)
                    report(plan1["obh"] < plan0["obh"], f"{label}: row block {plan0['obh']} -> {plan1['obh']} with "
                           "less free L1")
                    gm.glu_matmul(L.tx, L.tg, L.tu, o, COL0, act="silu", program_config=pc, compute_kernel_config=cc)
                    report(torch.equal(words(o).reshape(200, -1)[:, COL0 : COL0 + 1024], base["exact"]),
                           f"{label}: the fallback row block against the unforced run, word for word")
                finally:
                    ttnn.deallocate(hog)


def test_trace(device):
    """The op captured in a trace and replayed, word for word with the eager call (fast dispatch only)."""
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        print("SKIP trace: capture and replay need fast dispatch (slow dispatch here, as on ttsim)")
        return
    pc = pcfg(grid(device, 7, 4), 4, 1, 2, 1, 1, 4)
    cc = ccfg(device, "hifi4")
    L = Layer(device, 11, 128, 512, 832, "bfloat8_b", False)
    o0, o1 = filled_out(device, 128, 896), filled_out(device, 128, 896)
    gm.glu_matmul(L.tx, L.tg, L.tu, o0, COL0, program_config=pc, compute_kernel_config=cc)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    gm.glu_matmul(L.tx, L.tg, L.tu, o1, COL0, program_config=pc, compute_kernel_config=cc)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    report(torch.equal(words(o1), words(o0)), "trace: the replayed call against the eager one, word for word")
    ttnn.release_trace(device, tid)


def hog_l1(device, plan):
    """An L1 tensor that leaves room for the smaller row block's circular buffers but not for out_block_h's: its pages
    spread over the L1 banks the allocator reports, each bank keeping the midpoint of the two totals free."""
    keep = (plan["l1_bytes"] + plan["l1_bytes_small"]) // 2 + gm.L1_MARGIN
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    pages = (view.largest_contiguous_bytes_free_per_bank - keep) // 2048 * view.num_banks
    return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32 * pages]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                          ttnn.L1_MEMORY_CONFIG)


if __name__ == "__main__":
    sys.exit(main(globals()))
