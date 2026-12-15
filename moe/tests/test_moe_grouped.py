# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Correctness of the grouped-expert MoE (moe/moe_grouped.py) on a Tensix device or ttsim.

  python -s moe/tests/test_moe_grouped.py [test names]     # or, with pytest: pytest -s moe/tests

Weights are random normals (gate/up and down scale 0.02) packed with moe8.pack; the references use the pack's own
BFP4_b values (moe8.bfp4_values of the same tiles). x is normal, rounded to bf16; the logits are normal float32. Every
random tensor is seeded with the case's index. Per case (shapes scaled down from public model configs):
1. route_rows against moe8.route called on each 32-row tile on the device: ids and weights (and the shared gate) bit
   for bit; ids equal to moe8.route_reference's, weights within 1 bf16 ulp of it (or 2^-29 times the scale);
2. plan against plan_reference on the device's ids and weight bits: units (count and list), gidx, coef, inv, dst exact;
3. gather: xg[p] equals x[gidx[p]] bit for bit for every gathered row that is not padding;
4. yt filled with NaN before experts: afterwards every (row, partial) finite;
5. combine_sum against the device's own yt: every element of y a bf16 neighbor of the exact float32 sum and within 1
   bf16 ulp of that sum rounded to nearest even;
6. y against the float64 reference at HiFi4 (1 %, PCC > 0.9999) and at HiFi2 (1.6 %);
7. y against the public R-row path (gate_up_rows then down_rows, 32 rows a call) on the same routing: at most 0.1 %;
8. bit for bit against the case's default run: each other mb that fits L1, nocs 2, rot off, depth 1 and 3,
   rows_per_call 32 and 64 (those below S), and a permutation of the rows;
9. nh 2 (small and gpt-oss-20b-like): within the float64 bar and at most 0.1 % from nh 1;
10. moe() with S = 100: equal bit for bit to the first 100 rows of a 128-row call whose last 28 rows hold other data.
gpt-oss-20b-like also checks add_down_bias's term against float64 (1 %). The trace check prints SKIP under slow
dispatch (ttsim). The refusals and the no-read-back check are host tests (tests/test_host_guards.py).
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.testing import check, main, same  # noqa: E402
from moe import moe8  # noqa: E402
from moe import moe_grouped as mg  # noqa: E402

BF = torch.bfloat16
REL_HIFI4, PCC = 0.01, 0.9999
REL_HIFI2 = 0.016
REL_ROWS = 0.001  # against the R-row path, and nh 2 against nh 1

CASES = {
    "small": dict(seed=1, E=32, k=4, H=256, I=128, S=64, act="silu", mb=1, nh2=True, partial=True),
    "gpt-oss-20b-like": dict(
        seed=2, E=32, k=4, H=512, I=512, S=128, act="swiglu_oai", bias=True, kblock=True, mb=2, down_bias=True,
        nh2=True,
    ),
    "Qwen3.6-35B-A3B-like": dict(seed=3, E=256, k=8, H=256, I=128, S=64, act="silu", shared=True, W=288),
    "Gemma 4 26B-A4B-like": dict(seed=4, E=128, k=8, H=512, I=704, S=96, act="gelu_tanh"),
    "group-limited": dict(
        seed=5, E=64, k=4, H=256, I=128, S=64, act="silu", kind="sigmoid", score_bias=True, groups=(8, 4), scale=1.8,
        slot=64,
    ),
    "skew": dict(seed=6, E=32, k=4, H=256, I=128, S=256, act="silu", skew=True, mbs=(1, 2, 4)),
}


def u16(t):
    return t.reshape(-1).view(torch.int16).to(torch.int64) & 0xFFFF


def to_np_u32(t):
    return (ttnn.to_torch(t).reshape(-1).to(torch.int64) & 0xFFFFFFFF).numpy()


def dev(device, t, dtype, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def bfp4_np(w, kblock):
    """The BFP4_b values the pack holds for w [K, N] (moe8.bfp4_tiles, as the pack converts), as float64 [K, N]."""
    k, n = w.shape
    v = moe8.bfp4_values(moe8.bfp4_tiles(w, kblock=kblock), kblock=kblock)
    return v.transpose(0, 2, 1, 3).reshape(k, n).astype(np.float64)


class Case:
    """One case's layer: the pack, its float64 views, x and the router's logits (host and device)."""

    def __init__(self, device, name, c):
        self.name, self.c, self.device = name, c, device
        torch.manual_seed(c["seed"])
        E, H, I, S = c["E"], c["H"], c["I"], c["S"]
        self.slot = c.get("slot")
        self.PE = E + (1 if self.slot is not None else 0)  # the pack's experts (a fixed slot is one more)
        self.k = c["k"]
        self.ks = self.k + (1 if self.slot is not None else 0)
        gu = torch.randn(self.PE, H, 2 * I) * 0.02  # [up | gate]
        dn = torch.randn(self.PE, I, H) * 0.02
        kb = bool(c.get("kblock"))
        self.gb = torch.randn(self.PE, 2 * I) * 0.1 if c.get("bias") else None
        # cores a bank: at most one per down column of a bank (the R-row path's down reader reads every core's
        # columns, and a core with none would read zero bytes)
        cpb = max(1, min(3, (H // 32) // moe8.dram_banks(device)))
        self.P = moe8.pack(device, gu, dn, cores_per_bank=cpb, gu_bias=self.gb, kblock=kb)
        self.U = np.stack([bfp4_np(gu[e, :, :I], kb) for e in range(self.PE)])
        self.G = np.stack([bfp4_np(gu[e, :, I:], kb) for e in range(self.PE)])
        self.D = np.stack([bfp4_np(dn[e], kb) for e in range(self.PE)])
        self.bu = self.bg = None
        if self.gb is not None:
            b = self.gb.to(BF).double().numpy()
            self.bu, self.bg = b[:, :I], b[:, I:]
        self.W = c.get("W", E)
        self.x = torch.randn(S, H).to(BF)
        lg = torch.randn(S, self.W)
        if c.get("skew"):
            lg[:, [3, 11, 17, 29]] += 10.0  # every row favors the same 4 experts
        self.logits = lg
        self.sb = torch.randn(E) * 0.1 if c.get("score_bias") else None
        self.tsb = None if self.sb is None else dev(device, self.sb.reshape(1, 1, 1, E), ttnn.float32)
        self.route_kw = {"kind": c.get("kind", "softmax")}
        if self.W != E:
            self.route_kw["experts"] = E
        for key in ("groups", "scale", "slot"):
            if c.get(key) is not None:
                self.route_kw[key] = c[key]
        if self.tsb is not None:
            self.route_kw["bias"] = self.tsb
        if c.get("shared"):
            self.route_kw["shared"] = True

    def inputs(self, x=None, logits=None):
        x = self.x if x is None else x
        logits = self.logits if logits is None else logits
        S = x.shape[0]
        return dev(self.device, x.reshape(1, 1, S, -1), ttnn.bfloat16), dev(
            self.device, logits.reshape(1, 1, S, -1).float(), ttnn.float32
        )

    def run(self, x=None, logits=None, fidelity="hifi2", **kw):
        kw.setdefault("mb", self.c.get("mb", 1))
        tx, tl = self.inputs(x, logits)
        y, B = mg.moe(tx, self.P, tl, self.k, act=self.c["act"], route_kw=self.route_kw, fidelity=fidelity, **kw)
        return y, B

    def reference(self, ids, w):
        x = self.x.double().numpy()
        return mg.reference(x, self.G, self.U, self.D, ids, w, self.c["act"], self.bg, self.bu)


def host_y(y, S, H):
    return ttnn.to_torch(y).reshape(-1, H)[:S]


def run_case(device, name):
    c = CASES[name]
    cs = Case(device, name, c)
    S, H, E, ks = c["S"], c["H"], c["E"], cs.ks
    q = ks * c.get("nh", 1)

    # the default run, step by step, with the checks of each step
    mb = c.get("mb", 1)
    B = mg.buffers(device, S, ks, cs.PE, H, mb=mb)
    tx, tl = cs.inputs()
    kw = dict(cs.route_kw)
    if kw.get("shared"):
        kw["shared"] = B["shared"]
    mg.route_rows(tl, B["ids"], B["w"], cs.k, **kw)
    ids = u16(ttnn.to_torch(B["ids"])).reshape(S, ks).numpy()
    wbits = u16(ttnn.to_torch(B["w"])).reshape(S, ks).numpy()
    wts = ttnn.to_torch(B["w"]).reshape(S, ks).float().numpy()

    # 1. route_rows against moe8.route on each 32-row tile (and the host reference)
    tiles = []
    for t in range(S // 32):
        lt = dev(device, cs.logits[32 * t : 32 * t + 32].reshape(1, 1, 32, -1).float(), ttnn.float32)
        ti = dev(device, torch.zeros(1, 1, 32, ks, dtype=torch.int16), ttnn.uint16)
        tw = dev(device, torch.zeros(1, 1, 32, ks, dtype=BF), ttnn.bfloat16)
        rk = dict(cs.route_kw)
        tg = None
        if rk.get("shared"):
            tg = dev(device, torch.zeros(1, 1, 32, 1, dtype=BF), ttnn.bfloat16)
            rk["shared"] = tg
        moe8.route(lt, ti, tw, cs.k, **rk)
        tiles.append((ti, tw, tg))
    pi = torch.cat([u16(ttnn.to_torch(ti)).reshape(32, ks) for ti, _, _ in tiles])
    pw = torch.cat([u16(ttnn.to_torch(tw)).reshape(32, ks) for _, tw, _ in tiles])
    same(f"{name}: route_rows ids against moe8.route per tile", torch.from_numpy(ids), pi)
    same(f"{name}: route_rows weights against moe8.route per tile", torch.from_numpy(wbits), pw)
    if c.get("shared"):
        ps = torch.cat([u16(ttnn.to_torch(tg)).reshape(32, 1) for _, _, tg in tiles])
        sg = u16(ttnn.to_torch(B["shared"])).reshape(S, 1)
        same(f"{name}: route_rows shared gate against moe8.route per tile", sg, ps)
    ref_kw = {k: v for k, v in cs.route_kw.items() if k not in ("bias", "experts", "shared")}
    ri, rw = moe8.route_reference(cs.logits[:, :E], cs.k, bias=cs.sb, **ref_kw)
    same(f"{name}: route_rows ids against route_reference", torch.from_numpy(ids), ri)
    gw = torch.from_numpy(wts).to(BF)
    ulp = (gw.view(torch.int16).to(torch.int32) - rw.to(BF).view(torch.int16).to(torch.int32)).abs()
    tol = 2.0**-29 * max(1.0, c.get("scale", 1.0))
    bad = int(((ulp > 1) & ((gw.double() - rw).abs() > tol)).sum())
    print(f"{'ok  ' if bad == 0 else 'FAIL'} {name}: route_rows weights within 1 bf16 ulp of route_reference: "
          f"{bad} off")
    assert bad == 0

    # 2. plan against plan_reference
    mg.plan(B)
    units, gidx, coef, inv, dst = mg.plan_reference(ids, wbits.astype(np.uint16), cs.PE, mb)
    du = to_np_u32(B["units"])
    same(f"{name}: plan units (count {len(units)})", torch.tensor(du[: 1 + len(units)].tolist()),
         torch.tensor([len(units)] + [(e << 16) | t0 for e, t0 in units]))
    def t64(a):
        return torch.from_numpy(np.asarray(a).astype(np.int64))

    same(f"{name}: plan gidx", t64(to_np_u32(B["gidx"])), t64(gidx))
    same(f"{name}: plan coef", u16(ttnn.to_torch(B["coef"])), t64(coef))
    same(f"{name}: plan inv", t64(to_np_u32(B["inv"])), t64(inv))
    same(f"{name}: plan dst", u16(ttnn.to_torch(B["dst"])).reshape(S, ks), torch.from_numpy(dst.astype(np.int64)))

    # 3. gather
    xg = mg.gather(tx, B)
    hx = ttnn.to_torch(xg).reshape(-1, H)
    real = inv != 0xFFFFFFFF
    same(f"{name}: gather xg[p] = x[gidx[p]] ({int(real.sum())} rows)", hx[torch.from_numpy(real)],
         cs.x[torch.from_numpy(gidx[real].astype(np.int64))])

    # 4. poison, experts
    nan = torch.full((1, 1, S, q * H), float("nan"))
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(nan, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), B["yt"])
    mg.experts(xg, cs.P, B, act=c["act"])
    yt = ttnn.to_torch(B["yt"]).reshape(S, q * H).float().numpy()
    ok = bool(np.isfinite(yt).all())
    print(f"{'ok  ' if ok else 'FAIL'} {name}: every (row, partial) of yt written after a NaN fill")
    assert ok

    # 5. combine_sum against the device's own yt
    y = mg.combine_sum(B)
    yd = host_y(y, S, H).float().numpy()
    exact = mg.combine_sum_f32(yt, q, H)
    ok1 = mg.combine_ok(yd, yt, q, H)
    rne = torch.from_numpy(exact).to(BF)
    d = (torch.from_numpy(yd).to(BF).view(torch.int16).to(torch.int32) - rne.view(torch.int16).to(torch.int32)).abs()
    lo, _ = mg.bf16_neighbors(exact)
    n_rne = int((torch.from_numpy(yd) == rne.float()).sum())
    n_lo = int((yd == lo).sum())
    print(f"{'ok  ' if ok1 and int(d.max()) <= 1 else 'FAIL'} {name}: combine_sum: every y a bf16 neighbor of the "
          f"float32 sum, at most {int(d.max())} ulp from round to nearest even ({n_rne} of {yd.size} equal to it, "
          f"{n_lo} equal to truncation)")
    assert ok1 and int(d.max()) <= 1

    # 6. against float64, HiFi2 (this run) and HiFi4
    ref = torch.from_numpy(cs.reference(ids, wts))
    y2 = host_y(y, S, H)
    check(f"{name}: y at HiFi2 against float64", y2, ref, rel=REL_HIFI2, pcc=-1.0)
    y4, _ = cs.run(fidelity="hifi4")
    check(f"{name}: y at HiFi4 against float64", host_y(y4, S, H), ref, rel=REL_HIFI4, pcc=PCC)

    # 7. against the R-row path on the same routing (moe8.route's tiles of step 1)
    rows = []
    for t, (ti, tw, _) in enumerate(tiles):
        xt = dev(device, cs.x[32 * t : 32 * t + 32].reshape(1, 1, 32, H), ttnn.bfloat16)
        th = moe8.gate_up_rows(xt, cs.P, ti, tw, ks, 32, act=c["act"])
        rows.append(host_y(moe8.down_rows(th, cs.P, ti, ks, 32), 32, H))
    yr = torch.cat(rows)
    rel = ((y2.double() - yr.double()).norm() / yr.double().norm()).item()
    nd = int((y2.view(torch.int16) != yr.view(torch.int16)).sum())
    print(f"{'ok  ' if rel <= REL_ROWS else 'FAIL'} {name}: y against the R-row path: {100 * rel:.4f} % (bar 0.1 %; "
          f"{nd} of {yr.numel()} words differ)")
    assert rel <= REL_ROWS

    # the moe() default run equals the step-by-step run
    ydef, _ = cs.run()
    base = host_y(ydef, S, H)
    same(f"{name}: moe() against the steps", base, y2)

    # 8. invariances, bit for bit against the default run
    for m in c.get("mbs", (1, 2, 4)):
        if m == mb:
            continue
        try:
            ym, _ = cs.run(mb=m)
        except ValueError as e:
            print(f"skip {name}: mb {m} does not fit L1 ({e})")
            continue
        same(f"{name}: mb {m} against mb {mb}", host_y(ym, S, H), base)
    for label, kw in (("nocs 2", dict(nocs=2)), ("rot off", dict(rot=False)), ("depth 1", dict(depth=1)),
                      ("depth 3", dict(depth=3))):
        yv, _ = cs.run(**kw)
        same(f"{name}: {label} against the default", host_y(yv, S, H), base)
    for rpc in (32, 64):
        if rpc < S:
            yv, _ = cs.run(rows_per_call=rpc)
            same(f"{name}: rows_per_call {rpc} against one call", host_y(yv, S, H), base)
    perm = torch.randperm(S)
    yp, _ = cs.run(x=cs.x[perm], logits=cs.logits[perm])
    same(f"{name}: a permutation of the rows permutes y", host_y(yp, S, H), base[perm])

    # 9. nh 2
    if c.get("nh2"):
        yn, Bn = cs.run(nh=2)
        yn = host_y(yn, S, H)
        # (for information: each slot's two part sums against the slot's whole partial of step 4)
        ytn = ttnn.to_torch(Bn["yt"]).reshape(S, 2 * ks * H).float().numpy().reshape(S, ks, 2, H)
        d = ytn[:, :, 0] + ytn[:, :, 1] - yt.reshape(S, ks, H)
        print(f"info {name}: nh 2's yt holds {2 * ks} partials a row; part 0 + part 1 differs from nh 1's partial in "
              f"{int((d != 0).sum())} of {d.size} float32 values (largest {float(np.abs(d).max()):.3g})")
        check(f"{name}: nh 2 at HiFi2 against float64", yn, ref, rel=REL_HIFI2, pcc=-1.0)
        rel = ((yn.double() - base.double()).norm() / base.double().norm()).item()
        nd = int((yn.view(torch.int16) != base.view(torch.int16)).sum())
        print(f"{'ok  ' if rel <= REL_ROWS else 'FAIL'} {name}: nh 2 against nh 1: {100 * rel:.4f} % (bar 0.1 %; "
              f"{nd} of {yn.numel()} words differ)")
        assert rel <= REL_ROWS
        yn4, _ = cs.run(nh=2, fidelity="hifi4")
        check(f"{name}: nh 2 at HiFi4 against float64", host_y(yn4, S, H), ref, rel=REL_HIFI4, pcc=PCC)

    # 10. S = 100
    if c.get("partial"):
        g = torch.Generator().manual_seed(c["seed"] + 100)
        x100, l100 = torch.randn(100, H, generator=g).to(BF), torch.randn(100, cs.W, generator=g)
        x128 = torch.cat([x100, torch.randn(28, H, generator=g).to(BF)])
        l128 = torch.cat([l100, torch.randn(28, cs.W, generator=g)])
        y100, _ = cs.run(x=x100, logits=l100)
        y128, _ = cs.run(x=x128, logits=l128)
        assert tuple(y100.shape)[-2:] == (100, H), y100.shape
        same(f"{name}: moe() with S = 100 against 100 rows of a 128-row call", host_y(y100, 100, H),
             host_y(y128, 128, H)[:100])

    # the down bias
    if c.get("down_bias"):
        bd = torch.randn(cs.PE, H) * 0.1
        tb = dev(device, bd.reshape(1, 1, cs.PE, H), ttnn.bfloat16)
        yd2, Bd = cs.run()  # (B's ids and weights: this run's, the default routing)
        same(f"{name}: the default run again", host_y(yd2, S, H), base)
        yb = mg.add_down_bias(yd2, Bd, tb, cs.k)
        term = host_y(yb, S, H).double() - base.double()
        bref = mg.down_bias_reference(ids, wts, bd.to(BF).double().numpy(), cs.k)
        check(f"{name}: add_down_bias's term against float64", term, torch.from_numpy(bref), rel=0.01, pcc=-1.0)


def test_small(device):
    run_case(device, "small")


def test_gpt_oss_like(device):
    run_case(device, "gpt-oss-20b-like")


def test_qwen36_like(device):
    run_case(device, "Qwen3.6-35B-A3B-like")


def test_gemma4_like(device):
    run_case(device, "Gemma 4 26B-A4B-like")


def test_group_limited(device):
    run_case(device, "group-limited")


def test_skew(device):
    run_case(device, "skew")


def test_trace(device):
    """The whole chain captured in a trace and replayed, bit for bit with the eager run (fast dispatch only)."""
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        print("SKIP trace: capture and replay need fast dispatch (slow dispatch here, as on ttsim)")
        return
    c = CASES["small"]
    cs = Case(device, "small", c)
    S, H = c["S"], c["H"]
    tx, tl = cs.inputs()
    y0, _ = mg.moe(tx, cs.P, tl, cs.k, act=c["act"], route_kw=cs.route_kw)
    tid = ttnn.begin_trace_capture(device, cq_id=0)
    yt, _ = mg.moe(tx, cs.P, tl, cs.k, act=c["act"], route_kw=cs.route_kw)
    ttnn.end_trace_capture(device, tid, cq_id=0)
    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
    same("trace: the replayed chain against the eager run", host_y(yt, S, H), host_y(y0, S, H))
    ttnn.release_trace(device, tid)


if __name__ == "__main__":
    sys.exit(main(globals()))
