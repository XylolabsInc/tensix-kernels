# SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the verify step's fast data-movement path (gdn_verify.py, fast=) against the existing path, bit for bit.

  python check_fast.py [small] [qwen-32] [qwen-48] [--rows 1,2,3,4] [--rows-large 1,4] [--big]

Run on ttsim or a device. For every eligible combination of rows (--rows for the small shape, --rows-large for the
model shapes), state dtype (bf16, float32), the conv folded in or not (with and without its bias, with and without a
window at R > 1), the gated norm with clip=1e4 or no norm and x and gate in bf16 or float32 (bf16 with the fold), at
B = 1 (with --big, also one combination a row count at the largest B that still gives one group a core on the
device's grid: float32 state, the gated norm, the fold with its bias and a window), the fast path and the existing
path run on the same inputs and o, the state, every slot, the conv state and the window are compared as integers
("vs the existing path": any differing word fails). Then: the state ring at 2 heads; the poison switch (the regions
the fast path leaves unzeroed filled with NaN: the outputs must not change; the control, the item slots' rows 1..31
too: they must change); o and the final state against a
float64 reference (relative L2 error <= 2 %, PCC >= 0.9999); the fallback when the circular buffers cannot fit (the
existing path, counted, the same bits; fast=True raises); a trace (needs fast dispatch: SKIP on ttsim); and the
refusals with fast=True (5 rows, the SSM mode, the KDA mode, heads_on_core * R > 32, head_batch), each a ValueError
before any device work. Inputs: q, k, v, a, b ~ N(0, 1), dt_bias ~ U(0, 1), a_neg = -exp(A_log) with A_log ~ U(-1, 1),
states ~ N(0, 0.1), seeded.
"""

import argparse
import os
import sys
import time
from pathlib import Path

if not os.environ.get("TT_VISIBLE_DEVICES") and os.environ.get("TENSIX_DEVICE_ID"):
    os.environ["TT_VISIBLE_DEVICES"] = os.environ["TENSIX_DEVICE_ID"]

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gdn_scan
import gdn_verify

# name: (H, HV, K = V); C = 2 H K + HV V conv channels
CASES = {"qwen-32": (16, 32, 128), "qwen-48": (16, 48, 128), "small": (2, 4, 64)}
DT = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32}
TT = {"bf16": torch.bfloat16, "fp32": torch.float32}
_state = {"bad": 0, "seen": 0}


def dev(t, dtype, device):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def words(t):
    """A device tensor's words as integers (bf16: int16, float32: int32)."""
    h = ttnn.to_torch(t)
    return h.view(torch.int16) if h.dtype == torch.bfloat16 else h.float().view(torch.int32)


def same_words(what, wa, wb):
    """Two host word tensors word for word."""
    n = int((wa != wb).sum()) if wa.shape == wb.shape else -1
    _state["seen"] += 1
    if n:
        _state["bad"] += 1
    print(
        f"  {what} fast vs the existing path: {'bit-identical' if n == 0 else f'DIFFERENT ({n} words)'}",
        flush=True,
    )


def same(what, a, b):
    """Two device tensors word for word."""
    same_words(what, words(a), words(b))


class Inputs:
    """One call's host inputs (seeded)."""

    def __init__(self, name, B, R, sdt, fold, bias, gnorm, xdt, win, seed):
        H, HV, K = CASES[name]
        V = K
        g = torch.Generator().manual_seed(seed)
        self.H, self.HV, self.K, self.V, self.B, self.R = H, HV, K, V, B, R
        self.sdt, self.fold, self.gnorm, self.xdt = sdt, fold, gnorm, xdt
        C = 2 * H * K + HV * V
        self.C = C
        self.x = torch.randn(B, R, C, generator=g).to(
            TT[xdt]
        )  # q | k | v (fold: the fused projection output)
        width = -(-(2 * HV + 32) // 32) * 32
        ab = torch.zeros(B, R, width)
        ab[..., 32 : 32 + HV] = torch.randn(B, R, HV, generator=g)
        ab[..., 32 + HV : 32 + 2 * HV] = torch.randn(B, R, HV, generator=g)
        self.ab = ab.to(TT[xdt])
        self.a_neg = (-(torch.rand(HV, generator=g) * 2 - 1).exp()).tolist()
        self.dt = torch.rand(HV, generator=g).tolist()
        self.s0 = (torch.randn(B, HV, K, V, generator=g) * 0.1).to(TT[sdt])
        self.gate = (torch.randn(B, R, HV * V, generator=g)).to(TT[xdt]) if gnorm else None
        self.w = (1 + 0.1 * torch.randn(V, generator=g)).to(torch.bfloat16) if gnorm else None
        if fold:
            self.cs = torch.randn(B, 3, C, generator=g).to(torch.bfloat16)
            self.taps = [(torch.randn(C, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)]
            self.bias = (torch.randn(C, generator=g) * 0.1).to(torch.bfloat16) if bias else None
            self.win = win

    def device(self, device):
        """Fresh device tensors: (args, keywords, the tensors compared afterwards)."""
        H, HV, K = self.H, self.HV, self.K
        x = dev(self.x, DT[self.xdt], device)
        ab = dev(self.ab, DT[self.xdt], device)
        state = dev(self.s0, DT[self.sdt], device)
        slots = [dev(torch.zeros_like(self.s0), DT[self.sdt], device) for _ in range(self.R - 1)]
        kw = dict(
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=K,
            cols=(0, H * K // 32, 2 * H * K // 32),
            a_col=32,
            b_col=32 + HV,
            raw_gates=(self.a_neg, self.dt),
            out_dtype=ttnn.float32,
        )
        keep = {"state": state, **{f"slot {r}": s for r, s in enumerate(slots)}}
        if self.gnorm:
            kw.update(
                gate=dev(self.gate, DT[self.xdt], device),
                norm_weight=dev(self.w.reshape(1, 1, -1), ttnn.bfloat16, device),
                norm_eps=1e-6,
                clip=1e4,
            )
        if self.fold:
            cs = dev(self.cs, ttnn.bfloat16, device)
            if not hasattr(
                self, "_taps"
            ):  # one taps tensor per input set: the packed taps are cached by it
                self._taps = [dev(t.reshape(1, 1, -1), ttnn.bfloat16, device) for t in self.taps]
                self._bias = (
                    dev(self.bias.reshape(1, 1, -1), ttnn.bfloat16, device)
                    if self.bias is not None
                    else None
                )
            win = (
                dev(torch.zeros(self.B, 3 + self.R, self.C), ttnn.bfloat16, device)
                if self.win
                else None
            )
            kw["conv"] = (cs, self._taps, self._bias, win)
            keep["conv state"] = cs
            if win is not None:
                keep["window"] = win
        return (x, ab, ab, state, slots), kw, keep


def both(device, inp, tag, **fast_kw):
    """The existing path and the fast path on the same inputs; every compared tensor word for word."""
    args0, kw0, keep0 = inp.device(device)
    o0 = gdn_verify.gated_delta_verify(*args0, **kw0, fast=False)
    args1, kw1, keep1 = inp.device(device)
    calls = gdn_verify.fast_calls
    o1 = gdn_verify.gated_delta_verify(*args1, **kw1, fast=True, **fast_kw)
    assert gdn_verify.fast_calls == calls + 1, "the fast path was not taken"
    print(f"[{tag}]", flush=True)
    same("o", o0, o1)
    for k in keep0:
        same(k, keep0[k], keep1[k])
    return o1, keep1


def fp64(inp):
    """o [B, R, HV, V] and the final state by section 5's recurrence (the conv first when it is folded in)."""
    H, HV, K, V, B, R = inp.H, inp.HV, inp.K, inp.V, inp.B, inp.R
    G = HV // H
    x = inp.x.double()
    if inp.fold:
        taps = torch.stack([t.double() for t in inp.taps])  # [4, C]
        win = torch.cat([inp.cs.double(), x], 1)  # [B, 3 + R, C]
        ys = []
        for t in range(R):
            y = (win[:, t : t + 4] * taps).sum(1) + (0 if inp.bias is None else inp.bias.double())
            ys.append(y * torch.sigmoid(y))
        x = torch.stack(ys, 1)
    q = x[..., : H * K].reshape(B, R, H, K)
    k = x[..., H * K : 2 * H * K].reshape(B, R, H, K)
    v = x[..., 2 * H * K :].reshape(B, R, HV, V)
    a = inp.ab.double()[..., 32 : 32 + HV]
    b = inp.ab.double()[..., 32 + HV : 32 + 2 * HV]
    a_neg, dt = torch.tensor(inp.a_neg).double(), torch.tensor(inp.dt).double()
    S = inp.s0.double().clone()
    outs = []
    for r in range(R):
        qn = q[:, r] / q[:, r].norm(dim=-1, keepdim=True) * K**-0.5
        kn = k[:, r] / k[:, r].norm(dim=-1, keepdim=True)
        o = torch.empty(B, HV, V, dtype=torch.float64)
        for hv in range(HV):
            h = hv // G
            gg = a_neg[hv] * torch.nn.functional.softplus(a[:, r, hv] + dt[hv])
            beta = torch.sigmoid(b[:, r, hv])
            S[:, hv] *= gg.exp()[:, None, None]
            delta = beta[:, None] * (v[:, r, hv] - torch.einsum("bk,bkv->bv", kn[:, h], S[:, hv]))
            S[:, hv] += kn[:, h, :, None] * delta[:, None, :]
            o[:, hv] = torch.einsum("bk,bkv->bv", qn[:, h], S[:, hv])
        if inp.gnorm:
            gt = inp.gate.double()[:, r].reshape(B, HV, V)
            o = (
                o
                / torch.sqrt((o * o).mean(-1, keepdim=True) + 1e-6)
                * inp.w.double()
                * (gt * torch.sigmoid(gt))
            )
            o = o.clamp(-1e4, 1e4)
        outs.append(o)
    return torch.stack(outs, 1), S


def big_b(device, name, R, fold):
    """The largest B that still gives one group a core (fast_takes) on this device's grid."""
    H, HV, K = CASES[name]
    g = device.compute_with_storage_grid_size()
    B = max(1, (g.x * g.y * (32 // R)) // HV)
    while (
        B > 1 and not gdn_verify.fast_takes(device, B, R, H, HV, K, K, ttnn.float32, "gdn", fold)[0]
    ):
        B -= 1
    return B


def combos(device, name, rows, big):
    for R in rows:
        for sdt in ("bf16", "fp32"):
            for fold in (False, True):
                for gnorm in (True, False):
                    for xdt in ("bf16",) if fold else ("bf16", "fp32"):
                        for bias in (True, False) if fold else (False,):
                            for win in (False, True) if (fold and R > 1) else (False,):
                                yield R, sdt, fold, bias, gnorm, xdt, win, 1
        if big:
            B = big_b(device, name, R, True)
            if B > 1:
                yield R, "fp32", True, True, True, "bf16", R > 1, B


def run_case(device, name, rows, big):
    n = 0
    for R, sdt, fold, bias, gnorm, xdt, win, B in combos(device, name, rows, big):
        tag = (
            f"{name} R={R} state {sdt} x {xdt} B={B}{' gnorm+clip' if gnorm else ''}"
            f"{' fold' + (' bias' if bias else '') + (' window' if win else '') if fold else ''}"
        )
        inp = Inputs(name, B, R, sdt, fold, bias, gnorm, xdt, win, seed=1000 + n)
        o, keep = both(device, inp, tag)
        if B == 1 and R in (1, 4) and xdt == "bf16" and (not fold or bias):
            ref_o, ref_s = fp64(inp)
            got = ttnn.to_torch(o).double()[:, :R].reshape(ref_o.shape)
            print("  " + gdn_scan.compare("o vs float64", ref_o, got)[0], flush=True)
            print(
                "  "
                + gdn_scan.compare(
                    "final state vs float64", ref_s, ttnn.to_torch(keep["state"]).double()
                )[0]
            )
        n += 1
    print(f"[{name}] {n} combinations", flush=True)


def extras(device, name):
    """The state ring at 2, the poison switch and its control, the fallback, the trace."""
    R = 4
    for fold in (False, True):
        inp = Inputs(name, 1, R, "fp32", fold, True, True, "bf16", fold, seed=77)
        both(device, inp, f"{name} R={R} state_ring 2{' fold' if fold else ''}", state_ring=2)
        gdn_verify.FAST_POISON = 1
        try:
            both(
                device,
                inp,
                f"{name} R={R} poisoned (unzeroed regions NaN){' fold' if fold else ''}",
            )
        finally:
            gdn_verify.FAST_POISON = 0
        gdn_verify.FAST_POISON = 2
        try:  # the control: the item slots' rows 1..31 NaN too, which the outer product reads
            args0, kw0, _ = inp.device(device)
            o0 = gdn_verify.gated_delta_verify(*args0, **kw0, fast=False)
            args1, kw1, _ = inp.device(device)
            o1 = gdn_verify.gated_delta_verify(*args1, **kw1, fast=True)
            differs = bool((words(o0) != words(o1)).any())
        finally:
            gdn_verify.FAST_POISON = 0
        _state["seen"] += 1
        _state["bad"] += 0 if differs else 1
        print(
            f"  the control (item slots poisoned) changes o: {'yes' if differs else 'NO (FAIL)'}",
            flush=True,
        )
    # the fallback: no L1 left for the fast path
    inp = Inputs(name, 1, 2, "bf16", False, False, True, "bf16", False, seed=78)
    keep = gdn_verify.FAST_MARGIN
    gdn_verify.FAST_MARGIN = 1 << 40
    try:
        args0, kw0, keep0 = inp.device(device)
        o0 = gdn_verify.gated_delta_verify(*args0, **kw0, fast=False)
        args1, kw1, keep1 = inp.device(device)
        calls, falls = gdn_verify.fast_calls, gdn_verify.fast_fallbacks
        o1 = gdn_verify.gated_delta_verify(*args1, **kw1)
        ok = gdn_verify.fast_calls == calls and gdn_verify.fast_fallbacks == falls + 1
        _state["seen"] += 1
        _state["bad"] += 0 if ok else 1
        print(
            f"[{name} fallback] the existing path taken and counted: {'yes' if ok else 'NO (FAIL)'}",
            flush=True,
        )
        same("o (fallback)", o0, o1)
        same("state (fallback)", keep0["state"], keep1["state"])
        refused(
            "fallback with fast=True",
            lambda: gdn_verify.gated_delta_verify(*args1, **kw1, fast=True),
        )
    finally:
        gdn_verify.FAST_MARGIN = keep
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        print(f"SKIP {name} trace: slow dispatch (ttsim); no result claimed", flush=True)
    else:
        trace(device, name)


def trace(device, name):
    """One eager call, a captured step replayed three times on fresh inputs written into the same buffers, each
    against an eager call on the same inputs."""
    inp = Inputs(name, 1, 1, "fp32", False, False, True, "bf16", False, seed=79)
    # Run eager references and stage host inputs before capture so no device buffers are allocated while
    # the trace is active.
    replays = []
    for i in range(3):
        fresh = Inputs(name, 1, 1, "fp32", False, False, True, "bf16", False, seed=80 + i)
        fresh.a_neg, fresh.dt, fresh.w = inp.a_neg, inp.dt, inp.w
        fa, fkw, fkeep = fresh.device(device)
        eo = gdn_verify.gated_delta_verify(*fa, **fkw, fast=True)
        replays.append(
            (
                ttnn.from_torch(fresh.x.contiguous(), dtype=DT[fresh.xdt], layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(fresh.ab.contiguous(), dtype=DT[fresh.xdt], layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(fresh.s0.contiguous(), dtype=DT[fresh.sdt], layout=ttnn.TILE_LAYOUT),
                ttnn.from_torch(fresh.gate.contiguous(), dtype=DT[fresh.xdt], layout=ttnn.TILE_LAYOUT),
                words(eo),
                words(fkeep["state"]),
            )
        )
        del fa, fkw, fkeep, eo
    args, kw, keep = inp.device(device)
    gdn_verify.gated_delta_verify(*args, **kw, fast=True)
    try:
        tid = ttnn.begin_trace_capture(device, cq_id=0)
    except RuntimeError as e:
        print(f"SKIP {name} trace: {e}; no result claimed", flush=True)
        return
    try:
        o = gdn_verify.gated_delta_verify(*args, **kw, fast=True)
    finally:
        ttnn.end_trace_capture(device, tid, cq_id=0)
    try:
        for i, (hx, hab, hs, hgate, ref_o, ref_s) in enumerate(replays):
            for src, dst in (
                (hx, args[0]),
                (hab, args[1]),
                (hs, args[3]),
                (hgate, kw["gate"]),
            ):
                ttnn.copy_host_to_device_tensor(src, dst)
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            same_words(f"trace replay {i} o", ref_o, words(o))
            same_words(f"trace replay {i} state", ref_s, words(args[3]))
    finally:
        ttnn.release_trace(device, tid)


def refused(what, fn):
    _state["seen"] += 1
    try:
        fn()
    except ValueError as e:
        print(f"  refused: {what}: ValueError ({e})", flush=True)
        return
    _state["bad"] += 1
    print(f"  refused: {what}: NO ValueError (FAIL)", flush=True)


def refusals(device):
    print("[refusals with fast=True]", flush=True)
    inp = Inputs("small", 1, 4, "fp32", False, False, False, "bf16", False, seed=90)
    args, kw, _ = inp.device(device)
    inp5 = Inputs("small", 1, 5, "fp32", False, False, False, "bf16", False, seed=91)
    a5, k5, _ = inp5.device(device)
    refused("R = 5", lambda: gdn_verify.gated_delta_verify(*a5, **k5, fast=True))
    refused(
        "the SSM mode",
        lambda: gdn_verify.gated_delta_verify(*args, **kw, fast=True, ssm_d=[1.0] * inp.HV),
    )
    refused(
        "the KDA mode",
        lambda: gdn_verify.gated_delta_verify(
            *args,
            **kw,
            fast=True,
            kda=dict(f_col=0, dt_bias=[0.0] * (inp.HV * inp.K), a=[1.0] * inp.HV),
        ),
    )
    g = device.compute_with_storage_grid_size()
    B = (g.x * g.y * 8) // inp.HV + 1  # more than 8 heads on a core at R = 4
    big = Inputs("small", B, 4, "fp32", False, False, False, "bf16", False, seed=92)
    ab, kb, _ = big.device(device)
    refused(
        f"heads_on_core * R > 32 (B = {B})",
        lambda: gdn_verify.gated_delta_verify(*ab, **kb, fast=True),
    )
    refused(
        "head_batch=True",
        lambda: gdn_verify.gated_delta_verify(*args, **kw, fast=True, head_batch=True),
    )
    refused(
        "state_ring 3", lambda: gdn_verify.gated_delta_verify(*args, **kw, fast=True, state_ring=3)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*", choices=list(CASES))
    ap.add_argument("--rows", default="1,2,3,4", help="row counts of the small shape")
    ap.add_argument("--rows-large", default="1,4", help="row counts of the model shapes")
    ap.add_argument(
        "--big", action="store_true", help="also the largest B for one combination a row count"
    )
    a = ap.parse_args()
    a.cases = a.cases or list(CASES)
    rows = [int(v) for v in a.rows.split(",") if v]
    rows_large = [int(v) for v in a.rows_large.split(",") if v]
    device = ttnn.open_device(device_id=0)
    print(f"device open {time.strftime('%F %T %Z')}", flush=True)
    try:
        for name in a.cases:
            run_case(device, name, rows if name == "small" else rows_large, a.big)
            extras(device, name)
        refusals(device)
    finally:
        ttnn.close_device(device)
        print(f"device closed {time.strftime('%F %T %Z')}", flush=True)


if __name__ == "__main__":
    import _verdict

    _verdict.watch()
    main()
    code = _verdict.finish("check_fast")
    bad = _state["bad"]
    print(f"check_fast: {_state['seen']} exact comparisons and checks, {bad} failed")
    sys.exit(code or (1 if bad else 0))
