# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Correctness of attention_prep and gated_join (attention/prep.py) on a Tensix device or ttsim.

  python -s attention/tests/test_attention.py [test names]     # or, with pytest: pytest -s attention/tests

References are float64 (prep_ref and join_ref below), computed from the same bf16 input values. Bars, per output
tensor over its valid region: relative L2 error at most 0.5 % and PCC at least 0.9999 (q, k, a normed v, the gated
join). Bit for bit, compared as integers (signed zeros distinct): the pure copies (v without its norm, the gate copy,
q and k with neither norm nor rotation, the join without a gate) against the input words; every padding row (+0); T
rows in one call against T one-row calls; a non-default work split against the default; two calls of the same
inputs; the source in DRAM against the source in L1; the "interleaved" gate layout against "blocked"; the cache rows
against the k and v the same call returns without the cache, with every other cache word unchanged. A trace capture
needs fast dispatch: on ttsim (slow dispatch) the trace check prints SKIP and claims nothing. Every case runs T = 1, 2
and 4; inputs are seeded with torch.manual_seed(case index).
"""

import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from attention import prep  # noqa: E402
from common.testing import check, main, raises, same  # noqa: E402

REL, PCC = 0.005, 0.9999
POSITIONS = (131071, 4095, 1, 0)  # token t's position (T rows take the first T)


# The host reference (float64) ---------------------------------------------------------------------------------------


def bf16(a):
    """Round to nearest even bfloat16, returned as float64 (finite inputs)."""
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return u.view(np.float32).astype(np.float64)


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x) + eps) * w


def rope(y, c, s, R):
    out = y.copy()
    if R:
        h = R // 2
        a, b = y[:h], y[h:R]
        out[:h] = a * c[:h] - b * s[:h]
        out[h:R] = b * c[h:R] + a * s[h:R]
    return out


def bases(gate, H, G, D):
    gq = 2 if gate != "none" else 1
    qb, kb = 0, gq * H * D
    return qb, kb, kb + G * D


def prep_ref(rows, cos, sin, wq, wk, *, H, G, D, R, gate, q_norm, k_norm, v_norm, kv_from_k, eps):
    """rows: T float64 token rows (a split source concatenated q_or_qg | k | v); cos, sin (T, R); wq, wk (D,) or 1."""
    qb, kb, vb = bases(gate, H, G, D)
    T = len(rows)
    q = np.zeros((T, H, D))
    k = np.zeros((T, G, D))
    v = np.zeros((T, G, D))
    g = np.zeros((T, H * D))
    for t, x in enumerate(rows):
        for h in range(H):
            qs = qb + (2 * h * D if gate == "interleaved" else h * D)
            gs = qb + ((2 * h + 1) * D if gate == "interleaved" else H * D + h * D)
            qh = x[qs : qs + D]
            qh = rms(qh, wq, eps) if q_norm else qh
            q[t, h] = rope(qh, cos[t], sin[t], R)
            if gate != "none":
                g[t, h * D : (h + 1) * D] = x[gs : gs + D]
        for j in range(G):
            kr = x[kb + j * D : kb + (j + 1) * D]
            vr = kr if kv_from_k else x[vb + j * D : vb + (j + 1) * D]
            kn = rms(kr, wk, eps) if k_norm else kr
            k[t, j] = rope(kn, cos[t], sin[t], R)
            v[t, j] = rms(vr, 1.0, eps) if v_norm else vr
    return q, k, v, (g if gate != "none" else None)


def join_ref(o, g, *, H, D, mode, offset):
    """o (T, H, D); g (T, Wg) or None. Returns (T, H * D)."""
    T = o.shape[0]
    y = o.reshape(T, H * D).copy()
    if mode == "vector":
        y *= 1 / (1 + np.exp(-g[:, 32 * offset : 32 * offset + H * D]))
    elif mode == "scalar":
        s = 1 / (1 + np.exp(-g[:, 32 * offset : 32 * offset + H]))
        y *= np.repeat(s, D, axis=1)
    return y


# RoPE tables (host) -------------------------------------------------------------------------------------------------


def _llama3(inv, factor=8.0, low=1.0, high=4.0, orig=8192):
    """Llama-3.1's rope scaling of the inverse frequencies (its config's rope_scaling)."""
    wl = 2 * math.pi / inv
    smooth = (orig / wl - low) / (high - low)
    scaled = (1 - smooth) * inv / factor + smooth * inv
    return np.where(wl < orig / high, inv, np.where(wl > orig / low, inv / factor, scaled))


def _yarn(inv, R, base, factor=32.0, fast=32.0, slow=1.0, orig=4096):
    """gpt-oss's YaRN scaling (its config's rope_scaling): blended inverse frequencies and the attention factor."""

    def corr(n):
        return R * math.log(orig / (n * 2 * math.pi)) / (2 * math.log(base))

    lo, hi = max(math.floor(corr(fast)), 0), min(math.ceil(corr(slow)), R - 1)
    hi = hi + 0.001 if lo == hi else hi
    ramp = np.clip((np.arange(R // 2) - lo) / (hi - lo), 0, 1)
    extra = 1 - ramp
    return inv / factor * (1 - extra) + inv * extra, 0.1 * math.log(factor) + 1


def tables(R, base, positions, kind="plain"):
    """(cos, sin) of shape (T, R) for the rotate-half form, bf16 values. kind: "plain", "llama3", "yarn", "partial"
    (a quarter of the pairs rotated, c = 1 and s = 0 on the rest) or "blocks" (c = 1, s = 0 on every other block of 32
    pairs)."""
    half = R // 2
    inv = base ** (-np.arange(half) * 2.0 / R)
    scale = 1.0
    if kind == "llama3":
        inv = _llama3(inv)
    elif kind == "yarn":
        inv, scale = _yarn(inv, R, base)
    ang = np.outer(np.asarray(positions, np.float64), inv)
    c, s = np.cos(ang) * scale, np.sin(ang) * scale
    if kind == "partial":
        c[:, half // 4 :], s[:, half // 4 :] = 1.0, 0.0
    elif kind == "blocks":
        for b in range(1, half // 32, 2):
            c[:, 32 * b : 32 * (b + 1)], s[:, 32 * b : 32 * (b + 1)] = 1.0, 0.0
    return bf16(np.concatenate([c, c], 1)), bf16(np.concatenate([s, s], 1))


# The cases (public model configurations) ----------------------------------------------------------------------------

CASES = {
    "qwen3_8b": dict(H=32, G=8, D=128, R=128, base=1e6),
    "qwen35_9b": dict(H=16, G=4, D=256, R=64, base=1e7, gate="interleaved", split=True),
    "qwen36_35b_a3b": dict(H=16, G=2, D=256, R=64, base=1e7, gate="interleaved", blocked=True),
    "qwen38_27b": dict(H=24, G=4, D=256, R=64, base=1e7, gate="interleaved"),
    "gemma4_31b_sliding": dict(H=32, G=16, D=256, R=256, base=1e4, v_norm=True),
    "gemma4_31b_full": dict(H=32, G=4, D=512, R=512, base=1e6, kv_from_k=True, v_norm=True, table="partial"),
    "gemma4_e2b_shared": dict(H=8, G=0, D=256, R=256, base=1e4),
    "llama31_8b": dict(H=32, G=8, D=128, R=128, base=5e5, norms=False, table="llama3"),
    "gpt_oss_20b": dict(H=64, G=8, D=64, R=64, base=150000.0, norms=False, table="yarn"),
    "copy": dict(H=32, G=8, D=128, R=0, base=1e4, norms=False),
}


def cfg(name):
    c = dict(gate="none", split=False, blocked=False, kv_from_k=False, v_norm=False, norms=True, table="plain")
    c.update(CASES[name])
    return c


class Inputs:
    """A case's host inputs for T rows (bf16 values as float64 numpy, and the same as torch bf16)."""

    def __init__(self, name, T, table=None):
        c = cfg(name)
        self.c, self.T = c, T
        H, G, D, R = c["H"], c["G"], c["D"], c["R"]
        torch.manual_seed(list(CASES).index(name))
        gq = 2 if c["gate"] != "none" else 1
        W = gq * H * D + 2 * G * D
        x = torch.randn(4, W)
        scale = torch.tensor([1e-2, 1.0, 30.0])[torch.randint(0, 3, (W // D,))]
        x = (x * scale.repeat_interleave(D)).to(torch.bfloat16)[:T]
        self.x = x  # [T, W] bf16
        self.rows = [x[t].double().numpy() for t in range(T)]
        self.wq = (1 + 0.1 * torch.randn(D)).to(torch.bfloat16) if c["norms"] else None
        self.wk = (1 + 0.1 * torch.randn(D)).to(torch.bfloat16) if c["norms"] else None
        if R:
            self.cos, self.sin = tables(R, c["base"], POSITIONS[:T], table or c["table"])
        else:
            self.cos = self.sin = np.zeros((T, 0))
        self.split = (gq * H * D, gq * H * D + G * D)

    def ref(self, eps=1e-6):
        c = self.c
        return prep_ref(
            self.rows,
            self.cos,
            self.sin,
            self.wq.double().numpy() if self.wq is not None else 1.0,
            self.wk.double().numpy() if self.wk is not None else 1.0,
            H=c["H"],
            G=c["G"],
            D=c["D"],
            R=c["R"],
            gate=c["gate"],
            q_norm=c["norms"],
            k_norm=c["norms"],
            v_norm=c["v_norm"],
            kv_from_k=c["kv_from_k"],
            eps=eps,
        )


def dev(device, t, mc=ttnn.DRAM_MEMORY_CONFIG):
    """A [.., rows, W] torch tensor as a bf16 TILE device tensor [1, 1, rows, W]."""
    t = torch.as_tensor(t)
    return ttnn.from_torch(
        t.to(torch.bfloat16).reshape(1, 1, t.shape[-2], t.shape[-1]),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )


def run(device, inp, mc=ttnn.L1_MEMORY_CONFIG, x=None, gate=None, **split):
    """attention_prep on inp's rows (x: other rows of the same width; gate: another layout)."""
    return call(inp, upload(device, inp, mc, x), gate, **split)


def upload(device, inp, mc=ttnn.L1_MEMORY_CONFIG, x=None):
    """attention_prep's device inputs for inp's rows: (src, cos, sin, wq, wk)."""
    c = inp.c
    x = inp.x if x is None else x
    if c["split"]:
        a, b = inp.split
        src = (dev(device, x[:, :a], mc), dev(device, x[:, a:b], mc), dev(device, x[:, b:], mc))
    else:
        src = dev(device, x, mc)
    R = c["R"]
    T = x.shape[0]
    cos = dev(device, torch.tensor(inp.cos[:T])) if R else None
    sin = dev(device, torch.tensor(inp.sin[:T])) if R else None
    wq = dev(device, inp.wq.reshape(1, -1)) if inp.wq is not None else None
    wk = dev(device, inp.wk.reshape(1, -1)) if inp.wk is not None else None
    return src, cos, sin, wq, wk


def call(inp, args, gate=None, **split):
    """attention_prep on device inputs from upload(): no host-to-device write, so a trace can capture it."""
    c = inp.c
    src, cos, sin, wq, wk = args
    return prep.attention_prep(
        src,
        cos,
        sin,
        wq,
        wk,
        heads=c["H"],
        kv_heads=c["G"],
        head_dim=c["D"],
        rotary_dim=c["R"],
        gate=gate or c["gate"],
        q_norm=c["norms"],
        k_norm=c["norms"],
        v_norm=c["v_norm"],
        kv_from_k=c["kv_from_k"],
        **split,
    )

def padded(t):
    """A device tensor's host copy with its tile padding."""
    return ttnn.from_device(t).to_torch_with_padded_shape()


def words(t):
    return t.contiguous().view(torch.int16)


def same_words(name, a, b):
    same(name, words(a), words(b))


def pad_zero(name, t, rows):
    """Rows `rows` (a slice of dim -2) of every padded tile row are +0."""
    p = words(padded(t))[..., rows, :]
    same(name + " padding +0", p, torch.zeros_like(p))


def results(outs):
    return [None if t is None else padded(t) for t in outs]


def compare_outs(name, a, b):
    for what, x, y in zip(("q", "k", "v", "gate"), a, b):
        if x is not None:
            same_words(f"{name} {what}", x, y)


def check_prep(name, inp, outs):
    """attention_prep's outputs against prep_ref: tolerance, copies and padding bit for bit."""
    c, T = inp.c, inp.T
    H, G = c["H"], c["G"]
    q, k, v, g = outs
    rq, rk, rv, rg = inp.ref()
    tag = f"{name} T={T}"
    roped = c["R"] > 0

    def cmp(what, t, ref, copy):
        got = ttnn.to_torch(t).float()[0, :T]
        if copy:
            same_words(f"{tag} {what} copy", got.to(torch.bfloat16), torch.tensor(bf16(ref)).to(torch.bfloat16))
        else:
            check(f"{tag} {what}", got.double(), torch.tensor(ref), rel=REL, pcc=PCC)

    cmp("q", q, rq, not c["norms"] and not roped)
    pad_zero(f"{tag} q", q, slice(H, None))
    if G:
        cmp("k", k, rk, not c["norms"] and not roped)
        cmp("v", v, rv, not c["v_norm"])
        pad_zero(f"{tag} k", k, slice(G, None))
        pad_zero(f"{tag} v", v, slice(G, None))
    if rg is not None:
        got = ttnn.to_torch(g)[0, 0, :T]
        same_words(f"{tag} gate copy", got, torch.tensor(bf16(rg)).to(torch.bfloat16))
        pad_zero(f"{tag} gate", g, slice(T, None))


def trace_check(device, tag, fn, want):
    """fn() three times from a trace against want (padded host copies), or SKIP without fast dispatch. fn must
    not write to the device (a trace cannot capture a host-to-device write); the capture always ends."""
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE"):
        print(f"SKIP {tag} trace: slow dispatch (ttsim); no result claimed", flush=True)
        return
    try:
        tid = ttnn.begin_trace_capture(device, cq_id=0)
    except RuntimeError as e:
        print(f"SKIP {tag} trace: {e}; no result claimed", flush=True)
        return
    try:
        outs = fn()
    finally:
        ttnn.end_trace_capture(device, tid, cq_id=0)
    try:
        for i in range(3):
            ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
            compare_outs(f"{tag} trace replay {i}", results(outs), want)
    finally:
        ttnn.release_trace(device, tid)


def case(device, name):
    c = cfg(name)
    for T in (1, 2, 4):
        inp = Inputs(name, T)
        tag = f"{name} T={T}"
        outs = run(device, inp)
        check_prep(name, inp, outs)
        base = results(outs)
        # 2: a non-default split (more head groups; a column split of 2 where the units allow it)
        units = prep._units(c["D"] // 32, c["R"] // 32)
        split = dict(heads_per_core=8, col_split=2 if units >= 2 else 1, gate_cores=3)
        compare_outs(f"{tag} split {split}", results(run(device, inp, **split)), base)
        # 4: a second eager call, then a trace
        compare_outs(f"{tag} second call", results(run(device, inp)), base)
        args = upload(device, inp)  # written before the capture
        trace_check(device, tag, lambda inp=inp, args=args: call(inp, args), base)
        # 5: the source in DRAM
        compare_outs(f"{tag} DRAM source", results(run(device, inp, mc=ttnn.DRAM_MEMORY_CONFIG)), base)
        if c["blocked"]:  # the same columns permuted to "blocked"
            H, D = c["H"], c["D"]
            perm = [h * 2 * D + i for h in range(H) for i in range(D)] + [
                (2 * h + 1) * D + i for h in range(H) for i in range(D)
            ]
            xb = inp.x.clone()
            xb[:, : 2 * H * D] = inp.x[:, perm]
            compare_outs(f"{tag} blocked", results(run(device, inp, x=xb, gate="blocked")), base)
        if T == 4:
            # 3: T rows against T one-row calls
            for t in range(4):
                one = Inputs(name, 4)
                one.x, one.rows, one.T = inp.x[t : t + 1], inp.rows[t : t + 1], 1
                one.cos, one.sin = inp.cos[t : t + 1], inp.sin[t : t + 1]
                single = results(run(device, one))
                for what, a, b in zip(("q", "k", "v"), base, single):
                    if a is not None:
                        same_words(f"{tag} row {t} {what} vs one row", a[:, t : t + 1], b[:, 0:1])
                if base[3] is not None:
                    same_words(f"{tag} row {t} gate vs one row", base[3][..., t : t + 1, :], single[3][..., 0:1, :])
    if name == "gemma4_31b_full":  # the second table pattern
        inp = Inputs(name, 2, table="blocks")
        check_prep(name + " blocks", inp, run(device, inp))
    join_case(device, name)


def join_case(device, name, mode=None, H=None, offset=0):
    """gated_join on the case's H and D: the vector gate for the gated models, else no gate (or `mode`)."""
    c = cfg(name)
    H = H or c["H"]
    D = c["D"]
    mode = mode or ("vector" if c["gate"] != "none" else None)
    for T in (1, 2, 4):
        torch.manual_seed(list(CASES).index(name) + 100 * T)
        o = torch.randn(1, T, H, D).to(torch.bfloat16)
        to = ttnn.from_torch(o, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        g = tg = None
        if mode:
            wg = 32 * offset + (H * D if mode == "vector" else 32 * (-(-H // 32)))
            g = (torch.randn(T, wg) * 2).to(torch.bfloat16)
            tg = dev(device, g)
        y = prep.gated_join(to, tg, heads=H, head_dim=D, gate_mode=mode or "vector", gate_offset=offset)
        ref = join_ref(
            o[0].double().numpy(), None if g is None else g.double().numpy(), H=H, D=D, mode=mode, offset=offset
        )
        got = ttnn.to_torch(y)[0, 0, :T]
        tag = f"{name} join {mode or 'no gate'} H={H} T={T}"
        if mode:
            check(tag, got.double(), torch.tensor(ref), rel=REL, pcc=PCC)
        else:
            same_words(tag + " (a pure join)", got, o[0].reshape(T, H * D))
        pad_zero(tag, y, slice(T, None))


def test_qwen3_8b(device):
    case(device, "qwen3_8b")


def test_qwen35_9b(device):
    case(device, "qwen35_9b")


def test_qwen36_35b_a3b(device):
    case(device, "qwen36_35b_a3b")


def test_qwen38_27b(device):
    case(device, "qwen38_27b")


def test_gemma4_31b_sliding(device):
    case(device, "gemma4_31b_sliding")


def test_gemma4_31b_full(device):
    case(device, "gemma4_31b_full")


def test_gemma4_e2b_shared(device):
    case(device, "gemma4_e2b_shared")


def test_llama31_8b(device):
    case(device, "llama31_8b")


def test_gpt_oss_20b(device):
    case(device, "gpt_oss_20b")


def test_copy(device):
    case(device, "copy")


def test_join_scalar(device):
    join_case(device, "qwen35_9b", mode="scalar", H=16, offset=3)


class Rows0:
    """A stand-in for a source of no token rows ([1, 1, 0, W]): the refusal comes before any device call."""

    def __init__(self, width):
        self.shape = [1, 1, 0, width]
        self.dtype, self.layout = ttnn.bfloat16, ttnn.TILE_LAYOUT

    def memory_config(self):
        return ttnn.DRAM_MEMORY_CONFIG


def int32_dev(device, values, shape):
    return ttnn.from_torch(
        torch.tensor(values, dtype=torch.int32).reshape(shape),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def cache_case(device, name):
    """The cache option against the same call without it: written rows equal k' and v', every other word unchanged."""
    c = cfg(name)
    G, D = c["G"], c["D"]
    inp = Inputs(name, 1)
    _, k1, v1, _ = run(device, inp)
    want = {"k": ttnn.to_torch(k1)[0, 0, :G], "v": ttnn.to_torch(v1)[0, 0, :G]}  # [G, D]
    g = torch.Generator().manual_seed(7)

    def random_cache(shape):  # random bf16 words (finite), so a stray write shows
        w = torch.randint(-(2**14), 2**14, shape, generator=g, dtype=torch.int16)
        return w.view(torch.bfloat16)

    S, BS = 256, 32
    nblk = S // BS
    perm = torch.randperm(nblk, generator=g)
    layouts = {"unpaged": ([1, G, S, D], None), "paged": ([nblk, G, BS, D], perm)}
    for lay, (shape, table) in layouts.items():
        for pos, ring in ((0, None), (31, None), (32, None), (200, None), (-1, None), (200, 128)):
            host = {n: random_cache(shape) for n in ("k", "v")}
            caches = {
                n: ttnn.from_torch(h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                for n, h in host.items()
            }
            cache = dict(k=caches["k"], v=caches["v"], pos=int32_dev(device, [pos], [1]), ring=ring)
            if table is not None:
                cache["page_table"] = int32_dev(device, table.tolist(), [1, nblk])
            out = run_cache(device, inp, cache)
            assert out[1] is None and out[2] is None, "attention_prep: k and v go to the cache"
            tag = f"{name} cache {lay} pos {pos}" + (f" ring {ring}" if ring else "")
            for n in ("k", "v"):
                exp = host[n].clone()
                if pos >= 0:
                    p = pos % ring if ring else pos
                    if table is None:
                        exp[0, :, p] = want[n]
                    else:
                        exp[int(table[p // BS]), :, p % BS] = want[n]
                same_words(f"{tag} {n}", ttnn.to_torch(caches[n]), exp)


def run_cache(device, inp, cache):
    c = inp.c
    src = dev(device, inp.x, ttnn.L1_MEMORY_CONFIG)
    R = c["R"]
    cos = dev(device, torch.tensor(inp.cos)) if R else None
    sin = dev(device, torch.tensor(inp.sin)) if R else None
    wq = dev(device, inp.wq.reshape(1, -1)) if inp.wq is not None else None
    wk = dev(device, inp.wk.reshape(1, -1)) if inp.wk is not None else None
    return prep.attention_prep(
        src,
        cos,
        sin,
        wq,
        wk,
        heads=c["H"],
        kv_heads=c["G"],
        head_dim=c["D"],
        rotary_dim=R,
        q_norm=c["norms"],
        k_norm=c["norms"],
        cache=cache,
    )


def test_cache(device):
    for name in ("qwen3_8b", "llama31_8b", "gpt_oss_20b"):
        cache_case(device, name)


def test_gate_out_false(device):
    """Verify gate_out=False keeps exact Q/K/V while skipping gate copy so gated_join reads raw directly."""
    c = cfg("qwen35_9b")
    inp = Inputs("qwen35_9b", 1)
    src = dev(device, inp.x, ttnn.L1_MEMORY_CONFIG)
    cos = dev(device, torch.tensor(inp.cos))
    sin = dev(device, torch.tensor(inp.sin))
    wq = dev(device, inp.wq.reshape(1, -1))
    wk = dev(device, inp.wk.reshape(1, -1))
    kw = dict(
        heads=c["H"],
        kv_heads=c["G"],
        head_dim=c["D"],
        rotary_dim=c["R"],
        gate="blocked",
        q_norm=c["norms"],
        k_norm=c["norms"],
    )
    q1, k1, v1, g1 = prep.attention_prep(src, cos, sin, wq, wk, **kw, gate_out=True)
    q2, k2, v2, g2 = prep.attention_prep(src, cos, sin, wq, wk, **kw, gate_out=False)
    assert g2 is None, "gate_out=False must return gate=None"
    same_words("gate_out=False q", ttnn.to_torch(q2), ttnn.to_torch(q1))
    same_words("gate_out=False k", ttnn.to_torch(k2), ttnn.to_torch(k1))
    same_words("gate_out=False v", ttnn.to_torch(v2), ttnn.to_torch(v1))
    y1 = prep.gated_join(q1, g1, heads=c["H"], head_dim=c["D"], gate_mode="vector")
    y2 = prep.gated_join(
        q2, src, heads=c["H"], head_dim=c["D"], gate_mode="vector", gate_offset=c["H"] * (c["D"] // 32)
    )
    same_words("gate_out=False gated_join raw", ttnn.to_torch(y2), ttnn.to_torch(y1))


def test_refusals(device):
    """Each a ValueError before any device allocation."""
    D, H, G = 128, 8, 2
    x = dev(device, torch.zeros(1, (H + 2 * G) * D))
    cs = dev(device, torch.zeros(1, D))
    w = dev(device, torch.zeros(1, D))

    def call(src=x, cos=cs, sin=cs, qw=w, kw=w, **kw_):
        a = dict(heads=H, kv_heads=G, head_dim=D)
        a.update(kw_)
        return prep.attention_prep(src, cos, sin, qw, kw, **a)

    def rows(n, width=(H + 2 * G) * D, mc=ttnn.DRAM_MEMORY_CONFIG):
        return dev(device, torch.zeros(n, width), mc)

    raises("T = 0 rows", ValueError, lambda: call(src=Rows0((H + 2 * G) * D)))
    raises(
        "T = 5 rows",
        ValueError,
        lambda: call(src=rows(5), cos=dev(device, torch.zeros(5, D)), sin=dev(device, torch.zeros(5, D))),
    )
    raises("H = 0", ValueError, lambda: call(heads=0))
    raises("H = 65", ValueError, lambda: call(heads=65))
    raises("G = 33", ValueError, lambda: call(kv_heads=33))
    raises("D not a multiple of 32", ValueError, lambda: call(head_dim=100))
    raises("R odd", ValueError, lambda: call(rotary_dim=63))
    raises("R not a multiple of 64", ValueError, lambda: call(rotary_dim=96))
    raises("R larger than D", ValueError, lambda: call(rotary_dim=192))
    raises("source narrower than its layout", ValueError, lambda: call(src=rows(1, (H + 2 * G) * D - 32)))
    raises(
        "a non-bf16 source",
        ValueError,
        lambda: call(
            src=ttnn.from_torch(
                torch.zeros(1, 1, 1, (H + 2 * G) * D), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
            )
        ),
    )
    raises(
        "a non-TILE source",
        ValueError,
        lambda: call(
            src=ttnn.from_torch(
                torch.zeros(1, 1, 1, (H + 2 * G) * D), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
            )
        ),
    )
    raises("table width not R", ValueError, lambda: call(rotary_dim=64))
    raises("weight width not D", ValueError, lambda: call(qw=dev(device, torch.zeros(1, 2 * D))))
    raises("kv_from_k with G = 0", ValueError, lambda: call(kv_heads=0, kv_from_k=True))
    pos = int32_dev(device, [0], [1])
    kc = ttnn.from_torch(torch.zeros(1, G, 64, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    raises(
        "cache with T > 1",
        ValueError,
        lambda: call(
            src=rows(2),
            cos=dev(device, torch.zeros(2, D)),
            sin=dev(device, torch.zeros(2, D)),
            cache=dict(k=kc, v=kc, pos=pos),
        ),
    )
    raises(
        "a non-bf16 cache",
        ValueError,
        lambda: call(
            cache=dict(
                k=ttnn.from_torch(
                    torch.zeros(1, G, 64, D), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device
                ),
                v=kc,
                pos=pos,
            )
        ),
    )
    raises(
        "a cache of other heads",
        ValueError,
        lambda: call(
            cache=dict(
                k=ttnn.from_torch(
                    torch.zeros(1, G + 1, 64, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
                ),
                v=kc,
                pos=pos,
            )
        ),
    )
    raises(
        "a cache of another D",
        ValueError,
        lambda: call(
            cache=dict(
                k=ttnn.from_torch(
                    torch.zeros(1, G, 64, 2 * D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
                ),
                v=kc,
                pos=pos,
            )
        ),
    )
    raises("pos of two values", ValueError, lambda: call(cache=dict(k=kc, v=kc, pos=int32_dev(device, [0, 1], [2]))))
    raises(
        "pos not int32",
        ValueError,
        lambda: call(
            cache=dict(
                k=kc,
                v=kc,
                pos=ttnn.from_torch(torch.zeros(1), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
            )
        ),
    )
    raises(
        "pos on the host",
        ValueError,
        lambda: call(
            cache=dict(
                k=kc,
                v=kc,
                pos=ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT),
            )
        ),
    )
    raises("a split that does not divide the work", ValueError, lambda: call(col_split=5))
    raises("heads_per_core 0", ValueError, lambda: call(heads_per_core=0))
    grid = device.compute_with_storage_grid_size()
    assert 256 > grid.x * grid.y, "the refusal below needs a grid of fewer than 256 cores"
    raises(
        "more cores than the grid (256)",
        ValueError,
        lambda: call(heads=64, kv_heads=32, heads_per_core=1, col_split=2, src=rows(1, 128 * D)),
    )
    keep = prep.L1_RESERVE
    prep.L1_RESERVE = 1 << 40
    try:
        raises("circular buffers over the free L1", ValueError, lambda: call())
    finally:
        prep.L1_RESERVE = keep
    o = ttnn.from_torch(torch.zeros(1, 1, H, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    raises(
        "join: T = 5",
        ValueError,
        lambda: prep.gated_join(
            ttnn.from_torch(torch.zeros(1, 5, H, D), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device),
            heads=H,
            head_dim=D,
        ),
    )
    raises(
        "join: a narrow gate",
        ValueError,
        lambda: prep.gated_join(o, dev(device, torch.zeros(1, H * D - 32)), heads=H, head_dim=D),
    )
    raises("join: a mode", ValueError, lambda: prep.gated_join(o, None, heads=H, head_dim=D, gate_mode="cols"))


if __name__ == "__main__":
    sys.exit(main(globals()))
