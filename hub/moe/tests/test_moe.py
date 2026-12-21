# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The kernel Xylolabs/moe-Tenstorrent-Tensix, loaded with kernels.get_kernel, on a Tensix device or ttsim.

  LOCAL_KERNELS=Xylolabs/moe-Tenstorrent-Tensix=PATH pytest -s tests     # PATH: the kernel-builder build (build/torch-cpu)

32 experts, H 1024, I 512, top 4, random experts on the BFP4_b grid (so the packed weights hold them exactly) and x
with a few outlier channels. Bars, as in the repository's moe tests:
- y against the float64 reference of the device's own routing (moe.reference): relative Frobenius error below 1 % and
  PCC above 0.9999 at HiFi4, below 1.6 % at HiFi2 (the default), for one row (the decode ops), 5 and 32 rows (the rows
  ops) and 64 rows (the grouped ops), each activation once;
- the grouped ops' first 32 rows against the rows ops on the same rows: within 0.1 %;
- route against its float64 reference (moe.route_reference): the picks equal, each weight within 1 bf16 ulp or 2^-29,
  softmax and sigmoid with a bias, 40 rows (two calls);
- a ttnn input against a torch input, bit for bit.
"""

import kernels
import pytest
import torch

REPO = "Xylolabs/moe-Tenstorrent-Tensix"
# kernels 0.19 and later load a kernel of an untrusted Hub publisher only when trust_remote_code names it
moe = kernels.get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

E, H, I, K = 32, 1024, 512, 4
BF = torch.bfloat16
REL, REL_HIFI2 = 0.01, 0.016


@pytest.fixture(scope="module")
def device():
    d = moe.open_device(0)
    yield d
    moe.close_device(d)


def check(name, y, r, rel=0.01, pcc=0.9999):
    """y against the reference r: relative Frobenius error below rel and PCC above pcc, every value finite."""
    y, r = y.double(), r.double()
    e = ((y - r).norm() / r.norm()).item()
    p = torch.corrcoef(torch.stack([y.flatten(), r.flatten()]))[0, 1].item()
    ok = bool(torch.isfinite(y).all()) and e < rel and p > pcc
    print(f"{'ok  ' if ok else 'FAIL'} {name}: rel {100 * e:.4f} % pcc {p:.6f}", flush=True)
    assert ok, (name, e, p)


def experts(seed, gu_scale=0.02):
    g = torch.Generator().manual_seed(seed)
    gu = moe.bfp4_round(torch.randn(E, H, 2 * I, generator=g) * gu_scale).to(BF)
    dn = moe.bfp4_round(torch.randn(E, I, H, generator=g) * 0.02).to(BF)
    return gu, dn


def inputs(rows, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, H, generator=g)
    x[:, torch.randperm(H, generator=g)[:8]] *= 20
    logits = torch.randn(rows, E, generator=g) * 3  # the router's output [R, E]
    return x.to(BF), logits


@pytest.fixture(scope="module")
def layer(device):
    gu, dn = experts(1)
    return gu, dn, moe.pack(device, gu, dn)


def layer_case(device, layer, rows, act, fidelity, seed):
    gu, dn, P = layer
    x, logits = inputs(rows, seed)
    y = moe.moe(x, P, logits, K, act=act, fidelity=fidelity)
    ids, w = moe.route(logits, K, device=device)
    assert y.shape == (rows, H) and y.dtype == BF
    check(f"{rows} rows, {act}, {fidelity}", y, moe.reference(x, gu, dn, ids, w, act=act),
          rel=REL if fidelity == "hifi4" else REL_HIFI2)
    return x, logits, y


@pytest.mark.parametrize("rows,act", [(1, "silu"), (1, "gelu_tanh"), (5, "silu"), (32, "gelu_tanh"), (64, "silu")])
@pytest.mark.parametrize("fidelity", ["hifi4", "hifi2"])
def test_layer(device, layer, rows, act, fidelity):
    layer_case(device, layer, rows, act, fidelity, seed=rows)


def test_swiglu_oai(device):
    gu, dn = experts(2, gu_scale=0.1)
    P = moe.pack(device, gu, dn)
    layer_case(device, (gu, dn, P), 1, "swiglu_oai", "hifi4", seed=3)
    layer_case(device, (gu, dn, P), 5, "swiglu_oai", "hifi4", seed=4)
    moe.deallocate(P)


def test_grouped_against_rows(device, layer):
    gu, dn, P = layer
    x, lg, y = layer_case(device, layer, 64, "silu", "hifi4", seed=5)
    y32 = moe.moe(x[:32], P, lg[:32], K, fidelity="hifi4")
    check("64 rows (grouped): the first 32 against the rows ops", y[:32], y32, rel=0.001)


def ulps(a, b):
    """|a - b| in bf16 ulps of b (bf16 tensors)."""
    return (a.view(torch.int16).to(torch.int32) - b.view(torch.int16).to(torch.int32)).abs()


@pytest.mark.parametrize("kind", ["softmax", "sigmoid"])
def test_route(device, kind):
    g = torch.Generator().manual_seed(6)
    e, k, rows = 128, 8, 40
    lg = torch.randn(rows, e, generator=g) * 3
    lg[::2] = lg[::2].to(BF).float()  # ties in the even rows
    bias = torch.randn(e, generator=g) * 0.1 if kind == "sigmoid" else None
    ids, w = moe.route(lg, k, device=device, kind=kind, bias=bias)
    ri, rw = moe.route_reference(lg, k, kind=kind, bias=bias)
    ok = torch.equal(ids, ri)
    print(f"{'ok  ' if ok else 'FAIL'} route {kind}, {rows} rows: picks {'equal' if ok else 'DIFFERENT'}")
    assert ok
    bad = (ulps(w, rw.to(BF)) > 1) & ((w.double() - rw).abs() > 2.0**-29)
    n = int(bad.sum())
    print(f"{'ok  ' if n == 0 else 'FAIL'} route {kind}: weights within 1 bf16 ulp or 2^-29: {n} off")
    assert n == 0


def test_ttnn_input(device, layer):
    import ttnn

    gu, dn, P = layer
    x, logits = inputs(5, 7)
    tx = ttnn.from_torch(x.reshape(1, 1, 5, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tl = ttnn.from_torch(logits.reshape(1, 1, 5, E), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
    ty = moe.moe(tx, P, tl, K)
    assert isinstance(ty, ttnn.Tensor) and tuple(ty.shape) == (1, 1, 5, H)
    a = ttnn.to_torch(ty).reshape(5, H)
    b = moe.moe(x, P, logits, K)
    ok = torch.equal(a.view(torch.int16), b.view(torch.int16))
    print(f"{'ok  ' if ok else 'FAIL'} a ttnn x against a torch x: bit for bit {'equal' if ok else 'DIFFERENT'}")
    assert ok


def test_refusals(device, layer):
    gu, dn, P = layer
    with pytest.raises(ValueError):
        moe.moe(torch.zeros(1, H), P, torch.zeros(1, E), K, act="relu")
    with pytest.raises(ValueError):
        moe.moe(torch.zeros(1, H), P, torch.zeros(1, E), 17)
    with pytest.raises(ValueError):
        moe.pack(device, gu[:, :1000], dn)
