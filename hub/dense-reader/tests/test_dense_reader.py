# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The kernel Xylolabs/dense-reader-Tenstorrent-Tensix, loaded with kernels.get_kernel, on a Tensix device or ttsim.

  LOCAL_KERNELS=Xylolabs/dense-reader-Tenstorrent-Tensix=PATH pytest -s tests     # PATH: the kernel-builder build (build/torch-cpu)

Reference: x rounded to bf16 times the values the device weight holds, in float64 (dense_reader.reference). Bars, as
in the repository's dense_reader tests: relative Frobenius error below 1 % and PCC above 0.9999 for bf16 outputs, 0.1 %
for the float32 output at HiFi4; a ttnn input against a torch input bit for bit.
"""

import kernels
import pytest
import torch

REPO = "Xylolabs/dense-reader-Tenstorrent-Tensix"
# kernels 0.19 and later load a kernel of an untrusted Hub publisher only when trust_remote_code names it
dense_reader = kernels.get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])


@pytest.fixture(scope="module")
def device():
    d = dense_reader.open_device(0)
    yield d
    dense_reader.close_device(d)


def check(name, y, r, rel=0.01, pcc=0.9999):
    """y against the reference r: relative Frobenius error below rel and PCC above pcc, every value finite."""
    y, r = y.double(), r.double()
    e = ((y - r).norm() / r.norm()).item()
    p = torch.corrcoef(torch.stack([y.flatten(), r.flatten()]))[0, 1].item()
    ok = bool(torch.isfinite(y).all()) and e < rel and p > pcc
    print(f"{'ok  ' if ok else 'FAIL'} {name}: rel {100 * e:.4f} % pcc {p:.6f}", flush=True)
    assert ok, (name, e, p)


def matrix(n, k, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=g) * 0.02


def x_rows(shape, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g)
    x[..., :4] *= 8  # a few outlier channels
    return x


@pytest.mark.parametrize("dtype", ["bfloat8_b", "bfloat4_b", "bfloat16"])
def test_formats(device, dtype):
    k, n = 1024, 2048
    w = dense_reader.prepare_weight(device, matrix(n, k, 2), dtype)
    for rows in (1, 7, 32):
        x = x_rows((rows, k), 1 + rows)
        y = dense_reader.linear(x, w)
        assert y.shape == (rows, n) and y.dtype == torch.bfloat16
        check(f"{dtype} rows {rows}", y, dense_reader.reference(x, w))
    w.deallocate()


def test_hifi4_rank3_silu(device):
    k, n = 512, 1024
    w = dense_reader.prepare_weight(device, matrix(n, k, 3), "bfloat8_b")
    x = x_rows((2, 3, k), 4)
    y = dense_reader.linear(x, w, activation="silu", fidelity="hifi4")
    assert y.shape == (2, 3, n)
    check("bfloat8_b x [2, 3, K] with silu, hifi4", y, dense_reader.reference(x, w, activation="silu"))
    w.deallocate()


@pytest.mark.parametrize("activation", ["swiglu", "geglu"])
def test_glu(device, activation):
    k, n = 1024, 1024
    w = dense_reader.prepare_weight(device, matrix(n, k, 8), "bfloat8_b", up=matrix(n, k, 9))
    for rows in (3, 20):
        x = x_rows((rows, k), 10 + rows)
        y = dense_reader.linear(x, w, activation=activation)
        check(f"{activation} rows {rows}", y, dense_reader.reference(x, w, activation=activation))
    w.deallocate()


def test_col_scale_and_float32(device):
    k, n = 1024, 1024
    m = matrix(n, k, 5)
    m[:8] *= 50  # columns of very different size
    ws = dense_reader.prepare_weight(device, m, "bfloat8_b", col_scale=True)
    x = x_rows((3, k), 6)
    check("bfloat8_b with column scales rows 3", dense_reader.linear(x, ws), dense_reader.reference(x, ws))
    ws.deallocate()
    w = dense_reader.prepare_weight(device, matrix(n, k, 7), "bfloat8_b")
    x = x_rows((5, k), 8)
    y = dense_reader.linear(x, w, out_dtype=torch.float32, fidelity="hifi4")
    assert y.dtype == torch.float32
    check("float32 output rows 5, hifi4", y, dense_reader.reference(x, w), rel=1e-3, pcc=0.999999)
    w.deallocate()


def test_ttnn_input(device):
    import ttnn

    k, n = 512, 512
    w = dense_reader.prepare_weight(device, matrix(n, k, 11), "bfloat4_b")
    x = x_rows((4, k), 12).to(torch.bfloat16)
    tx = ttnn.from_torch(x.reshape(1, 1, 4, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ty = dense_reader.linear(tx, w)
    assert isinstance(ty, ttnn.Tensor)
    a = ttnn.to_torch(ty).reshape(-1, n)[:4]
    b = dense_reader.linear(x, w)
    ok = torch.equal(a.view(torch.int16), b.view(torch.int16))
    print(f"{'ok  ' if ok else 'FAIL'} a ttnn x against a torch x: bit for bit {'equal' if ok else 'DIFFERENT'}")
    assert ok
    w.deallocate()


def test_refusals(device):
    with pytest.raises(ValueError):
        dense_reader.prepare_weight(device, torch.zeros(64, 64), "bfloat2_b")
    with pytest.raises(ValueError):
        dense_reader.prepare_weight(device, torch.zeros(64, 48))
    w = dense_reader.prepare_weight(device, matrix(64, 64, 13))
    with pytest.raises(ValueError):
        dense_reader.linear(torch.zeros(1, 64), w, activation="swiglu")
    with pytest.raises(ValueError):
        dense_reader.linear(torch.zeros(1, 32), w)
    w.deallocate()
