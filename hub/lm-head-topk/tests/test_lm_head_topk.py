# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The kernel Xylolabs/lm-head-topk-Tenstorrent-Tensix, loaded with kernels.get_kernel, on a Tensix device or ttsim.

  LOCAL_KERNELS=Xylolabs/lm-head-topk-Tenstorrent-Tensix=PATH pytest -s tests     # PATH: the kernel-builder build (build/torch-cpu)

A random bf16 head [8192, 1024] as four bfloat4_b blocks, and random x rows. Every check is exact, as in the
repository's lm_head_topk tests:
- the host rescore's tokens against a bf16 host head (lm_head_topk.reference: bf16 x times bf16 rows, float32 sums,
  rounded to bf16, the lowest id among equal logits), token for token;
- the device pick against the host rescore, in bf16 and float32 logits, also on a head whose rows repeat in pairs
  (exact ties: the lowest id must win), and against the bf16 host head, token for token;
- the records-only pick with a token map against the host's argmax over the same candidates;
- a ttnn input against a torch input.
"""

import kernels
import pytest
import torch

REPO = "Xylolabs/lm-head-topk-Tenstorrent-Tensix"
# kernels 0.19 and later load a kernel of an untrusted Hub publisher only when trust_remote_code names it
lm_head_topk = kernels.get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

VOCAB, DIM, CHUNKS = 8192, 1024, 4


@pytest.fixture(scope="module")
def device():
    d = lm_head_topk.open_device(0)
    yield d
    lm_head_topk.close_device(d)


def same(name, a, b):
    ok = a.shape == b.shape and torch.equal(a, b)
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {'equal' if ok else 'DIFFERENT'} {a.tolist()} {b.tolist()}", flush=True)
    assert ok, name


def head(seed, pairs=False):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(VOCAB, DIM, generator=g) * 0.05).to(torch.bfloat16)
    if pairs:
        w[1::2] = w[0::2]  # rows 2i and 2i + 1 equal: every logit ties with its pair
    return w


def x_rows(rows, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, DIM, generator=g).to(torch.bfloat16)


def test_host_rescore(device):
    w = head(3)
    h = lm_head_topk.prepare_head(device, w, chunks=CHUNKS)
    for rows in (1, 5):
        x = x_rows(rows, 4 + rows)
        same(f"host rescore rows {rows}: tokens against the bf16 host head", lm_head_topk.lm_head(x, h),
             lm_head_topk.reference(x, w))
    h.deallocate()


@pytest.mark.parametrize("kind", ["random", "ties"])
@pytest.mark.parametrize("logits", ["bf16", "float32"])
def test_device_pick(device, kind, logits):
    w = head(5) if kind == "random" else head(6, pairs=True)
    host = lm_head_topk.prepare_head(device, w, chunks=CHUNKS, logits=logits)
    dev = lm_head_topk.prepare_head(device, w, chunks=CHUNKS, logits=logits, device_pick=True)
    for rows in (1, 4):
        x = x_rows(rows, 7 + rows)
        got = lm_head_topk.lm_head(x, dev)
        same(f"device pick ({kind}, {logits} logits) rows {rows}: tokens against the host rescore", got,
             lm_head_topk.lm_head(x, host))
        if kind == "random" and logits == "bf16":
            same(f"device pick rows {rows}: tokens against the bf16 host head", got, lm_head_topk.reference(x, w))
    dev.deallocate()
    host.deallocate()


def test_records_pick(device):
    w = head(11)
    rows = 3
    g = torch.Generator().manual_seed(12)
    tmap = torch.randperm(1 << 20, generator=g)[:VOCAB]  # row i of the sub-head is token tmap[i]
    x = x_rows(rows, 13)
    plain = lm_head_topk.prepare_head(device, w, chunks=CHUNKS, rescore=False)
    vals, ids = lm_head_topk.candidates(x, plain)
    best = ids[torch.arange(rows), vals.argmax(dim=1)]  # the host's argmax over the same candidates
    mapped = lm_head_topk.prepare_head(device, w, chunks=CHUNKS, rescore=False, device_pick=True, token_map=tmap)
    same("records pick with a token map: tokens", lm_head_topk.lm_head(x, mapped), tmap[best])
    plain.deallocate()
    mapped.deallocate()


def test_ttnn_input(device):
    import ttnn

    w = head(14)
    h = lm_head_topk.prepare_head(device, w, chunks=CHUNKS, device_pick=True)
    x = x_rows(2, 15)
    tx = ttnn.from_torch(x.reshape(1, 1, 2, DIM), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    same("a ttnn x against a torch x: tokens", lm_head_topk.lm_head(tx, h, rows=2), lm_head_topk.lm_head(x, h))
    h.deallocate()


def test_refusals(device):
    w = head(16)
    with pytest.raises(ValueError):
        lm_head_topk.prepare_head(device, w, fmt="bfloat2_b")
    with pytest.raises(ValueError):
        lm_head_topk.prepare_head(device, w[:8000], chunks=CHUNKS)
