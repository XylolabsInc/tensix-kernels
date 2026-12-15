# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Correctness tests for the FLUNG-8B kernels (flung/ops.py) on a Tensix device or ttsim.

python -s flung/tests/test_flung.py [test names]
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.testing import check, main, same
from flung import flung_kv_write, flung_mod_split6, flung_swiglu_split


def _dev(device, t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def test_flung_kv_write_bit_exact_and_prefix_invariant(device):
    g = torch.Generator().manual_seed(17)
    heads, sq, past, sk, hd = 8, 64, 96, 192, 64
    k_init = torch.randn(1, heads, sk, hd, generator=g).to(torch.bfloat16)
    v_init = torch.randn(1, heads, sk, hd, generator=g).to(torch.bfloat16)
    kr1 = torch.randn(1, heads, sq, hd, generator=g).to(torch.bfloat16)
    v1 = torch.randn(1, heads, sq, hd, generator=g).to(torch.bfloat16)
    kr2 = torch.randn(1, heads, sq, hd, generator=g).to(torch.bfloat16)
    v2 = torch.randn(1, heads, sq, hd, generator=g).to(torch.bfloat16)

    kw = _dev(device, k_init)
    vw = _dev(device, v_init)
    t_kr1, t_v1 = _dev(device, kr1), _dev(device, v1)
    t_kr2, t_v2 = _dev(device, kr2), _dev(device, v2)

    flung_kv_write(t_kr1, t_v1, kw, vw, past_len=past)
    got_k = ttnn.to_torch(kw)
    got_v = ttnn.to_torch(vw)
    ref_k = k_init.clone()
    ref_v = v_init.clone()
    ref_k[:, :, past : past + sq, :] = kr1
    ref_v[:, :, past : past + sq, :] = v1
    same("flung_kv_write step1 K", got_k, ref_k)
    same("flung_kv_write step1 V", got_v, ref_v)
    same("flung_kv_write step1 prefix K", got_k[:, :, :past, :], k_init[:, :, :past, :])
    same("flung_kv_write step1 prefix V", got_v[:, :, :past, :], v_init[:, :, :past, :])

    # Second call exercises the cached ProgramDescriptor at a different past_len offset
    past2 = 128
    flung_kv_write(t_kr2, t_v2, kw, vw, past_len=past2)
    got_k2 = ttnn.to_torch(kw)
    got_v2 = ttnn.to_torch(vw)
    ref_k[:, :, past2 : past2 + sq, :] = kr2
    ref_v[:, :, past2 : past2 + sq, :] = v2
    same("flung_kv_write cached step2 K", got_k2, ref_k)
    same("flung_kv_write cached step2 V", got_v2, ref_v)

    for t in (kw, vw, t_kr1, t_v1, t_kr2, t_v2):
        ttnn.deallocate(t)


def test_flung_swiglu_split_vs_fp64(device):
    g = torch.Generator().manual_seed(29)
    for sq, hidden in ((32, 128), (64, 512)):
        m_gu = (torch.randn(1, 1, sq, 2 * hidden, generator=g) * 1.5).to(torch.bfloat16)
        t_in = _dev(device, m_gu)
        t_out = flung_swiglu_split(t_in)
        got = ttnn.to_torch(t_out)

        gate = m_gu[..., :hidden].double()
        up = m_gu[..., hidden:].double()
        ref = (F.silu(gate) * up).float()
        check(f"flung_swiglu_split sq={sq} H={hidden}", got, ref, rel=0.005, pcc=0.9999)

        # Cached call with caller-provided output buffer must match bit for bit
        t_out2 = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, sq, hidden]),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        flung_swiglu_split(t_in, out=t_out2)
        same(f"flung_swiglu_split cached sq={sq} H={hidden}", ttnn.to_torch(t_out2), got)

        for t in (t_in, t_out, t_out2):
            ttnn.deallocate(t)


def test_flung_mod_split6_bit_exact(device):
    g = torch.Generator().manual_seed(41)
    for dim in (128, 3584):
        n_steps = 5
        lut = torch.randn(n_steps * 6, dim, generator=g).to(torch.bfloat16)
        t_lut = _dev(device, lut, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        outs = tuple(
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, 1, 1, dim]),
                ttnn.bfloat16,
                ttnn.TILE_LAYOUT,
                device,
                ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(6)
        )
        for step in (0, 2, 4):
            t_step = _dev(
                device,
                torch.tensor([[step]], dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
            )
            flung_mod_split6(t_step, t_lut, outs)
            for j in range(6):
                got = ttnn.to_torch(outs[j]).reshape(dim)
                ref = lut[step * 6 + j]
                same(f"flung_mod_split6 D={dim} step={step} vec={j}", got, ref)
            ttnn.deallocate(t_step)
        ttnn.deallocate(t_lut)
        for o in outs:
            ttnn.deallocate(o)


if __name__ == "__main__":
    sys.exit(main(globals()))
