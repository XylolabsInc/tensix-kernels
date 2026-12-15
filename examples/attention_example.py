# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""attention: one decode step of a Qwen3.5-shaped gated attention layer (16 query heads, 4 KV heads, head size 256,
rotary width 64, q and gate interleaved in the q projection's columns) from the projection row to the joined, gated
heads: attention_prep (q / k norms, RoPE, the gate split, k and v written into bf16 caches at the position held on the
device), TT-NN's decode SDPA, then gated_join. Compared with a float64 reference of the same step in torch: q and the
written cache rows against float64 (relative error at most 0.5 %), the join against float64 from the SDPA's own output
(at most 0.5 %), and the whole step against float64 (printed, not asserted: it includes TT-NN's own decode SDPA).

  python -s examples/attention_example.py
"""

import os
import sys
from pathlib import Path

import torch

if os.environ.get("TT_METAL_SIMULATOR"):  # ttsim does not model the SFPLOADMACRO the stock SDPA kernels use
    os.environ.setdefault("TT_METAL_DISABLE_SFPLOADMACRO", "1")
import ttnn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import prep  # noqa: E402

H, G, D, R, S, POS, BASE, EPS = 16, 4, 256, 64, 128, 40, 1e7, 1e-6
BF = torch.bfloat16


def rms(x, w):
    return x / torch.sqrt((x * x).mean(-1, keepdim=True) + EPS) * w


def rope(y, c, s):
    a, b = y[..., : R // 2], y[..., R // 2 : R]
    return torch.cat([a * c[: R // 2] - b * s[: R // 2], b * c[R // 2 :] + a * s[R // 2 :], y[..., R:]], -1)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


device = ttnn.open_device(device_id=0)
try:
    g = torch.Generator().manual_seed(0)
    W = 2 * H * D + 2 * G * D  # [q_0, gate_0, q_1, gate_1, ... | k | v]
    x = torch.randn(1, W, generator=g).to(BF)
    wq = (1 + 0.1 * torch.randn(D, generator=g)).to(BF)
    wk = (1 + 0.1 * torch.randn(D, generator=g)).to(BF)
    inv = BASE ** (-torch.arange(R // 2, dtype=torch.float64) * 2 / R)
    ang = POS * inv
    cos = torch.cat([ang.cos(), ang.cos()]).to(BF)
    sin = torch.cat([ang.sin(), ang.sin()]).to(BF)
    kc = torch.randn(1, G, S, D, generator=g).to(BF)  # the cache of the earlier positions (rows past POS unread)
    vc = torch.randn(1, G, S, D, generator=g).to(BF)

    def dev(t, shape, mc=ttnn.DRAM_MEMORY_CONFIG):
        return ttnn.from_torch(
            t.reshape(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
        )

    pos = ttnn.from_torch(
        torch.tensor([POS], dtype=torch.int32),
        dtype=ttnn.int32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tkc, tvc = dev(kc, kc.shape), dev(vc, vc.shape)
    q, _, _, gate = prep.attention_prep(
        dev(x, (1, 1, 1, W), ttnn.L1_MEMORY_CONFIG),
        dev(cos, (1, 1, 1, R)),
        dev(sin, (1, 1, 1, R)),
        dev(wq, (1, 1, 1, D)),
        dev(wk, (1, 1, 1, D)),
        heads=H,
        kv_heads=G,
        head_dim=D,
        rotary_dim=R,
        gate="interleaved",
        eps=EPS,
        cache=dict(k=tkc, v=tvc, pos=pos),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,  # the decode SDPA takes an interleaved q in DRAM
    )
    cfg = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    o = ttnn.transformer.scaled_dot_product_attention_decode(
        q, tkc, tvc, cur_pos_tensor=pos, scale=D**-0.5, compute_kernel_config=cfg
    )
    y = ttnn.to_torch(prep.gated_join(o, gate, heads=H, head_dim=D)).double().reshape(-1)[: H * D]
    qd = ttnn.to_torch(q).double()[0, 0, :H]
    od = ttnn.to_torch(o).double()[0, 0, :H]
    kd = ttnn.to_torch(tkc).double()[0, :, POS]
    vd = ttnn.to_torch(tvc).double()[0, :, POS]

    # float64: the same step on the same bf16 inputs
    xf = x.double().reshape(-1)
    qg = xf[: 2 * H * D].reshape(H, 2, D)
    kr = xf[2 * H * D : 2 * H * D + G * D].reshape(G, D)
    vr = xf[2 * H * D + G * D :].reshape(G, D)
    qh = rope(rms(qg[:, 0], wq.double()), cos.double(), sin.double())
    kh = rope(rms(kr, wk.double()), cos.double(), sin.double())
    K, V = kc.double()[0].clone(), vc.double()[0].clone()
    K[:, POS], V[:, POS] = kh, vr
    K, V = K[:, : POS + 1].repeat_interleave(H // G, 0), V[:, : POS + 1].repeat_interleave(H // G, 0)
    att = torch.softmax(torch.einsum("hd,hsd->hs", qh, K) * D**-0.5, -1)
    ref = (torch.einsum("hs,hsd->hd", att, V) * torch.sigmoid(qg[:, 1])).reshape(-1)

    checks = {
        "q": rel(qd, qh),
        "cache k row": rel(kd, kh),
        "cache v row": rel(vd, vr),
        "join": rel(y, (od * torch.sigmoid(qg[:, 1])).reshape(-1)),
    }
    for name, e in checks.items():
        print(f"attention example: {name}: relative error {100 * e:.3f} % against float64")
    # The whole step is printed, not asserted: its difference from float64 is TT-NN's own decode SDPA, not these ops.
    print(f"attention example: the whole step (with the stock decode SDPA): relative error {100 * rel(y, ref):.3f} %")
    assert all(e <= 0.005 for e in checks.values()), checks
finally:
    ttnn.close_device(device)
