# SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check output_gate_type="sigmoid" across prefill (gdn_scan), verify (gdn_verify, R in {1, 4}),
and decode (gdn_decode) against gdn_scan.torch_recurrent on ttsim or a device.

  python gated_delta/tests/check_sigmoid_gate.py
"""

import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gdn_decode
import gdn_scan
import gdn_verify


def dev(t, dtype, device):
    return ttnn.from_torch(
        t.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def check_prefill(device):
    B, T, H, HV, K, V = 1, 64, 2, 6, 128, 128
    torch.manual_seed(11)
    q = torch.randn(B, T, H, K).to(torch.bfloat16).float()
    k = torch.randn(B, T, H, K).to(torch.bfloat16).float()
    v = (torch.randn(B, T, HV, V) * 0.5).to(torch.bfloat16).float()
    beta = torch.sigmoid(torch.randn(B, T, HV))
    A = torch.rand(HV) * 2 - 1.5
    g = -A.exp() * torch.nn.functional.softplus(torch.randn(B, T, HV) * 0.8 - 1.0)
    s0 = torch.randn(B, HV, K, V) * 0.1
    gate = (torch.randn(B, T, HV * V) * 2).to(torch.bfloat16).float()
    w = (1 + 0.2 * torch.randn(V)).to(torch.bfloat16).float()

    ref_sig, ref_s = gdn_scan.torch_recurrent(
        q, k, v, g, beta, s0, gate=gate, norm_weight=w, norm_eps=1e-6, output_gate_type="sigmoid"
    )
    ref_silu, _ = gdn_scan.torch_recurrent(
        q, k, v, g, beta, s0, gate=gate, norm_weight=w, norm_eps=1e-6, output_gate_type="silu"
    )
    assert not torch.allclose(ref_sig, ref_silu), "sigmoid and silu outputs must differ"

    tq = dev(q.reshape(B, T, H * K), ttnn.bfloat16, device)
    tk = dev(k.reshape(B, T, H * K), ttnn.bfloat16, device)
    tv = dev(v.reshape(B, T, HV * V), ttnn.bfloat16, device)
    tg = dev(g, ttnn.float32, device)
    tb = dev(beta, ttnn.float32, device)
    ts = dev(s0.reshape(B * HV, K, V), ttnn.float32, device)
    tgate = dev(gate, ttnn.bfloat16, device)
    tw = ttnn.from_torch(
        w.reshape(1, 1, V), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    for gtype, ref_o in (("sigmoid", ref_sig), ("silu", ref_silu)):
        o, s = gdn_scan.gated_delta_rule(
            tq,
            tk,
            tv,
            tg,
            tb,
            ts,
            num_heads=H,
            num_v_heads=HV,
            head_k_dim=K,
            head_v_dim=V,
            out_dtype=ttnn.float32,
            gate=tgate,
            norm_weight=tw,
            norm_eps=1e-6,
            output_gate_type=gtype,
        )
        got_o = ttnn.to_torch(o).float().reshape(B, T, HV, V)
        got_s = ttnn.to_torch(s).float().reshape(B, HV, K, V)
        print(gdn_scan.compare(f"prefill {gtype} o", ref_o, got_o)[0], flush=True)
        print(gdn_scan.compare(f"prefill {gtype} state", ref_s, got_s)[0], flush=True)


def check_verify_and_decode(device):
    B, R, H, HV, K, V = 1, 4, 2, 6, 128, 128
    torch.manual_seed(17)
    q = torch.randn(B, R, H, K).to(torch.bfloat16).float()
    k = torch.randn(B, R, H, K).to(torch.bfloat16).float()
    v = (torch.randn(B, R, HV, V) * 0.5).to(torch.bfloat16).float()
    A = torch.rand(HV) * 2 - 1.5
    a_neg = (-A.exp()).to(torch.bfloat16).float()
    dt = (0.5 * torch.randn(HV)).to(torch.bfloat16).float()
    a_raw = (torch.randn(B, R, HV) * 0.8 - 1.0 - dt).to(torch.bfloat16).float()
    b_raw = torch.randn(B, R, HV).to(torch.bfloat16).float()
    s0 = (torch.randn(B, HV, K, V) * 0.1).to(torch.bfloat16).float()
    gate = (torch.randn(B, R, HV * V) * 2).to(torch.bfloat16).float()
    w = (1 + 0.2 * torch.randn(V)).to(torch.bfloat16).float()

    g = a_neg * torch.nn.functional.softplus(a_raw + dt)
    beta = torch.sigmoid(b_raw)
    ref_o, ref_s = gdn_scan.torch_recurrent(
        q, k, v, g, beta, s0, gate=gate, norm_weight=w, norm_eps=1e-6, output_gate_type="sigmoid"
    )

    x = torch.cat([q.reshape(B, R, -1), k.reshape(B, R, -1), v.reshape(B, R, -1)], -1)
    width = -(-(2 * HV + 32) // 32) * 32
    ab = torch.zeros(B, R, width)
    ab[..., 32 : 32 + HV] = a_raw
    ab[..., 32 + HV : 32 + 2 * HV] = b_raw

    tw = ttnn.from_torch(
        w.reshape(1, 1, V), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    kw = {
        "num_heads": H,
        "num_v_heads": HV,
        "head_k_dim": K,
        "head_v_dim": V,
        "cols": (0, H * K // 32, 2 * H * K // 32),
        "a_col": 32,
        "b_col": 32 + HV,
        "raw_gates": (a_neg, dt),
        "norm_weight": tw,
        "norm_eps": 1e-6,
        "out_dtype": ttnn.float32,
        "output_gate_type": "sigmoid",
    }

    # Verify R = 4 in one call
    ts_v = dev(s0, ttnn.float32, device)
    slots = [dev(torch.zeros_like(s0), ttnn.float32, device) for _ in range(R - 1)]
    ov = gdn_verify.gated_delta_verify(
        dev(x, ttnn.bfloat16, device),
        dev(ab, ttnn.bfloat16, device),
        dev(ab, ttnn.bfloat16, device),
        ts_v,
        slots,
        gate=dev(gate, ttnn.bfloat16, device),
        **kw,
    )
    got_ov = ttnn.to_torch(ov).float().reshape(B, R, HV, V)
    got_sv = ttnn.to_torch(ts_v).float().reshape(B, HV, K, V)
    print(gdn_scan.compare("verify R=4 sigmoid o", ref_o, got_ov)[0], flush=True)
    print(gdn_scan.compare("verify R=4 sigmoid state", ref_s, got_sv)[0], flush=True)

    # Chained R = 1 decode calls (must match R = 4 bit-for-bit!)
    ts_d = dev(s0, ttnn.float32, device)
    outs_d = []
    states_d = []
    for r in range(R):
        od = gdn_decode.gated_delta_decode(
            dev(x[:, r : r + 1], ttnn.bfloat16, device),
            dev(ab[:, r : r + 1], ttnn.bfloat16, device),
            dev(ab[:, r : r + 1], ttnn.bfloat16, device),
            ts_d,
            gate=dev(gate[:, r : r + 1], ttnn.bfloat16, device),
            **kw,
        )
        outs_d.append(ttnn.to_torch(od).float().reshape(B, 1, HV, V))
        states_d.append(ttnn.to_torch(ts_d).float().reshape(B, HV, K, V))
    got_od = torch.cat(outs_d, dim=1)
    print(gdn_scan.compare("decode R=1 chained sigmoid o", ref_o, got_od)[0], flush=True)
    print(gdn_scan.compare("decode R=1 chained sigmoid state", ref_s, states_d[-1])[0], flush=True)
    eq_o = torch.equal(got_ov, got_od)
    print(
        f"verify R=4 rows in one call against 4 chained R=1 o: {'bit-identical' if eq_o else 'DIFFERENT'}",
        flush=True,
    )
    for r in range(R - 1):
        sl = ttnn.to_torch(slots[r]).float().reshape(B, HV, K, V)
        eq_s = torch.equal(sl, states_d[r])
        print(
            f"verify slot {r} vs the state after step {r}: {'bit-identical' if eq_s else 'DIFFERENT'}",
            flush=True,
        )
    eq_last = torch.equal(got_sv, states_d[-1])
    print(
        f"verify final state vs decode: {'bit-identical' if eq_last else 'DIFFERENT'}",
        flush=True,
    )

    # Verify R = 1 explicitly
    ts_v1 = dev(s0, ttnn.float32, device)
    ov1 = gdn_verify.gated_delta_verify(
        dev(x[:, :1], ttnn.bfloat16, device),
        dev(ab[:, :1], ttnn.bfloat16, device),
        dev(ab[:, :1], ttnn.bfloat16, device),
        ts_v1,
        [],
        gate=dev(gate[:, :1], ttnn.bfloat16, device),
        **kw,
    )
    got_ov1 = ttnn.to_torch(ov1).float().reshape(B, 1, HV, V)
    print(gdn_scan.compare("verify R=1 sigmoid o", ref_o[:, :1], got_ov1)[0], flush=True)
    eq_v1 = torch.equal(got_ov1, outs_d[0])
    print(
        f"verify R=1 vs decode: {'bit-identical' if eq_v1 else 'DIFFERENT'}",
        flush=True,
    )


def main():
    device = ttnn.open_device(device_id=0)
    print(f"device open {time.strftime('%F %T %Z')}", flush=True)
    try:
        check_prefill(device)
        check_verify_and_decode(device)
    finally:
        ttnn.close_device(device)
        print(f"device closed {time.strftime('%F %T %Z')}", flush=True)


if __name__ == "__main__":
    import _verdict

    _verdict.watch()
    main()
    sys.exit(_verdict.finish("check_sigmoid_gate"))
