# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Correctness of the 4-stream manifold Hyper-Connections kernels (mhc/mhc4.py) on a Tensix device or ttsim.

python -s mhc/tests/test_mhc.py [test names]
"""

import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.testing import check, main
from mhc import mhc4


def _bf16_dev(device, t, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(
        t.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )


def _block_float(t, dtype):
    h = ttnn.from_torch(t.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT)
    return ttnn.to_torch(h).float()


def _rmsnorm_ref(x, gamma, eps=1e-6):
    xd = x.to(torch.bfloat16).double()
    gd = gamma.to(torch.bfloat16).double()
    inv = torch.rsqrt((xd * xd).mean(dim=-1, keepdim=True) + eps)
    return (xd * inv * gd).float()


def test_mhc_pre_and_inject_pre(device):
    H = 2048
    g = torch.Generator().manual_seed(11)
    hyper = torch.randn(4, H, generator=g).to(torch.bfloat16)
    gamma = (1.0 + 0.2 * torch.randn(4, H, generator=g)).to(torch.bfloat16)
    branch_out = (torch.randn(1, H, generator=g) * 0.5).to(torch.bfloat16)
    inject_col = (0.5 + torch.rand(4, 1, generator=g)).to(torch.bfloat16)

    for h_mc in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
        th = _bf16_dev(device, hyper.reshape(1, 1, 4, H), h_mc)
        tg = _bf16_dev(device, gamma.reshape(1, 1, 4, H), ttnn.DRAM_MEMORY_CONFIG)
        tn = mhc4.mhc_pre(th, tg, eps=1e-6)
        got = ttnn.to_torch(tn).float().reshape(4, H)
        ref = _rmsnorm_ref(hyper, gamma, eps=1e-6)
        tag = "L1" if h_mc == ttnn.L1_MEMORY_CONFIG else "DRAM"
        check(f"mhc_pre ({tag}) H={H}", got, ref, rel=0.01, pcc=0.9999)

        tb = _bf16_dev(device, branch_out.reshape(1, 1, 1, H), ttnn.L1_MEMORY_CONFIG)
        ti = _bf16_dev(device, inject_col.reshape(1, 1, 4, 1), h_mc)
        th_out, tn_out = mhc4.mhc_inject_pre(th, tb, ti, tg, eps=1e-6, hyper_mem=h_mc)
        got_h = ttnn.to_torch(th_out).float().reshape(4, H)
        got_n = ttnn.to_torch(tn_out).float().reshape(4, H)
        ref_h = (hyper.double() + inject_col.double() @ branch_out.double()).float()
        ref_n = _rmsnorm_ref(ref_h.to(torch.bfloat16), gamma, eps=1e-6)
        check(f"mhc_inject_pre ({tag}) h_out", got_h, ref_h, rel=0.01, pcc=0.9999)
        check(f"mhc_inject_pre ({tag}) normed", got_n, ref_n, rel=0.01, pcc=0.9999)


def test_mhc_down_up_dtypes_and_modes(device):
    H, lowrank = 2048, 256
    g = torch.Generator().manual_seed(23)
    normed = (torch.randn(4, H, generator=g) * 0.5).to(torch.bfloat16)
    tnorm = _bf16_dev(device, normed.reshape(1, 1, 4, H), ttnn.L1_MEMORY_CONFIG)

    for dtype_name, dtype, rel_bar in (
        ("bf16", ttnn.bfloat16, 0.01),
        ("bfp8", ttnn.bfloat8_b, 0.01),
        ("bfp4", ttnn.bfloat4_b, 0.016),
    ):
        for use_combine in (True, False):
            nt_cols = lowrank + (32 if use_combine else 0)
            w_down_raw = torch.randn(4 * H, nt_cols, generator=g) * 0.08
            if use_combine:
                w_down_raw[:, lowrank + 4 :] = 0.0
            w_up_raw = torch.randn(lowrank, 4 * H, generator=g) * 0.05

            w_down_q = _block_float(w_down_raw, dtype)
            w_up_q = _block_float(w_up_raw, dtype)

            w_down_sk = mhc4.pack_w_down_splitk(device, w_down_raw, dtype, cores_per_bank=2)
            w_up_grp = mhc4.pack_w_up_grouped(device, w_up_raw, dtype)

            # Float64 reference on exact device-quantized weight values
            d_ref = normed.double().reshape(1, 4 * H) @ w_down_q.double()
            act_ref = torch.nn.functional.silu(d_ref[:, :lowrank] * 0.25)
            inj_ref = (
                (2.0 * torch.sigmoid(d_ref[:, lowrank : lowrank + 4] * 0.25)).T
                if use_combine
                else None
            )
            up_ref = (act_ref @ w_up_q.double()).reshape(4, H)
            mixed_ref = (
                0.25 * (torch.sigmoid(up_ref) * normed.double()).sum(dim=0, keepdim=True)
            ).float()

            inj_mc = ttnn.L1_MEMORY_CONFIG if dtype == ttnn.bfloat8_b else ttnn.DRAM_MEMORY_CONFIG
            t_act, t_inj = mhc4.mhc_down_mid(
                tnorm,
                w_down_sk,
                lowrank=lowrank,
                use_combine=use_combine,
                cores_per_bank=2,
                inject_mem=inj_mc,
            )
            got_act = ttnn.to_torch(t_act).float().reshape(1, lowrank)
            check(
                f"mhc_down_mid {dtype_name} comb={use_combine} act_lr",
                got_act,
                act_ref.float(),
                rel=rel_bar,
            )
            if use_combine:
                got_inj = ttnn.to_torch(t_inj).float().reshape(4, 1)
                check(
                    f"mhc_down_mid {dtype_name} inject_col", got_inj, inj_ref.float(), rel=rel_bar
                )
            else:
                assert t_inj is None

            t_mix_sep = mhc4.mhc_up_combine(
                t_act, tnorm, w_up_grp, lowrank=lowrank, cores_per_bank=2
            )
            got_mix_sep = ttnn.to_torch(t_mix_sep).float().reshape(1, H)
            check(
                f"mhc_up_combine {dtype_name} comb={use_combine} mixed",
                got_mix_sep,
                mixed_ref,
                rel=rel_bar,
            )

            for fpu_combine in (False, True):
                t_mix_f, t_inj_f = mhc4.mhc_down_up(
                    tnorm,
                    w_down_sk,
                    w_up_grp,
                    lowrank=lowrank,
                    use_combine=use_combine,
                    cores_per_bank=2,
                    fpu_combine=fpu_combine,
                    inject_mem=inj_mc,
                )
                got_mix_f = ttnn.to_torch(t_mix_f).float().reshape(1, H)
                tag = f"mhc_down_up {dtype_name} comb={use_combine} fpu={fpu_combine}"
                check(f"{tag} vs ref", got_mix_f, mixed_ref, rel=rel_bar, pcc=0.9999)
                if not fpu_combine:
                    check(f"{tag} vs split", got_mix_f, got_mix_sep, rel=0.005, pcc=0.99999)
                if use_combine:
                    got_inj_f = ttnn.to_torch(t_inj_f).float().reshape(4, 1)
                    check(f"{tag} inject_col", got_inj_f, inj_ref.float(), rel=rel_bar, pcc=0.9999)
                    ttnn.deallocate(t_inj_f)
                else:
                    assert t_inj_f is None
                ttnn.deallocate(t_mix_f)

            for tmp in (t_mix_sep, t_act, t_inj, w_down_sk, w_up_grp):
                if tmp is not None:
                    ttnn.deallocate(tmp)


if __name__ == "__main__":
    sys.exit(main(globals()))
