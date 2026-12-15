# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device parity tests for mhc/mega.py on Wormhole / Blackhole (or ttsim)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ttnn = pytest.importorskip("ttnn")

from mhc import mega  # noqa: E402


def _ref_mhc_mega(hyper, gamma, w_down, w_up, w_combine=None, branch=None, inj_in=None,
                  router=None, gate=None, k=4, eps=1e-6):
    h_in = hyper.float()
    if branch is not None and inj_in is not None:
        h_out = h_in + inj_in.float() @ branch.float()
    else:
        h_out = h_in
    r = torch.rsqrt(h_out.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = h_out * r * gamma.float()
    flat = normed.reshape(1, -1)
    act = torch.nn.functional.silu((flat @ w_down.float()) * 0.25)
    up = torch.sigmoid(act @ w_up.float()).reshape(4, -1)
    mixed = (up * normed).mean(dim=0, keepdim=True)
    next_inj = None
    if w_combine is not None:
        next_inj = (2.0 * torch.sigmoid((flat @ w_combine.float()) * 0.25)).reshape(4, 1)
    r_ids = r_w = sg = None
    if router is not None and gate is not None:
        logits = (mixed @ router.float().T).reshape(-1)
        top_v, top_i = torch.topk(logits, k=k, largest=True, sorted=True)
        r_w = torch.softmax(top_v, dim=-1)
        r_ids = top_i
        sg = torch.sigmoid((mixed @ gate.float().reshape(-1, 1)).reshape(-1))
    return mixed, next_inj, h_out, r_ids, r_w, sg


@pytest.mark.parametrize("has_inject,has_router", [(False, False), (True, True)])
def test_mhc_mega_matches_reference(device, has_inject, has_router):
    torch.manual_seed(77 + int(has_inject) * 5 + int(has_router) * 11)
    H, LR, E, K = 1024, 256, 128, 4
    eps = 1e-6

    hyper_h = torch.randn(4, H, dtype=torch.bfloat16) * 0.5
    gamma_h = torch.randn(4, H, dtype=torch.bfloat16) * 0.2 + 1.0
    w_down_h = torch.randn(4 * H, LR, dtype=torch.bfloat16) * 0.05
    w_up_h = torch.randn(LR, 4 * H, dtype=torch.bfloat16) * 0.05
    w_comb_h = torch.randn(4 * H, 4, dtype=torch.bfloat16) * 0.05
    branch_h = torch.randn(1, H, dtype=torch.bfloat16) * 0.3 if has_inject else None
    inj_in_h = torch.rand(4, 1, dtype=torch.bfloat16) * 1.5 if has_inject else None
    router_h = torch.randn(E, H, dtype=torch.bfloat16) * 0.08 if has_router else None
    gate_h = torch.randn(1, H, dtype=torch.bfloat16) * 0.08 if has_router else None

    mixed_ref, inj_ref, hout_ref, rids_ref, rw_ref, sg_ref = _ref_mhc_mega(
        hyper_h, gamma_h, w_down_h, w_up_h, w_comb_h,
        branch=branch_h, inj_in=inj_in_h, router=router_h, gate=gate_h, k=K, eps=eps,
    )

    hyper_t = ttnn.from_torch(
        hyper_h.reshape(1, 1, 4, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    gamma_t = mega.pack_gamma_mega(device, gamma_h.reshape(1, 1, 4, H), compact=True)
    wd_t = mega.pack_w_down_mega(device, w_down_h, w_comb_h, dtype=ttnn.bfloat16, cores_per_bank=2)
    wu_t = mega.pack_w_up_mega(device, w_up_h, dtype=ttnn.bfloat16)
    branch_t = (
        ttnn.from_torch(
            branch_h.reshape(1, 1, 1, H), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if has_inject
        else None
    )
    inj_in_t = (
        ttnn.from_torch(
            inj_in_h.reshape(1, 1, 4, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        if has_inject
        else None
    )
    router_t = (
        mega.pack_router_mega(device, router_h, gate_h, dtype=ttnn.bfloat16, cores_per_bank=2)
        if has_router
        else None
    )
    ids_t = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, K + 1]), ttnn.uint16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        if has_router
        else None
    )
    w_t = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, K + 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        if has_router
        else None
    )

    try:
        mixed_t, next_inj_t, h_out_t = mega.mhc_mega_op(
            hyper_t,
            gamma_t,
            wd_t,
            wu_t,
            branch_out=branch_t,
            inject_col=inj_in_t,
            use_combine=True,
            eps=eps,
            lowrank=LR,
            router_sk=router_t,
            ids_out=ids_t,
            w_out=w_t,
            router_e=E,
            router_k=K,
            router_slot_id=E,
            cores_per_bank=2,
            pack128=True,
            dual_noc_comm=True,
            fast_topk=2,
            live_face=True,
            local_const=True,
            live_out=True,
        )

        mixed_got = ttnn.to_torch(mixed_t)[0, 0, 0, :H].float()
        inj_got = ttnn.to_torch(next_inj_t)[0, 0, :4, 0].float()
        pcc_m = torch.corrcoef(torch.stack([mixed_got, mixed_ref.reshape(-1)]))[0, 1].item()
        assert pcc_m > 0.9999, f"mixed PCC={pcc_m}"
        assert (inj_got - inj_ref.reshape(-1)).abs().max().item() < 0.03

        if has_inject:
            hout_got = ttnn.to_torch(h_out_t)[0, 0, :4, :H].float()
            pcc_h = torch.corrcoef(torch.stack([hout_got.flatten(), hout_ref.flatten()]))[0, 1].item()
            assert pcc_h > 0.9999, f"h_out PCC={pcc_h}"

        if has_router:
            ids_got = ttnn.to_torch(ids_t)[0, 0, 0, : K + 1].to(torch.int64)
            w_got = ttnn.to_torch(w_t)[0, 0, 0, : K + 1].float()
            assert int(ids_got[K].item()) == E
            assert torch.equal(ids_got[:K], rids_ref), f"router ids {ids_got[:K]} != {rids_ref}"
            assert (w_got[:K] - rw_ref).abs().max().item() < 0.02
            assert abs(w_got[K].item() - sg_ref.item()) < 0.02

        for t in (mixed_t, next_inj_t, h_out_t):
            if t is not None:
                ttnn.deallocate(t)
    finally:
        for t in (hyper_t, gamma_t, wd_t, wu_t, branch_t, inj_in_t, router_t, ids_t, w_t):
            if t is not None:
                ttnn.deallocate(t)
