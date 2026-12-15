# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Correctness of moe_router_fused and append_shared_expert on a Tensix device or ttsim.

python -s moe/tests/test_router_fused.py [test names]
"""

import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.testing import check, main, same
from moe import moe8, router_fused


def _on_bfp4_grid(w):
    k, n = w.shape
    v = moe8.bfp4_values(moe8.bfp4_tiles(w))
    return torch.from_numpy(v.transpose(0, 2, 1, 3).reshape(k, n).copy())


def _alloc_out(device, k_eff, layout, mc):
    ids = ttnn.from_torch(
        torch.full((1, 1, 1, k_eff), 0x7777, dtype=torch.int16),
        dtype=ttnn.uint16,
        layout=layout,
        device=device,
        memory_config=mc,
    )
    w = ttnn.from_torch(
        torch.zeros(1, 1, 1, k_eff, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=layout,
        device=device,
        memory_config=mc,
    )
    return ids, w


def _run_router_case(device, E, H, k, seed, *, with_shared, layout, mc, ties=False, cpb=2):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(1, H, generator=g) * 0.5).to(torch.bfloat16)
    rw = (torch.randn(E, H, generator=g) * 0.1).to(torch.bfloat16)
    if ties:
        # Force exact ties across consecutive expert pairs
        rw[1::2] = rw[0::2]
    sg = (torch.randn(1, H, generator=g) * 0.1).to(torch.bfloat16) if with_shared else None

    w_sk = router_fused.pack_router_splitk(device, rw, sg, cores_per_bank=cpb)
    tx = ttnn.from_torch(
        x.reshape(1, 1, 1, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=mc,
    )
    k_eff = k + (1 if with_shared else 0)
    ids_out, w_out = _alloc_out(device, k_eff, layout, mc)
    slot_id = E if with_shared else None
    router_fused.moe_router_fused(
        tx, w_sk, ids_out, w_out, e=E, k=k, slot_id=slot_id, cores_per_bank=cpb
    )

    got_ids = ttnn.to_torch(ids_out).reshape(-1)[:k_eff].to(torch.int64) & 0xFFFF
    got_w = ttnn.to_torch(w_out).reshape(-1)[:k_eff].float()

    # Float64 reference
    logits = x.double() @ rw.double().T  # [1, E]
    ref_ids, ref_w = moe8.route_reference(logits.float(), k, kind="softmax")
    ref_ids = ref_ids.reshape(-1)
    ref_w = ref_w.reshape(-1).float()
    if with_shared:
        sh_logit = (x.double() @ sg.double().T).item()
        sh_w = torch.sigmoid(torch.tensor(sh_logit, dtype=torch.float64)).float()
        ref_ids = torch.cat([ref_ids, torch.tensor([E], dtype=torch.int64)])
        ref_w = torch.cat([ref_w, sh_w.reshape(1)])

    tag = (
        f"router E={E} H={H} k={k} shared={with_shared} "
        f"{'TILE' if layout == ttnn.TILE_LAYOUT else 'RM'} "
        f"{'L1' if mc == ttnn.L1_MEMORY_CONFIG else 'DRAM'}"
        f"{' ties' if ties else ''}"
    )
    same(f"{tag}: ids", got_ids, ref_ids)
    check(f"{tag}: weights", got_w, ref_w, rel=0.01, pcc=0.9999)


def test_router_fused_modes(device):
    # Standard Qwen4-like E=256 + shared (NT=9, SBW=3, NS=3), and E=128 without shared (NT=4)
    _run_router_case(
        device,
        256,
        2048,
        8,
        101,
        with_shared=True,
        layout=ttnn.TILE_LAYOUT,
        mc=ttnn.DRAM_MEMORY_CONFIG,
    )
    _run_router_case(
        device,
        256,
        2048,
        8,
        102,
        with_shared=True,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mc=ttnn.L1_MEMORY_CONFIG,
    )
    _run_router_case(
        device,
        128,
        1024,
        6,
        103,
        with_shared=False,
        layout=ttnn.TILE_LAYOUT,
        mc=ttnn.L1_MEMORY_CONFIG,
    )
    _run_router_case(
        device,
        128,
        1024,
        6,
        104,
        with_shared=False,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mc=ttnn.DRAM_MEMORY_CONFIG,
    )


def test_router_fused_ties(device):
    _run_router_case(
        device,
        128,
        512,
        8,
        201,
        with_shared=True,
        layout=ttnn.TILE_LAYOUT,
        mc=ttnn.L1_MEMORY_CONFIG,
        ties=True,
    )


def test_shared_expert_end_to_end(device):
    """append_shared_expert + moe_router_fused(slot_id=E) + moe8.gate_up/down at k + 1 against float64."""
    E, H, I, K = 32, 1024, 512, 4
    g = torch.Generator().manual_seed(301)
    gu_routed = torch.stack(
        [
            _on_bfp4_grid(torch.randn(H, 2 * I, generator=g) * 0.02).to(torch.bfloat16)
            for _ in range(E)
        ]
    )
    dn_routed = torch.stack(
        [_on_bfp4_grid(torch.randn(I, H, generator=g) * 0.02).to(torch.bfloat16) for _ in range(E)]
    )
    gu_sh = _on_bfp4_grid(torch.randn(H, 2 * I, generator=g) * 0.02).to(torch.bfloat16)
    dn_sh = _on_bfp4_grid(torch.randn(I, H, generator=g) * 0.02).to(torch.bfloat16)

    banks = moe8.dram_banks(device)
    cpb = moe8._clamp_cpb(device, banks, 2)
    host_base = moe8.pack_host(gu_routed, dn_routed, banks, cpb)
    host_ext = moe8.append_shared_expert(host_base, gu_sh, dn_sh)
    P = moe8.pack_upload(device, host_ext)

    rw = (torch.randn(E, H, generator=g) * 0.1).to(torch.bfloat16)
    sg = (torch.randn(1, H, generator=g) * 0.1).to(torch.bfloat16)
    w_sk = router_fused.pack_router_splitk(device, rw, sg, banks=banks, cores_per_bank=2)

    x = (torch.randn(1, H, generator=g) * 0.5).to(torch.bfloat16)
    tx = ttnn.from_torch(
        x.reshape(1, 1, 1, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ids_out, w_out = _alloc_out(device, K + 1, ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG)
    router_fused.moe_router_fused(
        tx, w_sk, ids_out, w_out, e=E, k=K, slot_id=E, banks=banks, cores_per_bank=2
    )

    th = moe8.gate_up(tx, P, ids_out, w_out, K + 1, act="silu", fidelity="hifi2")
    ty = moe8.down(th, P, ids_out, K + 1, fidelity="hifi2")
    got_y = ttnn.to_torch(ty).float().reshape(1, H)

    # Float64 reference: routed top-k + gated shared expert
    logits = x.double() @ rw.double().T
    ref_ids, ref_w = moe8.route_reference(logits.float(), K, kind="softmax")
    sh_gate = torch.sigmoid(x.double() @ sg.double().T).item()
    gu_all = torch.cat([gu_routed, gu_sh.unsqueeze(0)], dim=0)
    dn_all = torch.cat([dn_routed, dn_sh.unsqueeze(0)], dim=0)
    all_ids = ref_ids[0].tolist() + [E]
    all_w = ref_w[0].tolist() + [sh_gate]
    ref_y, _ = moe8.reference(x.float(), gu_all, dn_all, all_ids, all_w, act="silu")
    check("shared expert end-to-end y (k+1)", got_y, ref_y.float(), rel=0.016, pcc=0.9999)


if __name__ == "__main__":
    sys.exit(main(globals()))
