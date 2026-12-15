# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for Wave 5 split-fold GDN plans and multi-chip FastHead pick merge."""

import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "gated_delta", ROOT / "lm_head_topk"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _order32(val: float) -> int:
    b = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (b & 0x7FFFFFFF) == 0:
        b = 0
    if (b & 0x7F800000) == 0x7F800000 and (b & 0x007FFFFF) != 0:
        return 0xFFFFFFFF
    return (~b & 0xFFFFFFFF) if (b & 0x80000000) else (b | 0x80000000)


def test_gdn_split_fold_plan_and_chans_g2_and_g3(monkeypatch):
    import gdn_verify

    monkeypatch.setattr(gdn_verify.ttnn, "CoreCoord", lambda x, y: SimpleNamespace(x=x, y=y))

    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10)
    )
    # G=2 (H=16, HV=32, K=V=128 -> kt=vt=4)
    assert gdn_verify._can_split_fold(dev, 32, 2, 4, 4) is True
    plan = gdn_verify._fold_cores_split(dev, 32)
    assert len(plan) == 32
    assert all(nh == 1 for _, _, nh in plan)
    assert [h0 for _, h0, _ in plan] == list(range(32))
    # Row-major across all 11 columns
    assert (plan[0][0].x, plan[0][0].y) == (0, 0)
    assert (plan[10][0].x, plan[10][0].y) == (10, 0)
    assert (plan[11][0].x, plan[11][0].y) == (0, 1)

    cols = (0, 16 * 4, 32 * 4)
    chans = gdn_verify._fold_chans(plan, 16, 32, 4, 4, cols)
    assert len(chans) == 32
    for hv in range(32):
        hk = hv // 2
        expected = (
            list(range(hk * 4, (hk + 1) * 4))
            + list(range(64 + hk * 4, 64 + (hk + 1) * 4))
            + list(range(128 + hv * 4, 128 + (hv + 1) * 4))
        )
        assert chans[hv] == expected
    # Adjacent heads hv=2*hk and hv=2*hk+1 share identical q/k channels and distinct v channels
    assert chans[0][:8] == chans[1][:8]
    assert chans[0][8:] != chans[1][8:]

    # G=3 (H=16, HV=48, K=V=128)
    assert gdn_verify._can_split_fold(dev, 48, 3, 4, 4) is True
    plan3 = gdn_verify._fold_cores_split(dev, 48)
    chans3 = gdn_verify._fold_chans(plan3, 16, 48, 4, 4, cols)
    assert len(chans3) == 48
    assert chans3[0][:8] == chans3[1][:8] == chans3[2][:8]
    assert chans3[3][:8] != chans3[2][:8]


def test_gdn_split_fold_env_toggle(monkeypatch):
    import gdn_verify

    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10)
    )
    monkeypatch.setenv("GDN_FOLD_SPLIT", "0")
    assert gdn_verify._can_split_fold(dev, 32, 2, 4, 4) is False
    monkeypatch.setenv("GDN_FOLD_SPLIT", "1")
    assert gdn_verify._can_split_fold(dev, 32, 2, 4, 4) is True
    # Grid too small falls back cleanly
    small = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=4, y=4)
    )
    assert gdn_verify._can_split_fold(small, 32, 2, 4, 4) is False


def test_merge_shard_picks_order_and_tiebreak():
    from lm_head_topk import head_pick

    shard_v = 131072
    # Negative, zero, positive, NaN, and exact tie across 2 shards
    s0 = (
        torch.tensor([10, 5, 7, 100, 3], dtype=torch.int64),
        torch.tensor([10, 5, 7, 100, 3], dtype=torch.int64),
        torch.tensor([16, 16, 16, 16, 0], dtype=torch.int64),
        torch.tensor(
            [_order32(-2.5), _order32(1.25), _order32(3.5), _order32(1.0), 0],
            dtype=torch.int64,
        ),
    )
    s1 = (
        torch.tensor([20, 1, 2, 4, 9], dtype=torch.int64),
        torch.tensor([20, 1, 2, 4, 9], dtype=torch.int64),
        torch.tensor([16, 16, 16, 16, 16], dtype=torch.int64),
        torch.tensor(
            [_order32(-1.25), _order32(1.25), _order32(float("nan")), _order32(-0.0), _order32(-5.0)],
            dtype=torch.int64,
        ),
    )
    tok, best, cnt = head_pick.merge_shard_picks([s0, s1], shard_v)
    # row 0: -1.25 > -2.5 -> shard 1 id 20
    # row 1: tie 1.25 == 1.25 -> lowest global id -> shard 0 id 5
    # row 2: NaN > 3.5 -> shard 1 id 2
    # row 3: 1.0 > -0.0 -> shard 0 id 100
    # row 4: shard 0 empty (cnt=0) -> shard 1 id 9
    assert tok.tolist() == [shard_v + 20, 5, shard_v + 2, 100, shard_v + 9]
    assert best.tolist() == [shard_v + 20, 5, shard_v + 2, 100, shard_v + 9]
    assert cnt.tolist() == [32, 32, 32, 32, 16]
