# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device correctness tests for dense_reader/fast_rmsnorm.py, including fused residual + post-scalar."""

import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.testing import check, main  # noqa: E402
from dense_reader import fast_rmsnorm as fr  # noqa: E402


def _norm_weight(device, w):
    return ttnn.as_tensor(
        w.to(torch.bfloat16).reshape(1, 1, w.numel() // 32, 32).contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _ref_rmsnorm(x, w, eps):
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()


def test_residual_and_post_scalar_fp32(device):
    """Fused residual + scalar must compute (rmsnorm(x) + residual) * scalar in FP32."""
    g = torch.Generator().manual_seed(11)
    eps = 1e-6
    for k, scalar in ((1536, 0.0209), (3840, 0.3105)):
        x = torch.randn(1, 1, 1, k, generator=g).to(torch.bfloat16)
        w = torch.randn(k, generator=g).to(torch.bfloat16)
        res = (torch.randn(1, 1, 1, k, generator=g) * 5.0).float()
        ref = (_ref_rmsnorm(x, w, eps) + res) * scalar

        tx = ttnn.as_tensor(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        tw = _norm_weight(device, w)
        tr = ttnn.as_tensor(
            res, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        out = fr.rms_norm(tx, tw, eps, memory_config=ttnn.L1_MEMORY_CONFIG, residual=tr, scalar=scalar)
        got = ttnn.to_torch(out).float()[0, 0, 0, :k]
        check(f"fp32 residual+scalar k={k}", got, ref[0, 0, 0], rel=1e-3, pcc=0.99999)
        for t in (tx, tw, tr, out):
            ttnn.deallocate(t)


def test_residual_and_post_scalar_bf16(device):
    """BF16 residual + scalar must apply scalar after adding residual and round to nearest BF16."""
    g = torch.Generator().manual_seed(19)
    eps = 1e-6
    for k, scalar in ((1536, 0.2354), (2048, 0.5039)):
        x = torch.randn(1, 1, 1, k, generator=g).to(torch.bfloat16)
        w = torch.randn(k, generator=g).to(torch.bfloat16)
        res = (torch.randn(1, 1, 1, k, generator=g) * 4.0).to(torch.bfloat16)
        ref = ((_ref_rmsnorm(x, w, eps).to(torch.bfloat16).float() + res.float()).to(torch.bfloat16).float() * scalar).to(
            torch.bfloat16
        )

        tx = ttnn.as_tensor(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        tw = _norm_weight(device, w)
        tr = ttnn.as_tensor(
            res, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        out = fr.rms_norm(tx, tw, eps, memory_config=ttnn.L1_MEMORY_CONFIG, residual=tr, scalar=scalar)
        got = ttnn.to_torch(out).float()[0, 0, 0, :k]
        check(f"bf16 residual+scalar k={k}", got, ref.float()[0, 0, 0], rel=1e-2, pcc=0.9999)
        for t in (tx, tw, tr, out):
            ttnn.deallocate(t)


def test_add_rms_norm_scalar_and_round(device):
    """Fused add_rms_norm must match bf16(x + add_in) and scaled RMSNorm of that sum."""
    g = torch.Generator().manual_seed(29)
    eps = 1e-6
    for k, scalar in ((1536, 1.0), (2048, 0.5)):
        x = torch.randn(1, 1, 1, k, generator=g).to(torch.bfloat16)
        add_in = torch.randn(1, 1, 1, k, generator=g).to(torch.bfloat16)
        w = torch.randn(k, generator=g).to(torch.bfloat16)
        s_ref = (x.float() + add_in.float()).to(torch.bfloat16)
        y_ref = (_ref_rmsnorm(s_ref, w, eps) * scalar).to(torch.bfloat16)

        tx = ttnn.as_tensor(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        ta = ttnn.as_tensor(
            add_in, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        tw = _norm_weight(device, w)
        y_out, s_out = fr.add_rms_norm(tx, ta, tw, eps, memory_config=ttnn.L1_MEMORY_CONFIG, scalar=scalar)
        check(f"add_rms_norm sum k={k}", ttnn.to_torch(s_out).float()[0, 0, 0, :k], s_ref.float()[0, 0, 0], rel=0.01, pcc=0.9999)
        check(f"add_rms_norm out k={k}", ttnn.to_torch(y_out).float()[0, 0, 0, :k], y_ref.float()[0, 0, 0], rel=0.01, pcc=0.9999)
        for t in (tx, ta, tw, y_out, s_out):
            ttnn.deallocate(t)


def test_dram_out_written_and_l1_untouched(device):
    """out= DRAM tensors (with the default L1 memory_config) must be written in DRAM; an L1 sentinel stays intact."""
    g = torch.Generator().manual_seed(37)
    eps = 1e-6
    for k in (2048, 5120):
        x = torch.randn(1, 1, 1, k, generator=g).to(torch.bfloat16)
        w = torch.randn(k, generator=g).to(torch.bfloat16)
        ref = _ref_rmsnorm(x, w, eps).to(torch.bfloat16)
        pattern = torch.full((1, 1, 32, 4096), 7.0, dtype=torch.bfloat16)

        sentinel = ttnn.as_tensor(
            pattern, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        tx = ttnn.as_tensor(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        )
        tw = _norm_weight(device, w)
        out = ttnn.as_tensor(
            torch.full((1, 1, 1, k), 7.0, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        got_t = fr.rms_norm(tx, tw, eps, out=out)
        check(f"dram out= k={k}", ttnn.to_torch(out).float()[0, 0, 0, :k], ref.float()[0, 0, 0], rel=1e-2, pcc=0.9999)
        assert got_t.memory_config().buffer_type == ttnn.BufferType.DRAM
        assert torch.equal(ttnn.to_torch(sentinel), pattern), f"k={k}: L1 sentinel changed"
        y = fr.rms_norm(tx, tw, eps, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert y.memory_config().buffer_type == ttnn.BufferType.DRAM
        check(f"dram memory_config k={k}", ttnn.to_torch(y).float()[0, 0, 0, :k], ref.float()[0, 0, 0], rel=1e-2, pcc=0.9999)
        assert torch.equal(ttnn.to_torch(sentinel), pattern), f"k={k}: L1 sentinel changed"
        for t in (sentinel, tx, tw, out, y):
            ttnn.deallocate(t)


def _pack_dense_bf16(x_1k):
    """Pack [1, 1, 1, K] BF16 vector into dense [1, 1, 32, NP*32] BF16 tensor (row r of tile p = tile p*32+r)."""
    k = x_1k.shape[-1]
    kt = k // 32
    np_cnt = (kt + 31) // 32
    out = torch.zeros((1, 1, 32, np_cnt * 32), dtype=torch.bfloat16)
    flat = x_1k.reshape(kt, 32)
    for t in range(kt):
        p, r = divmod(t, 32)
        out[0, 0, r, p * 32 : (p + 1) * 32] = flat[t]
    return out


def _unpack_dense_bf16(d_t, k):
    kt = k // 32
    np_cnt = (kt + 31) // 32
    raw = d_t.reshape(32, np_cnt * 32)
    out = torch.empty((kt, 32), dtype=torch.bfloat16)
    for t in range(kt):
        p, r = divmod(t, 32)
        out[t] = raw[r, p * 32 : (p + 1) * 32]
    return out.reshape(1, 1, 1, k)


def test_dense_add_rmsnorm_1rank_and_2rank(device):
    """1-rank dense_add_rmsnorm and 2-rank reduce2_add_rmsnorm must match exact BF16 sum + RMSNorm."""
    g = torch.Generator().manual_seed(41)
    eps = 1e-5
    for k in (2688, 2880, 3840):
        y0 = (torch.randn(1, 1, 1, k, generator=g) * 0.5).to(torch.bfloat16)
        y1 = (torch.randn(1, 1, 1, k, generator=g) * 0.5).to(torch.bfloat16)
        x = (torch.randn(1, 1, 1, k, generator=g) * 0.5).to(torch.bfloat16)
        w = (torch.randn(k, generator=g) * 0.5 + 1.0).to(torch.bfloat16)
        tw = _norm_weight(device, w)

        # 1-rank: both sparse x and dense x
        y0_d = _pack_dense_bf16(y0)
        x_d = _pack_dense_bf16(x)
        s1_ref = (y0.float() + x.float()).to(torch.bfloat16)
        h1_ref = _ref_rmsnorm(s1_ref, w, eps).to(torch.bfloat16)
        for dense_x_in in (False, True):
            ty = ttnn.as_tensor(y0_d, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
            tx = ttnn.as_tensor(x_d if dense_x_in else x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
            ox, oh = fr.dense_add_rmsnorm(ty, tx, tw, eps, memory_config=ttnn.L1_MEMORY_CONFIG, dense_x_out=True)
            got_x = _unpack_dense_bf16(ttnn.to_torch(ox).to(torch.bfloat16), k)
            got_h = ttnn.to_torch(oh).float()[0, 0, 0, :k]
            ulp1 = (got_x[0, 0, 0].view(torch.uint16).int() - s1_ref[0, 0, 0].view(torch.uint16).int()).abs().max().item()
            assert ulp1 <= 1, f"dense_add_rmsnorm x k={k} dx={dense_x_in} max_ulp={ulp1}"
            check(f"dense_add_rmsnorm x k={k} dx={dense_x_in}", got_x.float()[0, 0, 0], s1_ref.float()[0, 0, 0], rel=0.005, pcc=0.99999)
            check(f"dense_add_rmsnorm h k={k} dx={dense_x_in}", got_h, h1_ref.float()[0, 0, 0], rel=1e-2, pcc=0.9999)
            for t in (ty, tx, ox, oh):
                ttnn.deallocate(t)

        # 2-rank: dense y0|y1 + dense x
        y2_d = torch.cat([y0_d, _pack_dense_bf16(y1)], dim=-1)
        s2_mid = (y0.float() + y1.float()).to(torch.bfloat16)
        s2_ref = (s2_mid.float() + x.float()).to(torch.bfloat16)
        h2_ref = _ref_rmsnorm(s2_ref, w, eps).to(torch.bfloat16)
        ty2 = ttnn.as_tensor(y2_d, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
        tx2 = ttnn.as_tensor(x_d, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
        ox2, oh2 = fr.reduce2_add_rmsnorm(ty2, tx2, tw, eps, memory_config=ttnn.L1_MEMORY_CONFIG, dense_in=True, dense_x_out=True)
        got_x2 = _unpack_dense_bf16(ttnn.to_torch(ox2).to(torch.bfloat16), k)
        got_h2 = ttnn.to_torch(oh2).float()[0, 0, 0, :k]
        check(f"reduce2_add_rmsnorm x k={k}", got_x2.float()[0, 0, 0], s2_ref.float()[0, 0, 0], rel=0.005, pcc=0.99999)
        check(f"reduce2_add_rmsnorm h k={k}", got_h2, h2_ref.float()[0, 0, 0], rel=1e-2, pcc=0.9999)
        for t in (ty2, tx2, ox2, oh2, tw):
            ttnn.deallocate(t)


if __name__ == "__main__":
    sys.exit(main(globals()))
