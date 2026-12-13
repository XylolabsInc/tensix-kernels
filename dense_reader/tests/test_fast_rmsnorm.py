# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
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


if __name__ == "__main__":
    sys.exit(main(globals()))
