# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Exercise the Hub Torch extension with its vendored imports and kernels."""

import torch

import gated_delta


def test_packaged_mamba(monkeypatch):
    for knob in ("MAMBA2_SCAN_DST", "MAMBA2_SCAN_F32S", "MAMBA2_DN_INP32"):
        monkeypatch.setenv(knob, "unused-value")
    import ttnn
    from gated_delta._tensix_kernels.gated_delta import mamba2, mamba2_scan

    assert callable(mamba2.Mamba2Mixer)
    assert mamba2_scan.__package__ == "gated_delta._tensix_kernels.gated_delta"
    device = gated_delta.open_device()
    try:
        rng = torch.Generator().manual_seed(385)
        rows = 33

        def rand(width):
            return (torch.randn((1, rows, width), generator=rng) * 0.12).bfloat16()

        x, b, c, dt = (rand(w) for w in (128, 32, 32, 2))
        a, bias, skip = [-0.2, -0.4], [-1.0, -0.5], [0.3, 0.4]
        device_inputs = [
            ttnn.from_torch(t, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
            for t in (x, b, c, dt)
        ]
        y, state = gated_delta.mamba2_scan(
            *device_inputs, num_heads=1, num_v_heads=2, head_k_dim=32, head_v_dim=64,
            raw_gates=(a, bias), ssm_d=skip, out_dtype=ttnn.float32,
        )
        reference = mamba2_scan.torch_recurrent(
            x.reshape(1, rows, 2, 64), b.unsqueeze(-2), c.unsqueeze(-2), dt,
            torch.tensor(a), torch.tensor(bias), torch.tensor(skip),
        )
        for result, expected in zip((y, state), reference, strict=True):
            actual = ttnn.to_torch(result).double().reshape(expected.shape)
            assert torch.isfinite(actual).all()
            assert (actual - expected).norm() <= 0.005 * expected.norm()
    finally:
        gated_delta.close_device(device)
