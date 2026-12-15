# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""prefill_glu: a SwiGLU MLP's gate and up projections for 128 prompt rows in one call (bfloat8_b weights, exact
mode), against the stock TT-NN chain (two ttnn.linear calls and ttnn.mul with a SILU pre-activation) word for word and
against a float64 reference.

  python -s examples/prefill_glu_example.py
"""

import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prefill_glu import glu_matmul as gm  # noqa: E402

M, K, N = 128, 512, 1024
device = ttnn.open_device(device_id=0)
try:
    torch.manual_seed(0)
    x = torch.randn(M, K).to(torch.bfloat16)

    def dev(t, dtype):
        return ttnn.from_torch(t.reshape(1, 1, *t.shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    tx = dev(x, ttnn.bfloat16)
    tg, tu = dev(torch.randn(K, N) * 0.02, ttnn.bfloat8_b), dev(torch.randn(K, N) * 0.02, ttnn.bfloat8_b)
    # the 2-D multicast config stock ttnn.linear takes for [128, 512] x [512, 1024] on an 8 x 4 grid
    pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(8, 4), in0_block_w=4, out_subblock_h=1, out_subblock_w=2, out_block_h=1,
        out_block_w=4, per_core_M=1, per_core_N=4, transpose_mcast=False, fused_activation=None,
    )
    cc = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)
    gm.glu_matmul(tx, tg, tu, out, 0, act="silu", program_config=pc, compute_kernel_config=cc)
    _, _, hs = gm.stock(tx, tg, tu, act="silu", program_config=pc, compute_kernel_config=cc)
    h, ref_h = ttnn.to_torch(out).reshape(M, N), ttnn.to_torch(hs).reshape(M, N)
    same = gm.words_equal(h, ref_h)
    ref = gm.reference(x, ttnn.to_torch(tg).reshape(K, N), ttnn.to_torch(tu).reshape(K, N), "silu")
    rel = ((h.double() - ref).norm() / ref.norm()).item()
    print(f"prefill_glu example: h {'equal' if same else 'NOT equal'} word for word to the stock chain, relative error "
          f"{100 * rel:.3f} % against float64")
    assert same and rel < 0.01, (same, rel)
finally:
    ttnn.close_device(device)
