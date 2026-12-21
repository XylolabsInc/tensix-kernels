# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device correctness of dense_reader/fast_linear.py's residual paths against torch.

  python -s dense_reader/tests/test_fast_linear.py [test names]     # or, with pytest: pytest -s dense_reader/tests

Reference: x rounded to bf16 times the packed weight's own values (unpack_weight), plus both residuals, in float64.
Bars as in test_dense_reader.py: relative Frobenius error below 1 % and PCC above 0.9999 for bf16 outputs.
"""

import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.testing import check, main  # noqa: E402
from dense_reader import fast_linear as fl  # noqa: E402


def _upload(device, t):
    return ttnn.from_torch(
        t.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def test_residual2_kept_for_every_row_count(device):
    """y = x @ W + residual + residual2 for decode rows (1) and prompt rows (64, 96: mt >= 2, kt >= 2)."""
    g = torch.Generator().manual_seed(23)
    n, k = 512, 1024
    w = torch.randn(n, k, generator=g) * 0.02
    packed = fl.pack_weight(device, w, ttnn.bfloat8_b)
    wk = fl.unpack_weight(packed).double().T
    for m in (1, 64, 96):
        x = torch.randn(1, 1, m, k, generator=g).to(torch.bfloat16)
        r1 = torch.randn(1, 1, m, n, generator=g).to(torch.bfloat16)
        r2 = (torch.randn(1, 1, m, n, generator=g) * 4.0).to(torch.bfloat16)
        tx, t1, t2 = _upload(device, x), _upload(device, r1), _upload(device, r2)
        y = fl.matmul(tx, packed, residual=t1, residual2=t2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        got = ttnn.to_torch(y).float().reshape(m, -1)[:, :n]
        ref = x.reshape(m, k).double() @ wk + r1.reshape(m, n).double() + r2.reshape(m, n).double()
        check(f"residual2 m={m}", got, ref.float())
        for t in (tx, t1, t2, y):
            ttnn.deallocate(t)
    ttnn.deallocate(packed["w"])


if __name__ == "__main__":
    sys.exit(main(globals()))
