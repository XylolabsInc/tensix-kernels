# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "kernels",
#     "torch",
#     "ttnn==0.83.0",
# ]
# ///
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""dense-reader: one token through a bfloat8_b matmul on a Tensix device (or ttsim), against torch.

  python example.py      # before the kernel is on the Hub: LOCAL_KERNELS=Xylolabs/dense-reader-Tenstorrent-Tensix=build python example.py
"""

import torch
from kernels import get_kernel

REPO = "Xylolabs/dense-reader-Tenstorrent-Tensix"
# kernels 0.19 and later load a kernel of an untrusted Hub publisher only when trust_remote_code names it
dense_reader = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])

device = dense_reader.open_device(0)
try:
    g = torch.Generator().manual_seed(0)
    w = torch.randn(2048, 1024, generator=g) * 0.02  # [out, in], torch.nn.Linear's layout
    x = torch.randn(1, 1024, generator=g)
    weight = dense_reader.prepare_weight(device, w, "bfloat8_b")
    y = dense_reader.linear(x, weight, fidelity="hifi4")  # [1, 2048] bf16
    ref = dense_reader.reference(x, weight)  # float64: x in bf16 times the weight's bfloat8_b values
    rel = ((y.double() - ref).norm() / ref.norm()).item()
    print(f"dense-reader example: y = x @ W^T for one token, relative error {100 * rel:.3f} % against torch")
    assert rel < 0.01, rel
    weight.deallocate()
finally:
    dense_reader.close_device(device)
