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
"""attention-prep-grouped: load the Hub package and inspect its entry points."""

from kernels import get_kernel

REPO = "Xylolabs/attention-prep-grouped-Tenstorrent-Tensix"
attn = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])
print("attention-prep-grouped exports:", ", ".join(attn.__all__))
