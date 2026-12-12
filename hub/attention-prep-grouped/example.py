# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "kernels",
#     "torch",
#     "ttnn==0.83.0",
# ]
# ///
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""attention-prep-grouped: load the Hub package and inspect its entry points."""

from kernels import get_kernel

REPO = "Xylolabs/attention-prep-grouped"
attn = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])
print("attention-prep-grouped exports:", ", ".join(attn.__all__))
