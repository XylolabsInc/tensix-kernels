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
"""mhc: load the Hub package and inspect its 4-stream mHC entry points."""

from kernels import get_kernel

REPO = "Xylolabs/mhc"
mhc = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])
print("mhc exports:", ", ".join(mhc.__all__))
