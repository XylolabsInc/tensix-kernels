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
"""mhc: load the Hub package and inspect its 4-stream mHC entry points."""

from kernels import get_kernel

REPO = "Xylolabs/mhc-Tenstorrent-Tensix"
mhc = get_kernel(REPO, version=1, backend="cpu", trust_remote_code=[REPO])
print("mhc exports:", ", ".join(mhc.__all__))
