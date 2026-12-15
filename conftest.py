# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""pytest: the repository root on sys.path, hub/ left out, and one device for the session (the tests' `device`
argument)."""

import os
import sys
from pathlib import Path

import pytest

if not os.environ.get("TT_VISIBLE_DEVICES") and os.environ.get("TENSIX_DEVICE_ID"):
    os.environ["TT_VISIBLE_DEVICES"] = os.environ["TENSIX_DEVICE_ID"]

sys.path.insert(0, str(Path(__file__).resolve().parent))

# hub/ holds the Kernel Hub projects: their tests load a kernel-builder build through kernels.get_kernel and run from
# their own directories (hub/README.md), and their `tests` packages would collide here
collect_ignore = ["hub"]


@pytest.fixture(scope="session")
def device():
    import ttnn

    d = ttnn.open_device(device_id=0)
    yield d
    ttnn.close_device(d)
