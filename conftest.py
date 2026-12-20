# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""pytest: the repository root on sys.path, hub/ left out, and one device for the session (the tests' `device`
argument)."""

import os
import sys
from enum import Enum
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

if not os.environ.get("TT_VISIBLE_DEVICES") and os.environ.get("TENSIX_DEVICE_ID"):
    os.environ["TT_VISIBLE_DEVICES"] = os.environ["TENSIX_DEVICE_ID"]

sys.path.insert(0, str(Path(__file__).resolve().parent))

# hub/ holds the Kernel Hub projects: their tests load a kernel-builder build through kernels.get_kernel and run from
# their own directories (hub/README.md), and their `tests` packages would collide here
collect_ignore = ["hub"]


def pytest_addoption(parser):
    parser.addoption("--host-only", action="store_true", help="run without opening a device")


def pytest_configure(config):
    if not config.getoption("--host-only") or find_spec("ttnn") is not None:
        return
    # The host packers use dtype tags and construct sharding descriptors. No compute or I/O
    # is emulated here. Tests that inspect an upload must explicitly install their own spy.
    module = ModuleType("ttnn")
    module.DataType = Enum("DataType", "bfloat4_b bfloat8_b bfloat16 float32 uint8 uint32 int32")
    for dtype in module.DataType:
        setattr(module, dtype.name, dtype)
    for name in (
        "ROW_MAJOR_LAYOUT", "TILE_LAYOUT", "DRAM_MEMORY_CONFIG", "L1_MEMORY_CONFIG",
    ):
        setattr(module, name, name)
    module.MathFidelity = SimpleNamespace(LoFi=0, HiFi2=2, HiFi3=3, HiFi4=4)
    module.UnpackToDestMode = SimpleNamespace(Default=0, UnpackToDestFp32=1)
    module.BufferType = SimpleNamespace(DRAM="dram", L1="l1")
    module.ShardOrientation = SimpleNamespace(ROW_MAJOR="row")
    module.TensorMemoryLayout = SimpleNamespace(WIDTH_SHARDED="width", INTERLEAVED="interleaved")
    module.CoreCoord = module.CoreRange = module.ShardSpec = module.MemoryConfig = lambda *args: args
    module.CoreRangeSet = frozenset
    for name in (
        "from_torch", "ShardTensorToMesh", "ReplicateTensorToMesh",
        "MeshShape", "PlacementShard", "TensorTopology",
    ):
        setattr(module, name, None)
    sys.modules["ttnn"] = module
    config.add_cleanup(lambda: sys.modules.pop("ttnn", None))


@pytest.fixture(scope="session")
def device(request):
    if request.config.getoption("--host-only"):
        pytest.skip("requires a device (--host-only)")
    import ttnn

    d = ttnn.open_device(device_id=0)
    yield d
    ttnn.close_device(d)
