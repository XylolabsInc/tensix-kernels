# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The Hub cache keeps each file of a snapshot as a symlink into blobs/, so a package that resolves its own path
looks for its kernel sources beside the blobs."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAD = re.compile(r"__file__\)\.resolve\(\)\.parent\b(?!s)|(?:realpath|abspath)\(__file__")


def test_no_kernel_path_follows_symlinks():
    hits = [
        f"{p.relative_to(ROOT)}:{i}"
        for p in sorted(ROOT.glob("hub/*/torch-ext/**/*.py"))
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if BAD.search(line)
    ]
    assert not hits, hits
