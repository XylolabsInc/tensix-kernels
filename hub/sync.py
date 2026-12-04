# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Copy the repository's packages into the Hugging Face kernel projects under hub/.

  python hub/sync.py           # write the copies
  python hub/sync.py --check   # exit 1 if a copy differs from what this script writes

Each project's Python package (hub/<kernel>/torch-ext/<module>/) holds a copy of the packages it runs in
`_tensix_kernels/`, with LICENSE and NOTICE as LICENSE.txt and NOTICE.txt (kernel-builder ships the files whose
extensions `pyext` in build.toml lists). The Python files are copied with two changes, so that the copy imports
only from itself: the line that puts the repository on sys.path is dropped, and the imports of the repository's
packages are made relative. The kernel sources and headers are copied as they are.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUB = ROOT / "hub"

COMMON = ["common/__init__.py", "common/source.py", "common/device.py", "common/kernels/dense_ops.h",
          "common/kernels/split.h"]
DENSE = ["dense_reader/__init__.py", "dense_reader/linear.py", "dense_reader/kernels"]
PROJECTS = {
    "dense-reader": COMMON + DENSE,
    "lm-head-topk": COMMON + DENSE + ["lm_head_topk/__init__.py", "lm_head_topk/lmhead.py",
                                      "lm_head_topk/head_pick.py", "lm_head_topk/kernels"],
    "moe": COMMON + ["moe/__init__.py", "moe/moe8.py", "moe/moe_grouped.py", "moe/kernels"],
}
TOP = {"LICENSE": "LICENSE.txt", "NOTICE": "NOTICE.txt"}

SYS_PATH = "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
IMPORT = re.compile(r"^from (common|dense_reader|lm_head_topk|moe)((?:\.\w+)?) import ", re.M)


def relative(text, name):
    """A package module's text with its repository imports made relative to the copy's root."""
    if SYS_PATH not in text and IMPORT.search(text):
        raise SystemExit(f"sync: {name} imports the repository's packages without the sys.path line")
    return IMPORT.sub(r"from ..\1\2 import ", text.replace(SYS_PATH, ""))


def files(kernel):
    """{path in the copy: text} for one project."""
    out = {}
    for entry in PROJECTS[kernel]:
        src = ROOT / entry
        for p in sorted(src.iterdir()) if src.is_dir() else [src]:
            rel = p.relative_to(ROOT).as_posix()
            text = p.read_text()
            out[f"_tensix_kernels/{rel}"] = relative(text, rel) if p.suffix == ".py" else text
    out["_tensix_kernels/__init__.py"] = (
        '# SPDX-License-Identifier: Apache-2.0\n# Copyright 2026 Xylolabs\n'
        '"""A copy of the tensix-kernels packages this kernel runs (written by hub/sync.py)."""\n'
    )
    for name, copy in TOP.items():
        out[copy] = (ROOT / name).read_text()
    return out


def main(check):
    stale = []
    for kernel in PROJECTS:
        module = kernel.replace("-", "_")
        base = HUB / kernel / "torch-ext" / module
        want = files(kernel)
        have = {p.relative_to(base).as_posix() for p in (base / "_tensix_kernels").rglob("*") if p.is_file()}
        have |= {p.name for p in base.iterdir() if p.is_file() and p.name.startswith(("LICENSE", "NOTICE"))}
        have = {p for p in have if "__pycache__" not in p}
        for rel in sorted(have - set(want)):
            stale.append(f"{kernel}: {rel} (not a copy)")
            if not check:
                (base / rel).unlink()
        for rel, text in want.items():
            dst = base / rel
            if not dst.exists() or dst.read_text() != text:
                stale.append(f"{kernel}: {rel}")
                if not check:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(text)
    for line in stale:
        print(("differs: " if check else "wrote: ") + line)
    if check and stale:
        return 1
    print(f"sync: {'checked' if check else 'synced'} {', '.join(PROJECTS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
