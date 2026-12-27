# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Copy the repository's packages into the Hugging Face kernel projects under hub/.

  python hub/sync.py           # write the copies
  python hub/sync.py --check   # exit 1 if a copy differs from what this script writes

Each project's Python package (hub/<kernel>/torch-ext/<module>/) holds a copy of the packages it runs in
`_tensix_kernels/`, with LICENSE and NOTICE as LICENSE.txt and NOTICE.txt (kernel-builder ships the files whose
extensions `pyext` in build.toml lists). The Python files are copied with two changes, so that the copy imports
only from itself: the line that puts the repository on sys.path is dropped, and the imports of the repository's
packages are made relative. The kernel sources and headers are copied as they are.
"""

import os
import re
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ROOT = Path(__file__).resolve().parents[1]
HUB = ROOT / "hub"
IGNORE_PATTERNS = ["**/__pycache__", "**/__pycache__/**", "*.pyc", "*.pyo"]


def _is_bytecode(path: Path) -> bool:
    return "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo")

COMMON = [
    "common/__init__.py",
    "common/source.py",
    "common/device.py",
    "common/kernels/dense_ops.h",
    "common/kernels/split.h",
    "common/kernels/store_done.h",
]
DENSE = [
    "dense_reader/__init__.py",
    "dense_reader/linear.py",
    "dense_reader/kernels/dense_reader.cpp",
    "dense_reader/kernels/dense_compute.cpp",
    "dense_reader/kernels/dense_writer.cpp",
    "dense_reader/kernels/dense_wload.h",
]
PROJECTS = {
    "dense-reader": COMMON + DENSE,
    "lm-head-topk": COMMON
    + [
        "dense_reader/__init__.py",
        "dense_reader/linear.py",
        "dense_reader/kernels",
        "dense_reader/fast_linear.py",
        "moe/__init__.py",
        "moe/moe8.py",
        "lm_head_topk/__init__.py",
        "lm_head_topk/lmhead.py",
        "lm_head_topk/fast_head.py",
        "lm_head_topk/head_pick.py",
        "lm_head_topk/kernels",
    ],
    "moe": COMMON
    + [
        "moe/__init__.py",
        "moe/moe8.py",
        "moe/moe_fast.py",
        "moe/moe_grouped.py",
        "moe/moe_relu2.py",
        "moe/router_fused.py",
        "moe/kernels",
    ],
    "fast-linear": COMMON
    + [
        "dense_reader/__init__.py",
        "dense_reader/fast_linear.py",
        "dense_reader/kernels/fast_linear_reader.cpp",
        "dense_reader/kernels/fast_linear_compute.cpp",
        "dense_reader/kernels/fast_linear_writer.cpp",
        "dense_reader/kernels/fast_linear_prefill_reader.cpp",
        "dense_reader/kernels/fast_linear_prefill_compute.cpp",
        "dense_reader/kernels/fast_linear_prefill_writer.cpp",
    ],
    "fast-rmsnorm": COMMON
    + [
        "dense_reader/__init__.py",
        "dense_reader/fast_rmsnorm.py",
        "dense_reader/kernels/fast_rmsnorm_reader.cpp",
        "dense_reader/kernels/fast_rmsnorm_compute.cpp",
        "dense_reader/kernels/fast_rmsnorm_writer.cpp",
        "dense_reader/kernels/reduce2_add_rmsnorm_reader.cpp",
        "dense_reader/kernels/reduce2_add_rmsnorm_compute.cpp",
        "dense_reader/kernels/reduce2_add_rmsnorm_writer.cpp",
        "dense_reader/kernels/reduce2_post_rmsnorm_reader.cpp",
        "dense_reader/kernels/reduce2_post_rmsnorm_compute.cpp",
        "dense_reader/kernels/reduce2_post_rmsnorm_writer.cpp",
        "dense_reader/kernels/reduce2_unpack_reader.cpp",
        "dense_reader/kernels/reduce2_unpack_compute.cpp",
        "dense_reader/kernels/reduce2_unpack_writer.cpp",
    ],
    "gated-group-rmsnorm": COMMON
    + [
        "dense_reader/__init__.py",
        "dense_reader/fast_rmsnorm.py",
        "dense_reader/kernels/fast_gated_gnorm_reader.cpp",
        "dense_reader/kernels/fast_gated_gnorm_compute.cpp",
        "dense_reader/kernels/fast_gated_gnorm_writer.cpp",
    ],
    "gated-delta": [
        "common/kernels/store_done.h",
        "gated_delta/gdn_scan.py",
        "gated_delta/gdn_verify.py",
        "gated_delta/gdn_decode.py",
        "gated_delta/gdn_conv.py",
        "gated_delta/gdn_pconv.py",
        "gated_delta/gdn_commit.py",
        "gated_delta/mamba2.py",
        "gated_delta/mamba2_scan.py",
        "gated_delta/kernels",
    ],
    "attention-prep-grouped": COMMON
    + [
        "attention/__init__.py",
        "attention/prep.py",
        "attention/prep_kv.py",
        "attention/sdpa_sink.py",
        "attention/kernels",
    ],
    "mhc": COMMON
    + [
        "mhc/__init__.py",
        "mhc/mhc4.py",
        "mhc/mega.py",
        "mhc/kernels",
    ],
    "ple": COMMON
    + [
        "ple/__init__.py",
        "ple/gather.py",
        "ple/fused.py",
        "ple/tok_ring.py",
        "ple/kernels",
    ],
    "strata-moe": COMMON
    + [
        "dense_reader/__init__.py",
        "dense_reader/kernels/fast_rmsnorm_reader.cpp",
        "dense_reader/kernels/fast_rmsnorm_compute.cpp",
        "dense_reader/kernels/fast_rmsnorm_writer.cpp",
        "strata/__init__.py",
        "strata/strata_format.py",
        "strata/strata_moe.py",
        "strata/strata_moe_prefill.py",
        "strata/bh_fast_aux.py",
        "strata/bh_group_router.py",
        "strata/kernels/strata_compat.h",
        "strata/kernels/strata_fwht128.cpp",
        "strata/kernels/strata_moe_gu.cpp",
        "strata/kernels/strata_moe_dn.cpp",
        "strata/kernels/strata_moe_gu_bfp4_batch.cpp",
        "strata/kernels/strata_moe_dn_bfp4_batch.cpp",
        "strata/kernels/strata_moe_gu_mckp_batch.cpp",
        "strata/kernels/strata_moe_dn_mckp_batch.cpp",
        "strata/kernels/bh_moe_bucket.cpp",
        "strata/kernels/bh_moe_scatter.cpp",
        "strata/kernels/bh_group_router.cpp",
        "strata/kernels/bh_group_router_logits.cpp",
        "strata/kernels/bh_clamped_swiglu_reader.cpp",
        "strata/kernels/bh_clamped_swiglu_compute.cpp",
        "strata/kernels/bh_clamped_swiglu_writer.cpp",
        "strata/kernels/bh_gated_add.cpp",
        "strata/kernels/bh_reduce_add_rmsnorm_reader.cpp",
        "strata/kernels/bh_reduce_add_rmsnorm_compute.cpp",
        "strata/kernels/bh_reduce_add_rmsnorm_writer.cpp",
        "strata/kernels/bh_rar_v2_reader.cpp",
        "strata/kernels/bh_rar_v2_compute.cpp",
        "strata/kernels/bh_rar_v2_writer.cpp",
    ],
    "sinkhorn-mhc": COMMON
    + [
        "dense_reader/__init__.py",
        "dense_reader/kernels/fast_rmsnorm_reader.cpp",
        "dense_reader/kernels/fast_rmsnorm_writer.cpp",
        "dense_reader/kernels/fast_rmsnorm_compute.cpp",
        "strata/__init__.py",
        "strata/bh_sinkhorn_mhc.py",
        "strata/bh_fast_aux.py",
        "strata/kernels/strata_compat.h",
        "strata/kernels/bh_sinkhorn_mhc.cpp",
        "strata/kernels/bh_sinkhorn_mhc_batch.cpp",
        "strata/kernels/bh_glm53_mhc_collapse.cpp",
        "strata/kernels/bh_glm53_mhc_inject.cpp",
        "strata/kernels/bh_mhc_rms_flat_reader.cpp",
        "strata/kernels/bh_mhc_proj_partial_reader.cpp",
        "strata/kernels/bh_mhc_proj_partial_compute.cpp",
        "strata/kernels/bh_mhc_proj_partial_writer.cpp",
        "strata/kernels/bh_sinkhorn_reduce_4x4.cpp",
        "strata/kernels/bh_sinkhorn_fpu_reader.cpp",
        "strata/kernels/bh_sinkhorn_fpu_compute.cpp",
        "strata/kernels/bh_sinkhorn_fpu_writer.cpp",
        "strata/kernels/bh_mhc_mix_reader.cpp",
        "strata/kernels/bh_mhc_mix_compute.cpp",
        "strata/kernels/bh_mhc_mix_writer.cpp",
    ],
    "gdn-gates-sfpu": COMMON
    + [
        "dense_reader/__init__.py",
        "dense_reader/kernels/fast_rmsnorm_reader.cpp",
        "dense_reader/kernels/fast_rmsnorm_compute.cpp",
        "dense_reader/kernels/fast_rmsnorm_writer.cpp",
        "strata/__init__.py",
        "strata/bh_fast_aux.py",
        "strata/bh_kda_fast.py",
        "strata/ple_gather_160.py",
        "strata/kernels/bh_gdn_gates.cpp",
        "strata/kernels/bh_gdn_gates_sfpu_reader.cpp",
        "strata/kernels/bh_gdn_gates_sfpu_compute.cpp",
        "strata/kernels/bh_gdn_gates_sfpu_writer.cpp",
        "strata/kernels/bh_kda_fscale_concat.cpp",
        "strata/kernels/bh_kda_step_reader.cpp",
        "strata/kernels/bh_kda_step_compute.cpp",
        "strata/kernels/bh_kda_step_writer.cpp",
        "strata/kernels/bh_kda_gnorm_reader.cpp",
        "strata/kernels/bh_kda_gnorm_compute.cpp",
        "strata/kernels/bh_kda_gnorm_writer.cpp",
        "strata/kernels/bh_kda_1pass_reader.cpp",
        "strata/kernels/bh_kda_1pass_compute.cpp",
        "strata/kernels/bh_kda_1pass_writer.cpp",
        "strata/kernels/bh_mla_prep_pack.cpp",
        "strata/kernels/bh_local_max16.cpp",
        "strata/kernels/bh_gated_add.cpp",
        "strata/kernels/bh_clamped_swiglu_reader.cpp",
        "strata/kernels/bh_clamped_swiglu_compute.cpp",
        "strata/kernels/bh_clamped_swiglu_writer.cpp",
        "strata/kernels/bh_reduce_add_rmsnorm_reader.cpp",
        "strata/kernels/bh_reduce_add_rmsnorm_compute.cpp",
        "strata/kernels/bh_reduce_add_rmsnorm_writer.cpp",
        "strata/kernels/bh_rar_v2_reader.cpp",
        "strata/kernels/bh_rar_v2_compute.cpp",
        "strata/kernels/bh_rar_v2_writer.cpp",
        "strata/kernels/bh_softmax_topk.cpp",
        "strata/kernels/ple_gather_160.cpp",
    ],
}
TOP = {"LICENSE": "LICENSE.txt", "NOTICE": "NOTICE.txt"}

SYS_PATH = "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
GDN_SYS_PATH = "if str(HERE) not in sys.path:\n    sys.path.insert(0, str(HERE))\n"
IMPORT = re.compile(
    r"^([ \t]*)from (common|dense_reader|lm_head_topk|moe|attention|mhc|ple|gated_delta|strata)((?:\.\w+)?) import ",
    re.M,
)
GDN_FROM = re.compile(r"^([ \t]*)from (gdn_\w+|mamba2_scan) import ", re.M)
GDN_IMPORT = re.compile(r"^([ \t]*)import (gdn_\w+|mamba2_scan)\b", re.M)


def relative(text, name):
    """A package module's text with its repository imports made relative to the copy's root."""
    if name.startswith("gated_delta/"):
        text = text.replace(GDN_SYS_PATH, "")
        text = GDN_FROM.sub(r"\1from .\2 import ", text)
        text = GDN_IMPORT.sub(r"\1from . import \2", text)
        return text
    if SYS_PATH not in text and IMPORT.search(text):
        raise SystemExit(f"sync: {name} imports the repository's packages without the sys.path line")
    return IMPORT.sub(r"\1from ..\2\3 import ", text.replace(SYS_PATH, ""))


def files(kernel):
    """{path in the copy: text} for one project."""
    out = {}
    has_gdn = False
    for entry in PROJECTS[kernel]:
        src = ROOT / entry
        for p in sorted(src.iterdir()) if src.is_dir() else [src]:
            if p.is_dir() or _is_bytecode(p):
                continue
            if kernel == "attention-prep-grouped" and p.name.startswith("batch_prep_"):
                continue
            rel = p.relative_to(ROOT).as_posix()
            if rel.startswith("dense_reader/kernels/reduce4_"):
                continue
            if rel.startswith("gated_delta/"):
                has_gdn = True
            text = p.read_text()
            if rel == "dense_reader/fast_rmsnorm.py":
                text, marker, _ = text.partition("\n\n# Four-rank dense decode.\n")
                if not marker:
                    raise ValueError(f"missing four-rank launcher boundary in {rel}")
            out[f"_tensix_kernels/{rel}"] = relative(text, rel) if p.suffix == ".py" else text
    out["_tensix_kernels/__init__.py"] = (
        "# SPDX-License-Identifier: Apache-2.0\n# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.\n"
        '"""A copy of the tensix-kernels packages this kernel runs (written by hub/sync.py)."""\n'
    )
    if has_gdn:
        out["_tensix_kernels/gated_delta/__init__.py"] = (
            "# SPDX-License-Identifier: Apache-2.0\n# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.\n"
            '"""Package marker for gated_delta inside _tensix_kernels (written by hub/sync.py)."""\n'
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
        tk_dir = base / "_tensix_kernels"
        have = {p.relative_to(base).as_posix() for p in tk_dir.rglob("*") if p.is_file() and not _is_bytecode(p)} if tk_dir.exists() else set()
        if base.exists():
            have |= {p.name for p in base.iterdir() if p.is_file() and p.name.startswith(("LICENSE", "NOTICE"))}
            for bad in sorted(p for p in base.rglob("*") if _is_bytecode(p)):
                if not bad.exists():
                    continue
                stale.append(f"{kernel}: {bad.relative_to(base).as_posix()} (bytecode artifact)")
                if not check:
                    if bad.is_dir():
                        shutil.rmtree(bad)
                    else:
                        bad.unlink()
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
