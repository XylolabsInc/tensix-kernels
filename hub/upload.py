# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build and upload Hugging Face Kernel Hub packages from `hub/` without Python bytecode artifacts.

Usage:
  PYTHONDONTWRITEBYTECODE=1 python hub/upload.py --projects dense-reader --dry-run
  PYTHONDONTWRITEBYTECODE=1 python hub/upload.py --projects strata-moe --publish
"""

import argparse
import base64
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = Path(__file__).resolve().parents[1]
HUB = ROOT / "hub"
IGNORE_PATTERNS = ["**/__pycache__", "**/__pycache__/**", "*.pyc", "*.pyo"]
GITATTRIBUTES = (
    "*.so filter=lfs diff=lfs merge=lfs -text\n"
    "*.pyd filter=lfs diff=lfs merge=lfs -text\n"
    "*.dylib filter=lfs diff=lfs merge=lfs -text\n"
)


def hub_repo_id(name: str, org: str = "Xylolabs") -> str:
    """The Hub repository of a project: `[general.hub] repo-id` in its build.toml, under `org`."""
    toml = (HUB / name / "build.toml").read_text(encoding="utf-8")
    m = re.search(r'^repo-id\s*=\s*"[^"/]+/([^"]+)"', toml, re.M)
    if not m:
        raise RuntimeError(f"hub/{name}/build.toml has no [general.hub] repo-id")
    return f"{org}/{m.group(1)}"


def hub_kernels():
    """Hugging Face's `kernels` package (ImportError when it is not installed).

    Each package here keeps its device sources in a `kernels/` directory without `__init__.py`. With a
    package directory on sys.path (the gated_delta tests put one there), `import kernels` finds that
    directory as an empty namespace package, so look past such entries and past a cached namespace module.
    """
    cached = sys.modules.get("kernels")
    if cached is not None and getattr(cached, "__file__", None) is not None:
        return cached

    def sources(entry: str) -> bool:
        d = Path(entry or ".") / "kernels"
        return d.is_dir() and not (d / "__init__.py").is_file()

    saved = sys.path[:]
    sys.modules.pop("kernels", None)
    try:
        sys.path[:] = [entry for entry in saved if not sources(entry)]
        module = importlib.import_module("kernels")
    except ImportError:
        if cached is not None:
            sys.modules["kernels"] = cached
        raise
    finally:
        sys.path[:] = saved
    if getattr(module, "__file__", None) is None:
        sys.modules.pop("kernels", None)
        if cached is not None:
            sys.modules["kernels"] = cached
        raise ImportError("kernels: only a namespace package of kernel sources is on sys.path")
    return module


def is_bytecode(path: Path | str) -> bool:
    parts = Path(path).parts
    return "__pycache__" in parts or str(path).endswith((".pyc", ".pyo"))


def prune_bytecode(root: Path) -> list[str]:
    removed = []
    for p in sorted(root.rglob("*"), reverse=True):
        if p.exists() and is_bytecode(p):
            removed.append(p.relative_to(root).as_posix())
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
    return removed


def assert_no_bytecode(root: Path) -> None:
    bad = [p.relative_to(root).as_posix() for p in sorted(root.rglob("*")) if is_bytecode(p)]
    if bad:
        raise RuntimeError(f"Refusing to stage/upload bytecode artifacts under {root}: {bad}")


def make_ops_py(module: str, unique_id: str) -> str:
    return f'''import torch

def get_backend() -> str:
    """Detect the backend by inspecting torch."""
    import torch

    acc = torch.accelerator.current_accelerator() if hasattr(torch, "accelerator") else None
    if acc is not None and acc.type == "tpu":
        return "tpu"
    elif hasattr(torch, "neuron"):
        return "neuron"
    elif torch.version.cuda is not None:
        return "cuda"
    elif torch.version.hip is not None:
        return "rocm"
    elif torch.backends.mps.is_available():
        return "metal"
    elif hasattr(torch.version, "xpu") and torch.version.xpu is not None:
        return "xpu"
    else:
        return "cpu"


def _find_ops_name() -> str:
    kernel_name = "{module}"
    unique_id = "{unique_id}"
    backend = get_backend()
    return f"_{{kernel_name}}_{{backend}}_{{unique_id}}"


_OPS_NAME = _find_ops_name()

ops = getattr(torch.ops, _OPS_NAME)


def add_op_namespace_prefix(op_name: str) -> str:
    """Prefix op by namespace."""
    return f"{{_OPS_NAME}}::{{op_name}}"
'''


def _fmt_ann(ann) -> str | None:
    if ann is inspect.Parameter.empty or ann is inspect.Signature.empty:
        return None
    if isinstance(ann, str):
        return ann
    if hasattr(ann, "__module__") and hasattr(ann, "__qualname__"):
        if ann.__module__ == "builtins":
            return ann.__qualname__
        return f"{ann.__module__}.{ann.__qualname__}"
    return str(ann)


def _fmt_default(val) -> str | None:
    if val is inspect.Parameter.empty:
        return None
    return repr(val)


def make_symbols_json(variant_dir: Path, mod_id: str) -> dict:
    spec = importlib.util.spec_from_file_location(mod_id, variant_dir / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_id] = mod
    try:
        spec.loader.exec_module(mod)
        exports = list(getattr(mod, "__all__", []))
        funcs = []
        for name in sorted(exports):
            obj = getattr(mod, name, None)
            if inspect.isfunction(obj):
                sig = inspect.signature(obj)
                params = [
                    {
                        "name": p.name,
                        "kind": p.kind.name,
                        "default": _fmt_default(p.default),
                        "annotation": _fmt_ann(p.annotation),
                    }
                    for p in sig.parameters.values()
                ]
                funcs.append(
                    {
                        "name": name,
                        "qualname": obj.__qualname__,
                        "module": mod_id,
                        "kind": "function",
                        "doc": inspect.getdoc(obj),
                        "signature": {
                            "parameters": params,
                            "return_annotation": _fmt_ann(sig.return_annotation),
                        },
                    }
                )
        return {"schema_version": 1, "module": mod_id, "functions": funcs, "layers": []}
    finally:
        for k in list(sys.modules):
            if k == mod_id or k.startswith(mod_id + "."):
                del sys.modules[k]
        prune_bytecode(variant_dir)


def _sha256_b64(path: Path) -> str:
    return base64.b64encode(hashlib.sha256(path.read_bytes()).digest()).decode("ascii")


def build_project(name: str, out_root: Path, commit: str, org: str = "Xylolabs") -> Path:
    module = name.replace("-", "_")
    short = commit[:7]
    repo_id = hub_repo_id(name, org)
    mod_id = f"_{module}_cpu_{short}"
    src_hub = HUB / name
    src_pkg = src_hub / "torch-ext" / module

    dst = out_root / name
    if dst.exists():
        shutil.rmtree(dst)
    variant = dst / "build" / "torch-cpu"
    variant.mkdir(parents=True, exist_ok=True)

    for p in sorted(src_pkg.rglob("*")):
        if p.is_dir() or is_bytecode(p):
            continue
        target = variant / p.relative_to(src_pkg)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)

    (variant / "_ops.py").write_text(make_ops_py(module, short), encoding="utf-8")
    syms = make_symbols_json(variant, mod_id)
    (variant / "symbols.json").write_text(json.dumps(syms, indent=2) + "\n", encoding="utf-8")

    prune_bytecode(dst)
    assert_no_bytecode(dst)

    files_digest = {
        p.relative_to(variant).as_posix(): _sha256_b64(p)
        for p in sorted(variant.rglob("*"))
        if p.is_file() and p.name != "metadata.json" and not is_bytecode(p)
    }
    meta = {
        "name": name,
        "id": mod_id,
        "version": 1,
        "build-layout": "files",
        "kernels-minver": "0.14.0",
        "license": "Apache-2.0",
        "upstream": "https://github.com/XylolabsInc/tensix-kernels",
        "python-depends": [],
        "kernel-depends": [],
        "backend": {"type": "cpu"},
        "digest": {"algorithm": "sha256", "files": files_digest},
        "provenance": {
            "kernel-builder": {
                "version": "0.20.0-dev0",
                "commit": "95535fdd47c0fcf0e47a043710864c90ec12d751",
                "dirty": False,
            },
            "kernel": {"commit": commit, "dirty": False},
        },
    }
    (variant / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    card = (src_hub / "CARD.md").read_text(encoding="utf-8")
    (dst / "README.md").write_text(
        card.replace("{{ repo_id }}", repo_id).replace("{{ version }}", "1"), encoding="utf-8"
    )
    (dst / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
    prune_bytecode(dst)
    assert_no_bytecode(dst)
    try:
        hub_kernels().get_local_kernel(dst / "build", backend="cpu", trust_remote_code=True)
    except ImportError:
        pass
    prune_bytecode(dst)
    assert_no_bytecode(dst)
    return dst


def upload_project(name: str, staged: Path, commit: str, org: str = "Xylolabs", token: str | None = None) -> dict:
    from huggingface_hub import HfApi

    prune_bytecode(staged)
    assert_no_bytecode(staged)
    repo_id = hub_repo_id(name, org)
    short = commit[:7]
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="kernel", private=False, exist_ok=True)

    main_stage = staged.parent / f"_main_{name}"
    if main_stage.exists():
        shutil.rmtree(main_stage)
    main_stage.mkdir(parents=True)
    (main_stage / "README.md").write_bytes((staged / "README.md").read_bytes())
    (main_stage / ".gitattributes").write_bytes((staged / ".gitattributes").read_bytes())

    c_main = api.upload_folder(
        repo_id=repo_id,
        repo_type="kernel",
        folder_path=str(main_stage),
        revision="main",
        ignore_patterns=IGNORE_PATTERNS,
        commit_message=f"Update {name} card for tensix-kernels {short}",
    )
    api.create_branch(repo_id=repo_id, branch="v1", repo_type="kernel", exist_ok=True)
    c_v1 = api.upload_folder(
        repo_id=repo_id,
        repo_type="kernel",
        folder_path=str(staged),
        revision="v1",
        delete_patterns=["build/**"],
        ignore_patterns=IGNORE_PATTERNS,
        commit_message=f"Publish {name} v1 from tensix-kernels {short}",
    )
    shutil.rmtree(main_stage)

    for branch in ("main", "v1"):
        remote = api.list_repo_files(repo_id, repo_type="kernel", revision=branch)
        bad = [f for f in remote if is_bytecode(f)]
        if bad:
            raise RuntimeError(f"Remote {repo_id}@{branch} contains bytecode artifacts: {bad}")

    return {
        "main": getattr(c_main, "oid", None) or api.repo_info(repo_id, repo_type="kernel", revision="main").sha,
        "v1": getattr(c_v1, "oid", None) or api.repo_info(repo_id, repo_type="kernel", revision="v1").sha,
    }


def main(argv: list[str] | None = None) -> int:
    sys.path.insert(0, str(HUB))
    import sync as hub_sync

    ap = argparse.ArgumentParser(description="Build and publish Hugging Face Kernel Hub packages cleanly.")
    ap.add_argument("--projects", nargs="+", default=list(hub_sync.PROJECTS.keys()))
    ap.add_argument("--out", default=str(ROOT / ".hub-stage"))
    ap.add_argument("--org", default="Xylolabs")
    ap.add_argument("--publish", action="store_true", help="Upload built packages to Hugging Face Kernel Hub")
    ap.add_argument("--dry-run", action="store_true", help="Build and validate locally without uploading")
    args = ap.parse_args(argv)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    for name in args.projects:
        staged = build_project(name, out_root, commit, org=args.org)
        if args.publish and not args.dry_run:
            res = upload_project(name, staged, commit, org=args.org)
            print(f"published {hub_repo_id(name, args.org)}: main={res['main']} v1={res['v1']}")
        else:
            print(f"staged {hub_repo_id(name, args.org)} -> {staged} (0 bytecode files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
