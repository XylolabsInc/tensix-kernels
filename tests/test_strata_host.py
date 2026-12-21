# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-side unit tests for the `strata` package and its three Hugging Face Hub projects.

Runs without a device or `ttnn`: tests Strata v1.2 FWHT-128, codec quantization/packing, reference MoE,
PLE-160 host page/meta packing, kernel source inlining (with stub `ttnn`), and Hub package lazy imports.
"""

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_strata_format_fwht128_and_codecs():
    sys.path.insert(0, str(ROOT))
    from strata import strata_format as sf

    h = sf.get_h128(dtype=torch.float32)
    assert h.shape == (128, 128)
    eye = h @ h.T
    assert torch.allclose(eye, torch.eye(128), atol=1e-5)

    x = torch.randn(3, 256)
    y = sf.fwht128(x)
    assert torch.allclose(sf.fwht128(y), x, atol=1e-5)

    w = torch.randn(64, 128)
    for codec in (sf.CODEC_S15, sf.CODEC_S2K, sf.CODEC_S3K):
        codes, scales = sf.quantize_to_strata_codes(w, codec)
        dq = sf.dequantize_strata_codes(codes, scales, codec)
        assert dq.shape == w.shape
        assert torch.isfinite(dq).all()
        assert torch.corrcoef(torch.stack([w.flatten(), dq.flatten()]))[0, 1] > 0.7


def test_strata_format_packing_and_ref_moe():
    sys.path.insert(0, str(ROOT))
    from strata import strata_format as sf

    # Compact G=64 scale packing & bank code packing (KT = K // 32 divisible by 4)
    scales = torch.ones((64, 4), dtype=torch.bfloat16)
    packed_s = sf.pack_scales_compact_bank(scales)
    assert packed_s.dtype == torch.uint8 and packed_s.numel() > 0

    codes = torch.zeros((128, 64), dtype=torch.int8)
    w_s2, h_s2 = sf.pack_strata_bank_codes(codes, sf.CODEC_S2K)
    assert w_s2.dtype == torch.uint8 and w_s2.numel() > 0 and h_s2 is None
    w_s3, h_s3 = sf.pack_strata_bank_codes(codes, sf.CODEC_S3K)
    assert w_s3.dtype == torch.uint8 and w_s3.numel() > 0
    assert h_s3 is not None and h_s3.dtype == torch.uint8 and h_s3.numel() > 0

    bfp2 = sf.pack_bfp2c_tiles(torch.ones((32, 32), dtype=torch.int8))
    assert bfp2.dtype == torch.uint8 and bfp2.numel() == 256

    # Reference MoE forward pass on tiny valid dims (H=128, I=128, E=4, k=2)
    torch.manual_seed(0)
    H, I, E, k = 128, 128, 4, 2
    x = torch.randn(1, H)
    w_gu = torch.randn(E, 2 * I, H) * 0.05
    w_dn = torch.randn(E, H, I) * 0.05
    inv_sxd = torch.ones((E, I), dtype=torch.bfloat16)
    ids = torch.tensor([0, 2], dtype=torch.long)
    wts = torch.tensor([0.6, 0.4], dtype=torch.float32)
    y, x_rot, h_rot = sf.strata_moe_layer_ref(x, w_gu, w_dn, inv_sxd, ids, wts)
    assert y.shape == (1, H) and x_rot.shape == (1, H) and h_rot.shape == (k, I)
    assert torch.isfinite(y).all()


def test_ple_gather_160_host_packers():
    sys.path.insert(0, str(ROOT))
    from strata import ple_gather_160 as ple160

    codes4 = np.arange(35 * 80, dtype=np.uint8).reshape(35, 80)
    scales = np.ones((35, 5), dtype=np.uint16) * 0x3F80
    pages4 = ple160.pack_ple_pages_160(codes4, scales, is_int4=True)
    assert pages4.dtype == np.uint32
    assert pages4.shape == (2, ple160.PAGE_WORDS_INT4)

    codes2 = np.arange(35 * 40, dtype=np.uint8).reshape(35, 40)
    pages2 = ple160.pack_ple_pages_160(codes2, scales, is_int4=False)
    assert pages2.dtype == np.uint32
    assert pages2.shape == (2, ple160.PAGE_WORDS_INT2)

    meta = ple160.pack_meta_host([1, 2, 3], list(range(16)), list(range(100, 116)))
    assert meta.shape == (1, 80)
    assert meta.dtype == torch.int32


def test_strata_kernel_sources_inline_and_no_tmp_paths(monkeypatch):
    stub = MagicMock(name="ttnn")
    monkeypatch.setitem(sys.modules, "ttnn", stub)
    monkeypatch.syspath_prepend(str(ROOT))
    for name in list(sys.modules):
        if name == "strata" or name.startswith("strata."):
            monkeypatch.delitem(sys.modules, name)

    sm = importlib.import_module("strata.strata_moe")
    smp = importlib.import_module("strata.strata_moe_prefill")
    aux = importlib.import_module("strata.bh_fast_aux")
    kf = importlib.import_module("strata.bh_kda_fast")
    smhc = importlib.import_module("strata.bh_sinkhorn_mhc")
    gr = importlib.import_module("strata.bh_group_router")
    ple160 = importlib.import_module("strata.ple_gather_160")

    # Verify strata_compat.h inlines cleanly in decode, prefill, and mHC collapse
    for txt in (
        sm._source("strata_moe_gu.cpp", "STRATA_GU_READER"),
        sm._source("strata_moe_dn.cpp", "STRATA_DN_COMPUTE"),
        smp._source("strata_moe_gu_bfp4_batch.cpp", "STRATA_BGU_READER"),
        smhc._col_source("MHC_COL_READER"),
    ):
        assert '#include "strata_compat.h"' not in txt
        assert len(txt) > 500

    # Verify bh_fast_aux resolves dense_reader fast_rmsnorm kernels natively (no /tmp path)
    for kname in ("fast_rmsnorm_reader.cpp", "fast_rmsnorm_writer.cpp", "fast_rmsnorm_compute.cpp"):
        src_txt = aux._wave4_src(kname)
        assert len(src_txt) > 200
        assert "/tmp/" not in src_txt

    # Verify dense_ops.h inlines cleanly in ALL roles (including multi-#elif bh_mla_prep_pack.cpp)
    for kname, role in (
        ("bh_reduce_add_rmsnorm_compute.cpp", None),
        ("bh_rar_v2_compute.cpp", None),
        ("bh_mla_prep_pack.cpp", "STRATA_MLA_QROPE_COMPUTE"),
        ("bh_mla_prep_pack.cpp", "STRATA_MLA_KV_COMPUTE"),
    ):
        src_txt = aux._src_dense(kname, role)
        assert '#include "dense_ops.h"' not in src_txt
        assert "dense_ops.h" in src_txt or "ckernel" in src_txt or "api/compute/common.h" in src_txt
        if role:
            assert f"#define {role} 1" in src_txt

    # Verify all remaining kernel sources load
    for kname in (
        "bh_softmax_topk.cpp",
        "bh_gdn_gates.cpp",
        "bh_gdn_gates_sfpu_reader.cpp",
        "bh_gdn_gates_sfpu_compute.cpp",
        "bh_gdn_gates_sfpu_writer.cpp",
        "bh_kda_fscale_concat.cpp",
        "bh_mhc_rms_flat_reader.cpp",
        "bh_mhc_proj_partial_reader.cpp",
        "bh_mhc_proj_partial_compute.cpp",
        "bh_mhc_proj_partial_writer.cpp",
        "bh_sinkhorn_reduce_4x4.cpp",
        "bh_sinkhorn_fpu_reader.cpp",
        "bh_sinkhorn_fpu_compute.cpp",
        "bh_sinkhorn_fpu_writer.cpp",
        "bh_mhc_mix_reader.cpp",
        "bh_mhc_mix_compute.cpp",
        "bh_mhc_mix_writer.cpp",
        "bh_clamped_swiglu_reader.cpp",
        "bh_clamped_swiglu_compute.cpp",
        "bh_clamped_swiglu_writer.cpp",
        "bh_gated_add.cpp",
        "bh_local_max16.cpp",
        "bh_reduce_add_rmsnorm_reader.cpp",
        "bh_reduce_add_rmsnorm_writer.cpp",
        "bh_rar_v2_reader.cpp",
        "bh_rar_v2_writer.cpp",
    ):
        assert len(aux._src(kname)) > 100

    for kname in (
        "bh_kda_step_reader.cpp",
        "bh_kda_step_compute.cpp",
        "bh_kda_step_writer.cpp",
        "bh_kda_gnorm_reader.cpp",
        "bh_kda_gnorm_compute.cpp",
        "bh_kda_gnorm_writer.cpp",
        "bh_kda_1pass_reader.cpp",
        "bh_kda_1pass_compute.cpp",
        "bh_kda_1pass_writer.cpp",
    ):
        assert len(kf._src(kname)) > 100

    assert len(gr._KERNEL_SRC) > 100
    for role in ("GRL_READER", "GRL_COMPUTE", "GRL_WRITER"):
        assert f"#define {role} 1" in gr._grl_src(role)
    assert len(ple160._source()) > 100


@pytest.mark.parametrize(
    "hub_dir,mod_name",
    [
        ("strata-moe", "strata_moe"),
        ("sinkhorn-mhc", "sinkhorn_mhc"),
        ("gdn-gates-sfpu", "gdn_gates_sfpu"),
    ],
)
def test_strata_hub_packages_lazy_import_without_ttnn(monkeypatch, hub_dir, mod_name):
    monkeypatch.delitem(sys.modules, "ttnn", raising=False)
    pkg_root = ROOT / "hub" / hub_dir / "torch-ext"
    monkeypatch.syspath_prepend(str(pkg_root))
    for k in list(sys.modules):
        if k == mod_name or k.startswith(mod_name + "."):
            monkeypatch.delitem(sys.modules, k)
    mod = importlib.import_module(mod_name)
    assert hasattr(mod, "__all__") and len(mod.__all__) >= 8
    for sym in mod.__all__:
        assert hasattr(mod, sym), (mod_name, sym)
    if mod_name == "strata_moe":
        x = torch.randn(2, 128)
        assert torch.allclose(mod.fwht128_cpu(mod.fwht128_cpu(x)), x, atol=1e-5)
    if mod_name == "gdn_gates_sfpu":
        meta = mod.pack_meta_host([1, 2, 3], list(range(16)), list(range(16)))
        assert meta.shape == (1, 80)


def test_hub_sync_and_upload_exclude_bytecode(tmp_path):
    sys.path.insert(0, str(ROOT / "hub"))
    import sync as hub_sync
    import upload as hub_upload

    assert "**/__pycache__" in hub_sync.IGNORE_PATTERNS
    assert "**/__pycache__/**" in hub_sync.IGNORE_PATTERNS
    assert "*.pyc" in hub_sync.IGNORE_PATTERNS
    assert hub_upload.IGNORE_PATTERNS == hub_sync.IGNORE_PATTERNS
    assert sys.dont_write_bytecode is True

    # Ensure build_project stages zero bytecode artifacts even after symbol inspection
    staged = hub_upload.build_project("strata-moe", tmp_path, "46b0adeec98bfb231b4d215c223f987210795b1c")
    hub_upload.assert_no_bytecode(staged)
    assert not any(hub_upload.is_bytecode(p) for p in staged.rglob("*"))


def test_hub_kernels_looks_past_kernel_source_dirs(monkeypatch):
    # With a package directory on sys.path, its kernels/ sources import as an empty namespace package
    # named `kernels`; hub_kernels() must return Hugging Face's package or raise ImportError, never that.
    monkeypatch.syspath_prepend(str(ROOT / "hub"))
    monkeypatch.syspath_prepend(str(ROOT / "gated_delta"))
    monkeypatch.delitem(sys.modules, "kernels", raising=False)
    shadow = importlib.import_module("kernels")
    assert getattr(shadow, "__file__", None) is None
    import upload as hub_upload

    path = sys.path[:]
    try:
        hub = hub_upload.hub_kernels()
    except ImportError:
        assert sys.modules["kernels"] is shadow
    else:
        assert hasattr(hub, "get_local_kernel")
    assert sys.path == path
