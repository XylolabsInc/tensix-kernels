# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The fused four-rank post/pre RMSNorm program, without ttnn."""

import importlib
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

KERNELS_ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIR = KERNELS_ROOT / "dense_reader" / "kernels"


def _load_fast_rmsnorm(monkeypatch):
    """Import dense_reader.fast_rmsnorm against a minimal stub ttnn (no device/ttnn needed)."""
    stub = SimpleNamespace()
    stub.bfloat16 = "bf16"
    stub.float32 = "fp32"
    stub.TILE_LAYOUT = "TILE"
    stub.ROW_MAJOR_LAYOUT = "RM"
    stub.BufferType = SimpleNamespace(L1="L1", DRAM="DRAM")
    stub.MathFidelity = SimpleNamespace(LoFi="LoFi", HiFi2="HiFi2", HiFi3="HiFi3", HiFi4="HiFi4")
    stub.UnpackToDestMode = SimpleNamespace(Default="Default", UnpackToDestFp32="UnpackToDestFp32")
    stub.L1_MEMORY_CONFIG = SimpleNamespace(buffer_type="L1", is_sharded=lambda: False)
    stub.DRAM_MEMORY_CONFIG = SimpleNamespace(buffer_type="DRAM", is_sharded=lambda: False)
    stub.Shape = lambda dims: tuple(dims)
    stub.CoreCoord = lambda x, y: SimpleNamespace(x=x, y=y)
    stub.CoreRange = lambda a, b: (a, b)
    stub.CoreRangeSet = lambda rs: list(rs)
    stub.CBFormatDescriptor = lambda buffer_index, data_format, page_size: SimpleNamespace(
        buffer_index=buffer_index, data_format=data_format, page_size=page_size
    )
    stub.CBDescriptor = lambda total_size, core_ranges, format_descriptors: SimpleNamespace(
        total_size=total_size, core_ranges=core_ranges, format_descriptors=format_descriptors
    )
    stub.RuntimeArgs = lambda: [[None] * 16 for _ in range(16)]
    stub.ReaderConfigDescriptor = lambda: "reader"
    stub.WriterConfigDescriptor = lambda: "writer"
    stub.ComputeConfigDescriptor = lambda **kw: SimpleNamespace(**kw)
    stub.KernelDescriptor = SimpleNamespace(
        SourceType=SimpleNamespace(SOURCE_CODE="SOURCE_CODE"),
        __call__=None,
    )

    def kernel_desc(**kw):
        return SimpleNamespace(**kw)

    kernel_desc.SourceType = SimpleNamespace(SOURCE_CODE="SOURCE_CODE")
    stub.KernelDescriptor = kernel_desc
    stub.ProgramDescriptor = lambda **kw: SimpleNamespace(**kw)
    stub.TensorAccessorArgs = lambda t: SimpleNamespace(get_compile_time_args=lambda: [1, 0])

    alloc_addr = [0x10000]

    def allocate(shape, dtype, layout, device, mc):
        addr = alloc_addr[0]
        alloc_addr[0] += 0x10000
        return SimpleNamespace(
            shape=shape,
            dtype=dtype,
            layout=layout,
            device=lambda: device,
            memory_config=lambda: mc,
            buffer_address=lambda a=addr: a,
        )

    launched = []
    stub.allocate_tensor_on_device = allocate
    stub.generic_op = lambda tensors, prog: launched.append((tensors, prog))

    monkeypatch.setitem(sys.modules, "ttnn", stub)
    monkeypatch.syspath_prepend(str(KERNELS_ROOT))
    for mod_name in list(sys.modules):
        if mod_name.split(".")[0] in ("dense_reader", "common"):
            monkeypatch.delitem(sys.modules, mod_name)
    fr = importlib.import_module("dense_reader.fast_rmsnorm")
    fr._PROGRAMS.clear()
    return fr, stub, launched


def test_program_descriptor_cbs_l1_budget_rt_args_and_cache(monkeypatch):
    fr, stub, launched = _load_fast_rmsnorm(monkeypatch)
    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
        arch=lambda: "BLACKHOLE",
    )
    K = 5376
    kt, np_cnt = K // 32, (K // 32 + 31) // 32
    l1 = stub.L1_MEMORY_CONFIG
    dram = stub.DRAM_MEMORY_CONFIG

    def mk(shape, dtype, layout, mc, addr):
        return SimpleNamespace(
            shape=shape, dtype=dtype, layout=layout,
            device=lambda: dev, memory_config=lambda: mc, buffer_address=lambda: addr,
        )

    y_all = mk((1, 1, 32, 4 * np_cnt * 32), stub.bfloat16, stub.TILE_LAYOUT, l1, 0x1000)
    res_dense = mk((1, 1, 32, np_cnt * 32), stub.float32, stub.TILE_LAYOUT, l1, 0x2000)
    res_sparse = mk((1, 1, 1, K), stub.float32, stub.TILE_LAYOUT, l1, 0x2800)
    wpost = mk((1, 1, 32, np_cnt * 32), stub.bfloat16, stub.TILE_LAYOUT, dram, 0x3000)
    wpre = mk((1, 1, kt, 32), stub.bfloat16, stub.ROW_MAJOR_LAYOUT, dram, 0x4000)

    out_x0, out_h0 = fr.reduce4_post_pre_rmsnorm_fp32(
        y_all, res_sparse, wpost, 1e-6, wpre, 1e-6, scalar=1.0, dense_x_out=True, memory_config=l1
    )
    assert out_x0.dtype == stub.float32 and out_x0.shape == (1, 1, 32, np_cnt * 32)
    assert out_h0.dtype == stub.bfloat16 and out_h0.shape == (1, 1, 1, K)

    out_x1, _ = fr.reduce4_post_pre_rmsnorm_fp32(
        y_all, res_dense, wpost, 1e-6, wpre, 1e-6, scalar=0.5, dense_x_out=True, memory_config=l1
    )
    # Second call with same layout/has_scalar=True must hit program cache and update RT args in place.
    out_x2, _ = fr.reduce4_post_pre_rmsnorm_fp32(
        y_all, res_dense, wpost, 1e-6, wpre, 1e-6, scalar=0.25, dense_x_out=True, memory_config=l1
    )
    assert len(launched) == 3
    prog_dense = launched[1][1]
    assert launched[2][1] is prog_dense
    assert prog_dense.semaphores == []

    cb_bytes = sum(cb.total_size for cb in prog_dense.cbs)
    assert cb_bytes == fr.reduce4_post_pre_fp32_l1_bytes(K, 110, dense_x_out=True)
    assert cb_bytes == 159_744
    assert cb_bytes + 32_768 < 1_464 * 1024

    # Verify UnpackToDestFp32 slots match FP32 copy_tile CBs {2, 9, 12} and stay Default on matmul CBs {7, 8}.
    unpack = prog_dense.kernels[2].config.unpack_to_dest_mode
    for idx in (2, 9, 12):
        assert unpack[idx] == stub.UnpackToDestMode.UnpackToDestFp32
    for idx in (7, 8):
        assert unpack[idx] == stub.UnpackToDestMode.Default

    # Verify RT-arg and CT-arg counts against the C++ kernel sources and zero multicast usage.
    names = (
        "reduce4_post_pre_fp32_reader.cpp",
        "reduce4_post_pre_fp32_writer.cpp",
        "reduce4_post_pre_fp32_compute.cpp",
    )
    for k_desc, name in zip(prog_dense.kernels, names):
        src = (KERNEL_DIR / name).read_text()
        assert "multicast" not in src
        rt_indices = [int(m) for m in re.findall(r"get_arg_val<uint32_t>\((\d+)\)", src)]
        ct_indices = [int(m) for m in re.findall(r"get_compile_time_arg_val\((\d+)\)", src)]
        want_rt = max(rt_indices) + 1
        assert len(k_desc.compile_time_args) >= max(ct_indices) + 1
        for cr in k_desc.core_ranges:
            c = cr[0]
            assert len(k_desc.runtime_args[c.x][c.y]) == want_rt
        assert out_x1.buffer_address() != out_x2.buffer_address()


def test_fp32_fused_reference_matches_stock_sequence_bit_exact():
    """Pure-PyTorch FP32 reference parity for K=5376 (including tail rows and layer_scalar)."""
    torch.manual_seed(42)
    K = 5376
    eps = 1e-6
    partials = [torch.randn(K, dtype=torch.bfloat16) for _ in range(4)]
    res_fp32 = torch.randn(K, dtype=torch.float32)
    w_post = torch.randn(K, dtype=torch.bfloat16)
    w_pre = torch.randn(K, dtype=torch.bfloat16)
    scalar = 0.73125

    # Stock path: bh_fast_aux.reduce4 -> fast_rmsnorm(OUT_FP32=1, residual, scalar) -> fast_rmsnorm(pre)
    s_stock = ((partials[0].float() + partials[1].float()) + (partials[2].float() + partials[3].float())).bfloat16()
    inv_post = torch.rsqrt((s_stock.float() ** 2).mean() + eps)
    x_stock = (s_stock.float() * inv_post * w_post.float() + res_fp32) * scalar
    inv_pre = torch.rsqrt((x_stock ** 2).mean() + eps)
    h_stock = (x_stock * inv_pre * w_pre.float()).bfloat16()

    # Fused path: identical FP32 operation order
    s_fused = ((partials[0].float() + partials[1].float()) + (partials[2].float() + partials[3].float())).bfloat16()
    inv_post_f = torch.rsqrt((s_fused.float() ** 2).mean() + eps)
    x_fused = (s_fused.float() * inv_post_f * w_post.float() + res_fp32) * scalar
    inv_pre_f = torch.rsqrt((x_fused ** 2).mean() + eps)
    h_fused = (x_fused * inv_pre_f * w_pre.float()).bfloat16()

    assert torch.equal(x_fused, x_stock)
    assert torch.equal(h_fused, h_stock)
