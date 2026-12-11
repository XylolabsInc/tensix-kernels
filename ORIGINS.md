# Origins

## Classes

- **ours**: written for this repository.
- **ours, follows tt-metal**: its structure follows a named tt-metal file (https://github.com/tenstorrent/tt-metal, Apache-2.0), so it is treated as a
  modified version of that file: it carries that file's Tenstorrent SPDX lines above ours, and [NOTICE](NOTICE) names
  the file. No text is copied beyond calls of tt-metal's public APIs.
- **adapted**: taken from a public repository under its declared license (the source, license and changes are in the
  "Source" and "Notes" columns and in the last section); it keeps that source's copyright line beside ours.

13 files follow a tt-metal file and are named in [NOTICE](NOTICE); their copies in the Hub projects (`hub/`) keep
that class. 7 kernel files of `gated_delta/` are adapted from tt-metal's `chunk_gated_delta_rule` op, and
[gated_delta/ORIGINS.md](gated_delta/ORIGINS.md) lists the changes to them. Code that needed anything beyond stock
tt-metal v0.81.1 was left out.

## Files

One row per tracked file, except `LICENSE` (the text of the Apache License, Version 2.0), `NOTICE`, their copies in the
Hub projects (`hub/<kernel>/torch-ext/<module>/`, written by `hub/sync.py`) and this file;
`tests/test_origins.py` checks that each appears exactly once. "Source" names the file a row follows or is adapted from.
"Lines compared" counts the lines of 30 or more characters (whitespace-normalized), every line counted, duplicates
included; "Lines in tt-metal" counts those also found in the tt-metal tree described below.

| File | Class | Source | Lines compared | Lines in tt-metal | Notes |
|---|---|---|---|---|---|
| `.gitignore` | ours |  | 0 | 0 | ignore patterns |
| `AGENTS.md` | ours |  | 124 | 0 | instructions for coding agents |
| `CHANGELOG.md` | ours |  | 84 | 0 | release notes |
| `CLAUDE.md` | ours |  | 0 | 0 | symbolic link to AGENTS.md |
| `README.md` | ours |  | 61 | 1 | documentation |
| `RUNNING.md` | ours |  | 55 | 0 | documentation |
| `attention/README.md` | ours |  | 56 | 0 | documentation |
| `attention/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `attention/kernels/join_compute.cpp` | ours |  | 13 | 5 | written from the specification attention-prep.md |
| `attention/kernels/join_reader.cpp` | ours |  | 51 | 11 | written from the specification attention-prep.md |
| `attention/kernels/join_writer.cpp` | ours |  | 14 | 3 | written from the specification attention-prep.md |
| `attention/kernels/prep_compute.cpp` | ours |  | 55 | 9 | written from the specification attention-prep.md |
| `attention/kernels/prep_gate.cpp` | ours |  | 32 | 5 | written from the specification attention-prep.md |
| `attention/kernels/prep_kv_gate_mover.cpp` | ours |  | 22 | 2 | gate copy kernel for single-dispatch attention prep + BFP8 paged KV update |
| `attention/kernels/prep_kv_k_reader.cpp` | ours |  | 87 | 3 | K head reader and paged BFP8 cache prefetcher for attn_prep_kv |
| `attention/kernels/prep_kv_kv_writer.cpp` | ours |  | 32 | 5 | BFP8 paged KV cache row patch writer for attn_prep_kv |
| `attention/kernels/prep_kv_q_reader.cpp` | ours |  | 56 | 3 | Q head reader for attn_prep_kv |
| `attention/kernels/prep_kv_q_writer.cpp` | ours |  | 12 | 2 | direct Q tile writer for attn_prep_kv |
| `attention/kernels/prep_kv_qk_compute.cpp` | ours |  | 113 | 6 | Q/K head RMSNorm, partial RoPE, and optional BFP8 pack compute kernel |
| `attention/kernels/prep_kv_v_compute.cpp` | ours |  | 10 | 1 | V head BFP8 pack compute kernel for attn_prep_kv |
| `attention/kernels/prep_kv_v_reader.cpp` | ours |  | 55 | 2 | V head reader and paged BFP8 cache prefetcher for attn_prep_kv |
| `attention/kernels/prep_reader.cpp` | ours |  | 96 | 13 | written from the specification attention-prep.md |
| `attention/kernels/prep_writer.cpp` | ours |  | 84 | 5 | written from the specification attention-prep.md |
| `attention/prep.py` | ours |  | 248 | 9 | written from the specification attention-prep.md |
| `attention/prep_kv.py` | ours |  | 169 | 22 | single-dispatch decode attention prep + direct Q + direct BFP8 paged KV update launcher |
| `attention/tests/test_attention.py` | ours |  | 272 | 9 | its float64 reference is the one attention-prep.md gives |
| `attention/tests/test_prep_kv.py` | ours |  | 75 | 3 | device parity tests for attention/prep_kv.py against float32 reference |
| `common/__init__.py` | ours |  | 2 | 1 |  |
| `common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 75 | 9 | `read_vcs` follows the read-VC assignment of tt-metal's `matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp`; the rest is ours |
| `common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 106 | 35 | the SFPU functions take the form of tt-metal's `calculate_silu` (`ckernel_sfpu_silu.h`), and the "rows" helpers (`silu_rows`, `mul_rows`, ...) that of the helpers of the same names in tt-metal's `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp`; its shared lines are that form (loop header, `dst_reg` access, the bf16 convert) and include lines |
| `common/kernels/split.h` | ours |  | 19 | 1 | the split loaders' chunk pattern |
| `common/source.py` | ours |  | 18 | 1 | kernel source loader (header inlining) |
| `common/testing.py` | ours |  | 21 | 2 |  |
| `conftest.py` | ours |  | 7 | 4 |  |
| `dense_reader/README.md` | ours |  | 28 | 0 | documentation |
| `dense_reader/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `dense_reader/kernels/dense_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 190 | 10 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp` |
| `dense_reader/kernels/dense_reader.cpp` | ours |  | 119 | 5 |  |
| `dense_reader/kernels/dense_wload.h` | ours |  | 54 | 2 |  |
| `dense_reader/kernels/dense_writer.cpp` | ours |  | 174 | 5 |  |
| `dense_reader/linear.py` | ours |  | 501 | 8 |  |
| `dense_reader/tests/test_dense_reader.py` | ours |  | 190 | 8 |  |
| `examples/attention_example.py` | ours |  | 62 | 8 | a runnable example |
| `examples/dense_reader_example.py` | ours |  | 16 | 3 | a runnable example |
| `examples/int4_example.py` | ours |  | 17 | 3 | a runnable example |
| `examples/lm_head_topk_example.py` | ours |  | 15 | 3 | a runnable example |
| `examples/moe_example.py` | ours |  | 28 | 3 | a runnable example |
| `examples/prefill_glu_example.py` | ours |  | 27 | 4 | a runnable example |
| `examples/ternary_matmul_example.py` | ours |  | 18 | 3 | a runnable example |
| `flung/README.md` | ours |  | 8 | 0 | documentation |
| `flung/__init__.py` | ours |  | 4 | 1 | FLUNG-8B kernel package exports |
| `flung/kernels/flung_kv_write_reader.cpp` | ours |  | 24 | 4 | persistent KV tail writer reader kernel |
| `flung/kernels/flung_kv_write_writer.cpp` | ours |  | 34 | 4 | persistent KV tail writer writer kernel |
| `flung/kernels/flung_mod_split6_reader.cpp` | ours |  | 52 | 2 | 6-way ROW_MAJOR modulation LUT to TILE unpacker kernel |
| `flung/kernels/flung_swiglu_split_compute.cpp` | ours |  | 23 | 7 | fused FP32-dest SwiGLU split compute kernel |
| `flung/kernels/flung_swiglu_split_reader.cpp` | ours |  | 25 | 3 | fused SwiGLU split reader kernel |
| `flung/kernels/flung_swiglu_split_writer.cpp` | ours |  | 17 | 5 | fused SwiGLU split writer kernel |
| `flung/ops.py` | ours |  | 171 | 18 | host launchers for FLUNG-8B persistent KV write, fused SwiGLU split, and modulation LUT unpack |
| `flung/tests/test_flung.py` | ours |  | 58 | 7 | device tests for FLUNG-8B kernels against bit-exact and float64 references |
| `gated_delta/ORIGINS.md` | ours |  | n/a | n/a | documentation added to the inventory after the original comparison |
| `gated_delta/README.md` | ours |  | 77 | 0 | documentation |
| `gated_delta/examples/conv.py` | ours |  | 50 | 5 | a runnable example |
| `gated_delta/examples/gated_deltanet.py` | ours |  | 47 | 4 | a runnable example |
| `gated_delta/examples/mamba2_mixer.py` | ours |  | 46 | 3 | a runnable example |
| `gated_delta/examples/verify.py` | ours |  | 66 | 4 | a runnable example |
| `gated_delta/gdn_commit.py` | ours |  | 61 | 5 | Commit speculative state with page-for-page copies in one device launch |
| `gated_delta/gdn_conv.py` | ours |  | 93 | 7 | Run causal conv1d with four taps and SiLU for T Gated DeltaNet tokens |
| `gated_delta/gdn_decode.py` | ours |  | 19 | 1 | Run one Gated DeltaNet decode step in a single device launch |
| `gated_delta/gdn_pconv.py` | ours |  | 157 | 19 | `gdn_pconv.stock` calls upstream's model code, which is not included here |
| `gated_delta/gdn_scan.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/chunk_gdn_mono_program_factory.cpp` | 242 | 11 | its program layout follows that file; `chunk_gated_delta_rule_seq_adapter` has the interface of upstream's adapter of the same name |
| `gated_delta/gdn_verify.py` | ours |  | 417 | 12 | Run R Gated DeltaNet decode steps in order in one device launch |
| `gated_delta/kernels/gdn_commit_reader.cpp` | ours |  | 29 | 3 | the commit kernels |
| `gated_delta/kernels/gdn_commit_writer.cpp` | ours |  | 25 | 3 | the commit kernels |
| `gated_delta/kernels/gdn_compat.h` | ours |  | 67 | 15 | one name for each compute-API call the kernels make, and partial-tile SFPU helpers on tt-metal's LLK entry points |
| `gated_delta/kernels/gdn_compute.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/compute/chunk_gated_delta_rule.cpp` (the "mono" program), Apache-2.0 | 344 | 35 | several heads per core; the q/k L2 norm and the q scale in the kernel; the WY inverse per 32 x 32 diagonal block; the gated RMSNorm of the output; the state update at float32 |
| `gated_delta/kernels/gdn_conv_compute.cpp` | ours |  | 38 | 4 | computes what upstream's `_causal_conv1d_decode_t1` and `_causal_conv1d_fir` compute (tt-metal v0.81.1, `models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py`) |
| `gated_delta/kernels/gdn_conv_reader.cpp` | ours |  | 136 | 9 | computes what upstream's `_causal_conv1d_decode_t1` and `_causal_conv1d_fir` compute (tt-metal v0.81.1, `models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py`) |
| `gated_delta/kernels/gdn_conv_writer.cpp` | ours |  | 43 | 6 | computes what upstream's `_causal_conv1d_decode_t1` and `_causal_conv1d_fir` compute (tt-metal v0.81.1, `models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py`) |
| `gated_delta/kernels/gdn_fast_reader.cpp` | ours |  | 239 | 13 | the verify step's fast data-movement path, written from the specification gdn-decode-step.md; it feeds `gdn_verify_compute.cpp` |
| `gated_delta/kernels/gdn_fast_writer.cpp` | ours |  | 151 | 14 | the verify step's fast data-movement path, written from the specification gdn-decode-step.md; it feeds `gdn_verify_compute.cpp` |
| `gated_delta/kernels/gdn_ops.h` | adapted | the tile helpers of `gdn_compute.cpp` (above), shared with the verify kernel; tt-metal v0.81.1, Apache-2.0 | 126 | 16 |  |
| `gated_delta/kernels/gdn_pconv_compute.cpp` | ours |  | 59 | 5 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pconv_reader.cpp` | ours |  | 43 | 5 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pconv_writer.cpp` | ours |  | 38 | 9 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pgates_compute.cpp` | ours |  | 36 | 5 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pgates_reader.cpp` | ours |  | 33 | 3 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pgates_writer.cpp` | ours |  | 21 | 5 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_reader.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/reader_chunk_gated_delta_rule.cpp` and `chunk_gdn_gate_read.hpp`, Apache-2.0 | 187 | 27 | flat token-major or head-major inputs with a column offset; several heads per core |
| `gated_delta/kernels/gdn_verify_compute.cpp` | adapted | the tile helpers of `gdn_ops.h` and `gdn_compute.cpp` (above); tt-metal v0.81.1, Apache-2.0 | 560 | 15 | R decode steps of the gated delta rule in order on one state, as a speculative verify runs them |
| `gated_delta/kernels/gdn_verify_reader.cpp` | adapted | the tile helpers of `gdn_reader.cpp` (above); tt-metal v0.81.1, Apache-2.0 | 399 | 19 | R rows of the decode step a call, the gates packed per group, and q, k and output-gate rows gathered for the grouped normalization |
| `gated_delta/kernels/gdn_verify_writer.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/writer_chunk_gated_delta_rule.cpp`, Apache-2.0 | 158 | 13 | multi-row recurrent states and slots, output row gathering, gated normalization and folded convolution |
| `gated_delta/kernels/gdn_writer.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/writer_chunk_gated_delta_rule.cpp`, Apache-2.0 | 40 | 11 | flat or head-major output; several heads per core |
| `gated_delta/mamba2.py` | ours |  | 86 | 6 | Run a Nemotron-H Mamba-2 mixer in TT-NN |
| `gated_delta/run_tests.sh` | ours |  | 27 | 1 | every check of `gated_delta/tests/`, then the examples |
| `gated_delta/tests/_verdict.py` | ours |  | 25 | 1 | The pass or fail verdict of the checks that print their comparisons (check.py, check_rows.py, check_decode.py, check_conv.py, check_ssm.py) |
| `gated_delta/tests/check.py` | ours |  | 156 | 11 | Compare chunked gated delta-rule prefill with an fp64 recurrence on ttsim or a device |
| `gated_delta/tests/check_commit.py` | ours |  | 31 | 7 | Check batched page copies against their sources, bit for bit, on ttsim or a device |
| `gated_delta/tests/check_conv.py` | ours |  | 87 | 9 | Compare causal conv1d with upstream device ops and an fp64 reference |
| `gated_delta/tests/check_decode.py` | ours |  | 59 | 8 | Compare one Gated DeltaNet decode step with an fp64 recurrence from random state |
| `gated_delta/tests/check_fast.py` | ours |  | 196 | 12 | Check the verify's fast path against its existing path, bit for bit, on ttsim or a device |
| `gated_delta/tests/check_kda.py` | ours |  | 80 | 6 | Compare the verify kernel's KDA mode with an fp64 recurrence using synthetic inputs |
| `gated_delta/tests/check_mixer.py` | ours |  | 103 | 4 | Compare the Mamba-2 mixer with a host fp64 reference using the device's stored weights |
| `gated_delta/tests/check_pconv.py` | ours |  | 65 | 10 | Check prompt convolution and state outputs against upstream ops, bit for bit |
| `gated_delta/tests/check_pgates.py` | ours |  | 39 | 7 | Check prompt gates against stock ttnn ops, bit for bit over logical columns |
| `gated_delta/tests/check_rows.py` | ours |  | 106 | 5 | Compare multi-row verification with chained decode steps and an fp64 recurrence |
| `gated_delta/tests/check_sigmoid_gate.py` | ours |  | 101 | 5 | compare Gated DeltaNet sigmoid output gate mode with a float64 reference |
| `gated_delta/tests/check_ssm.py` | ours |  | 85 | 5 | Compare Mamba-2 decode and verification with an fp64 SSM recurrence |
| `hub/README.md` | ours |  | 17 | 0 | documentation |
| `hub/dense-reader/CARD.md` | ours |  | 27 | 0 | the kernel card (documentation) |
| `hub/dense-reader/build.toml` | ours |  | 3 | 0 | kernel-builder's build configuration |
| `hub/dense-reader/example.py` | ours |  | 17 | 2 | a runnable example |
| `hub/dense-reader/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/dense-reader/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/dense-reader/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/dense-reader/tests/test_dense_reader.py` | ours |  | 63 | 8 | loads the kernel with `kernels.get_kernel`; its references are the repository tests' |
| `hub/dense-reader/torch-ext/dense_reader/__init__.py` | ours |  | 73 | 4 | the kernel's entry points (torch tensors in and out) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 106 | 35 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | a copy of `dense_reader/__init__.py` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/dense_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 190 | 10 | a copy of `dense_reader/kernels/dense_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/dense_reader.cpp` | ours |  | 119 | 5 | a copy of `dense_reader/kernels/dense_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/dense_wload.h` | ours |  | 54 | 2 | a copy of `dense_reader/kernels/dense_wload.h` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/dense_writer.cpp` | ours |  | 174 | 5 | a copy of `dense_reader/kernels/dense_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/linear.py` | ours |  | 500 | 8 | a copy of `dense_reader/linear.py`, its imports made relative (`hub/sync.py`) |
| `hub/lm-head-topk/CARD.md` | ours |  | 27 | 0 | the kernel card (documentation) |
| `hub/lm-head-topk/build.toml` | ours |  | 3 | 0 | kernel-builder's build configuration |
| `hub/lm-head-topk/example.py` | ours |  | 18 | 2 | a runnable example |
| `hub/lm-head-topk/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/lm-head-topk/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/lm-head-topk/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/lm-head-topk/tests/test_lm_head_topk.py` | ours |  | 53 | 6 | loads the kernel with `kernels.get_kernel`; its references are the repository tests' |
| `hub/lm-head-topk/torch-ext/lm_head_topk/__init__.py` | ours |  | 63 | 2 | the kernel's entry points (torch tensors in and out) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 106 | 35 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | a copy of `dense_reader/__init__.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/dense_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 190 | 10 | a copy of `dense_reader/kernels/dense_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/dense_reader.cpp` | ours |  | 119 | 5 | a copy of `dense_reader/kernels/dense_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/dense_wload.h` | ours |  | 54 | 2 | a copy of `dense_reader/kernels/dense_wload.h` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/dense_writer.cpp` | ours |  | 174 | 5 | a copy of `dense_reader/kernels/dense_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/linear.py` | ours |  | 500 | 8 | a copy of `dense_reader/linear.py`, its imports made relative (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/__init__.py` | ours |  | 1 | 1 | a copy of `lm_head_topk/__init__.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/head_pick.py` | ours |  | 148 | 8 | a copy of `lm_head_topk/head_pick.py`, its imports made relative (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/fast_head_compute.cpp` | ours |  | 30 | 2 | a copy of `lm_head_topk/kernels/fast_head_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/fast_head_reader.cpp` | ours |  | 73 | 4 | a copy of `lm_head_topk/kernels/fast_head_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/fast_head_writer.cpp` | ours |  | 105 | 4 | a copy of `lm_head_topk/kernels/fast_head_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/head_pick_compute.cpp` | ours |  | 27 | 3 | a copy of `lm_head_topk/kernels/head_pick_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/head_pick_reader.cpp` | ours |  | 76 | 4 | a copy of `lm_head_topk/kernels/head_pick_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/head_pick_records.cpp` | ours |  | 75 | 4 | a copy of `lm_head_topk/kernels/head_pick_records.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/head_pick_writer.cpp` | ours |  | 44 | 3 | a copy of `lm_head_topk/kernels/head_pick_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/lmhead.py` | ours |  | 124 | 2 | a copy of `lm_head_topk/lmhead.py`, its imports made relative (`hub/sync.py`) |
| `hub/moe/CARD.md` | ours |  | 27 | 0 | the kernel card (documentation) |
| `hub/moe/build.toml` | ours |  | 2 | 0 | kernel-builder's build configuration |
| `hub/moe/example.py` | ours |  | 19 | 2 | a runnable example |
| `hub/moe/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/moe/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/moe/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/moe/tests/test_moe.py` | ours |  | 75 | 8 | loads the kernel with `kernels.get_kernel`; its references are the repository tests' |
| `hub/moe/torch-ext/moe/__init__.py` | ours |  | 114 | 8 | the kernel's entry points (torch tensors in and out) |
| `hub/moe/torch-ext/moe/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 106 | 35 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/__init__.py` | ours |  | 1 | 1 | a copy of `moe/__init__.py` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe8_rows.h` | ours |  | 30 | 2 | a copy of `moe/kernels/moe8_rows.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_dn2_reader.cpp` | ours |  | 52 | 5 | a copy of `moe/kernels/moe_dn2_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_dn2_writer.cpp` | ours |  | 51 | 6 | a copy of `moe/kernels/moe_dn2_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_dn_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 30 | 5 | a copy of `moe/kernels/moe_dn_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_dn_reader.cpp` | ours |  | 47 | 5 | a copy of `moe/kernels/moe_dn_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_dn_writer.cpp` | ours |  | 14 | 3 | a copy of `moe/kernels/moe_dn_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_dnr2_writer.cpp` | ours |  | 57 | 5 | a copy of `moe/kernels/moe_dnr2_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_dnr_reader.cpp` | ours |  | 57 | 5 | a copy of `moe/kernels/moe_dnr_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_dn_reader.cpp` | ours |  | 90 | 5 | a copy of `moe/kernels/moe_fast_dn_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_dn_writer.cpp` | ours |  | 73 | 6 | a copy of `moe/kernels/moe_fast_dn_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_gu_compute.cpp` | ours |  | 49 | 7 | a copy of `moe/kernels/moe_fast_gu_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_gu_reader.cpp` | ours |  | 148 | 13 | a copy of `moe/kernels/moe_fast_gu_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_gu_writer.cpp` | ours |  | 124 | 6 | a copy of `moe/kernels/moe_fast_gu_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp.h` | ours |  | 33 | 1 | a copy of `moe/kernels/moe_grp.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 101 | 3 | a copy of `moe/kernels/moe_grp_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_plan.cpp` | ours |  | 88 | 7 | a copy of `moe/kernels/moe_grp_plan.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_reader.cpp` | ours |  | 156 | 8 | a copy of `moe/kernels/moe_grp_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_sum_compute.cpp` | ours |  | 14 | 1 | a copy of `moe/kernels/moe_grp_sum_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_sum_reader.cpp` | ours |  | 18 | 3 | a copy of `moe/kernels/moe_grp_sum_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_sum_writer.cpp` | ours |  | 13 | 3 | a copy of `moe/kernels/moe_grp_sum_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_writer.cpp` | ours |  | 64 | 5 | a copy of `moe/kernels/moe_grp_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_gu2_reader.cpp` | ours |  | 100 | 8 | a copy of `moe/kernels/moe_gu2_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_gu2_writer.cpp` | ours |  | 76 | 5 | a copy of `moe/kernels/moe_gu2_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_gu_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 72 | 4 | a copy of `moe/kernels/moe_gu_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_gu_reader.cpp` | ours |  | 69 | 7 | a copy of `moe/kernels/moe_gu_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_gu_writer.cpp` | ours |  | 34 | 3 | a copy of `moe/kernels/moe_gu_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_gur2_writer.cpp` | ours |  | 83 | 5 | a copy of `moe/kernels/moe_gur2_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_gur_reader.cpp` | ours |  | 126 | 9 | a copy of `moe/kernels/moe_gur_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_gur_writer.cpp` | ours |  | 42 | 3 | a copy of `moe/kernels/moe_gur_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_route.cpp` | ours |  | 246 | 19 | a copy of `moe/kernels/moe_route.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_router_fused_compute.cpp` | ours |  | 45 | 4 | a copy of `moe/kernels/moe_router_fused_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_router_fused_reader.cpp` | ours |  | 37 | 2 | a copy of `moe/kernels/moe_router_fused_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_router_fused_writer.cpp` | ours |  | 124 | 7 | a copy of `moe/kernels/moe_router_fused_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_router_math.h` | ours |  | 49 | 1 | a copy of `moe/kernels/moe_router_math.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_sigmoid_q30.h` | ours |  | 69 | 1 | a copy of `moe/kernels/moe_sigmoid_q30.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/moe8.py` | ours |  | 708 | 18 | a copy of `moe/moe8.py`, its imports made relative (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/moe_grouped.py` | ours |  | 383 | 7 | a copy of `moe/moe_grouped.py`, its imports made relative (`hub/sync.py`) |
| `hub/sync.py` | ours |  | 47 | 2 | writes the Hub projects' copies of the packages |
| `int4/README.md` | ours |  | 15 | 0 | documentation |
| `int4/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `int4/kernels/w4a16_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 68 | 6 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp` |
| `int4/kernels/w4a16_reader.cpp` | ours |  | 85 | 2 |  |
| `int4/kernels/w4a16_wload.h` | ours |  | 25 | 5 |  |
| `int4/kernels/w4a16_writer.cpp` | ours |  | 43 | 2 |  |
| `int4/kernels/w4dq_compute.cpp` | ours |  | 19 | 1 |  |
| `int4/kernels/w4dq_reader.cpp` | ours |  | 32 | 2 |  |
| `int4/kernels/w4dq_writer.cpp` | ours |  | 20 | 2 |  |
| `int4/tests/test_int4.py` | ours |  | 56 | 4 |  |
| `int4/w4a16.py` | ours |  | 150 | 13 |  |
| `lm_head_topk/README.md` | ours |  | 21 | 0 | documentation |
| `lm_head_topk/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `lm_head_topk/fast_head.py` | ours |  | 182 | 10 | single-dispatch K-innermost TRID-ring BFP4 LM head launcher and FastDeviceHead wrapper |
| `lm_head_topk/head_pick.py` | ours |  | 149 | 8 |  |
| `lm_head_topk/kernels/fast_head_compute.cpp` | ours |  | 30 | 2 | K-innermost FP32-dest LM head compute kernel |
| `lm_head_topk/kernels/fast_head_reader.cpp` | ours |  | 73 | 4 | TRID-ring subblock-major BFP4 LM head reader kernel |
| `lm_head_topk/kernels/fast_head_writer.cpp` | ours |  | 105 | 4 | TRID-ring writer with overlapped NaN-safe SWAR top-k scan for fast_head.py |
| `lm_head_topk/kernels/head_pick_compute.cpp` | ours |  | 27 | 3 |  |
| `lm_head_topk/kernels/head_pick_reader.cpp` | ours |  | 76 | 4 |  |
| `lm_head_topk/kernels/head_pick_records.cpp` | ours |  | 75 | 4 |  |
| `lm_head_topk/kernels/head_pick_writer.cpp` | ours |  | 44 | 3 |  |
| `lm_head_topk/lmhead.py` | ours |  | 125 | 2 |  |
| `lm_head_topk/tests/test_fast_head.py` | ours |  | 17 | 4 | device parity tests for lm_head_topk/fast_head.py against exact BF16 argmax |
| `lm_head_topk/tests/test_lm_head.py` | ours |  | 96 | 4 |  |
| `mhc/__init__.py` | ours |  | 2 | 1 | 4-stream mHC package exports |
| `mhc/kernels/mhc_down_up_compute.cpp` | ours |  | 72 | 7 | fused down-projection and 4-stream residual merge compute kernel |
| `mhc/kernels/mhc_down_up_reader.cpp` | ours |  | 105 | 8 | fused down-projection and 4-stream residual merge reader kernel |
| `mhc/kernels/mhc_down_up_writer.cpp` | ours |  | 147 | 6 | fused down-projection and 4-stream residual merge writer kernel |
| `mhc/kernels/mhc_mega_compute.cpp` | ours |  | 410 | 11 | single-dispatch 4-stream mHC mega-kernel compute (inject, RMSNorm, W_down, W_up, optional router) |
| `mhc/kernels/mhc_mega_reader.cpp` | ours |  | 349 | 23 | single-dispatch 4-stream mHC mega-kernel reader (live-face, compact gamma, local const, dual-NOC) |
| `mhc/kernels/mhc_mega_writer.cpp` | ours |  | 438 | 15 | single-dispatch 4-stream mHC mega-kernel writer (pack128 all-reduce, fast parallel Top-K, live-out) |
| `mhc/kernels/mhc_pre_compute.cpp` | ours |  | 66 | 4 | 4-stream mHC RMSNorm, gate projection, Sinkhorn-Knopp, and pre-mix compute kernel |
| `mhc/kernels/mhc_pre_reader.cpp` | ours |  | 74 | 7 | 4-stream mHC pre-mix reader kernel |
| `mhc/kernels/mhc_pre_writer.cpp` | ours |  | 38 | 2 | 4-stream mHC pre-mix writer kernel |
| `mhc/kernels/mhc_sfpu.h` | ours |  | 71 | 15 | SFPU helpers for 4-stream mHC kernels |
| `mhc/mega.py` | ours |  | 319 | 13 | single-dispatch 4-stream mHC mega-kernel host packers and launcher |
| `mhc/mhc4.py` | ours |  | 300 | 16 | 4-stream manifold Hyper-Connections host launchers and planners |
| `mhc/tests/test_mhc.py` | ours |  | 79 | 4 | device tests for 4-stream mHC kernels against float64 references |
| `mhc/tests/test_mhc_mega.py` | ours |  | 68 | 5 | device parity tests for mhc/mega.py against float32 reference |
| `moe/README.md` | ours |  | 53 | 0 | documentation |
| `moe/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `moe/kernels/moe8_rows.h` | ours |  | 30 | 2 |  |
| `moe/kernels/moe_dn2_reader.cpp` | ours |  | 52 | 5 |  |
| `moe/kernels/moe_dn2_writer.cpp` | ours |  | 51 | 6 |  |
| `moe/kernels/moe_dn_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 30 | 5 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp` |
| `moe/kernels/moe_dn_reader.cpp` | ours |  | 47 | 5 |  |
| `moe/kernels/moe_dn_writer.cpp` | ours |  | 14 | 3 |  |
| `moe/kernels/moe_dnr2_writer.cpp` | ours |  | 57 | 5 |  |
| `moe/kernels/moe_dnr_reader.cpp` | ours |  | 57 | 5 |  |
| `moe/kernels/moe_fast_dn_reader.cpp` | ours |  | 90 | 5 | TRID-ring + XROWS MoE down projection reader kernel |
| `moe/kernels/moe_fast_dn_writer.cpp` | ours |  | 73 | 6 | TRID-ring MoE down projection writer kernel |
| `moe/kernels/moe_fast_gu_compute.cpp` | ours |  | 49 | 7 | compact exact-width SiLU SwiGLU MoE gate/up compute kernel |
| `moe/kernels/moe_fast_gu_reader.cpp` | ours |  | 148 | 13 | TRID-ring + XROWS + compact/split_last MoE gate/up reader kernel |
| `moe/kernels/moe_fast_gu_writer.cpp` | ours |  | 124 | 6 | TRID-ring + compact/split_last MoE gate/up writer kernel |
| `moe/kernels/moe_grp.h` | ours |  | 33 | 1 | the walk the grouped expert kernels share, written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 101 | 3 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp`; written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_plan.cpp` | ours |  | 88 | 7 | written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_reader.cpp` | ours |  | 156 | 8 | written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_sum_compute.cpp` | ours |  | 14 | 1 | written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_sum_reader.cpp` | ours |  | 18 | 3 | written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_sum_writer.cpp` | ours |  | 13 | 3 | written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_writer.cpp` | ours |  | 64 | 5 | written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_gu2_reader.cpp` | ours |  | 100 | 8 |  |
| `moe/kernels/moe_gu2_writer.cpp` | ours |  | 76 | 5 |  |
| `moe/kernels/moe_gu_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 72 | 4 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp` |
| `moe/kernels/moe_gu_reader.cpp` | ours |  | 69 | 7 |  |
| `moe/kernels/moe_gu_writer.cpp` | ours |  | 34 | 3 |  |
| `moe/kernels/moe_gur2_writer.cpp` | ours |  | 83 | 5 |  |
| `moe/kernels/moe_gur_reader.cpp` | ours |  | 126 | 9 |  |
| `moe/kernels/moe_gur_writer.cpp` | ours |  | 42 | 3 |  |
| `moe/kernels/moe_route.cpp` | ours |  | 246 | 19 |  |
| `moe/kernels/moe_router_fused_compute.cpp` | ours |  | 45 | 4 | fused Split-K MoE router compute kernel |
| `moe/kernels/moe_router_fused_reader.cpp` | ours |  | 37 | 2 | fused Split-K MoE router reader kernel |
| `moe/kernels/moe_router_fused_writer.cpp` | ours |  | 124 | 7 | fused Split-K MoE router writer and top-k selector kernel |
| `moe/kernels/moe_router_math.h` | ours |  | 49 | 1 | shared math helpers for fused Split-K MoE routing |
| `moe/kernels/moe_sigmoid_q30.h` | ours |  | 69 | 1 | a fixed-point sigmoid table; `moe8.sigmoid_table()` regenerates it exactly (the test checks it) |
| `moe/moe8.py` | ours |  | 709 | 18 |  |
| `moe/moe_fast.py` | ours |  | 170 | 14 | TRID-ring + XROWS + compact fast MoE decode launchers consuming moe8.pack() tensors |
| `moe/moe_grouped.py` | ours |  | 384 | 7 | written from the specification moe-grouped-prefill.md |
| `moe/router_fused.py` | ours |  | 138 | 6 | fused Split-K MoE router host launcher and planner |
| `moe/tests/test_moe.py` | ours |  | 189 | 7 |  |
| `moe/tests/test_moe_fast.py` | ours |  | 40 | 6 | device parity tests for moe/moe_fast.py against moe/moe8.py |
| `moe/tests/test_moe_grouped.py` | ours |  | 204 | 6 | its references are the ones moe-grouped-prefill.md gives |
| `moe/tests/test_router_fused.py` | ours |  | 73 | 4 | device tests for fused Split-K MoE routing and shared-expert packing |
| `ple/__init__.py` | ours |  | 4 | 1 | Per-Layer Embedding package exports |
| `ple/fused.py` | ours |  | 211 | 22 | fused PLE gate and dilated-conv ring decode host launchers |
| `ple/gather.py` | ours |  | 215 | 7 | INT2-b32 PLE packing, n-gram hashing, and device gather launcher |
| `ple/kernels/ple_conv_ring_compute.cpp` | ours |  | 73 | 4 | fused PLE dilated-conv ring decode compute kernel |
| `ple/kernels/ple_conv_ring_reader.cpp` | ours |  | 78 | 6 | fused PLE dilated-conv ring decode reader kernel |
| `ple/kernels/ple_conv_ring_writer.cpp` | ours |  | 90 | 5 | fused PLE dilated-conv ring decode writer kernel |
| `ple/kernels/ple_gate_compute.cpp` | ours |  | 78 | 5 | fused PLE gate compute kernel |
| `ple/kernels/ple_gate_reader.cpp` | ours |  | 70 | 9 | fused PLE gate reader kernel |
| `ple/kernels/ple_gate_writer.cpp` | ours |  | 98 | 8 | fused PLE gate writer kernel |
| `ple/kernels/ple_gather_int2.cpp` | ours |  | 149 | 7 | INT2-b32 symmetric 128-dim PLE gather and RNE BF16 unpack kernel |
| `ple/kernels/ple_sfpu.h` | ours |  | 88 | 18 | SFPU helpers for fused PLE decode kernels |
| `ple/kernels/tok_advance_ring.cpp` | ours |  | 48 | 4 | single-core device token-ring advance kernel |
| `ple/tests/test_ple.py` | ours |  | 175 | 11 | device tests for INT2-b32 PLE gather, fused gate/conv ring, and token ring |
| `ple/tok_ring.py` | ours |  | 50 | 4 | device-side token-ring advance launcher |
| `prefill_glu/README.md` | ours |  | 31 | 0 | documentation |
| `prefill_glu/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `prefill_glu/glu_matmul.py` | ours |  | 203 | 6 | written from the specification glu-prefill-matmul.md |
| `prefill_glu/kernels/glu_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 80 | 9 | the K loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp`; written from the specification glu-prefill-matmul.md |
| `prefill_glu/kernels/glu_w.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in1_sender_writer_padding.cpp`; `ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in1_receiver_writer_padding.cpp` | 119 | 4 | the multicast handshake and the output writes follow those files; written from the specification glu-prefill-matmul.md |
| `prefill_glu/kernels/glu_x.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_padding.cpp`; `ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_receiver.cpp` | 53 | 4 | the multicast handshake follows those files; written from the specification glu-prefill-matmul.md |
| `prefill_glu/tests/test_glu_matmul.py` | ours |  | 188 | 10 | its references are the ones glu-prefill-matmul.md gives |
| `scripts/run_checks.sh` | ours |  | 23 | 1 | the package suites and seven examples (RUNNING.md) |
| `scripts/setup_ttsim.sh` | ours |  | 36 | 1 | the install for running on ttsim (RUNNING.md) |
| `ternary_matmul/README.md` | ours |  | 26 | 0 | documentation |
| `ternary_matmul/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `ternary_matmul/kernels/had_compute.cpp` | ours |  | 14 | 2 |  |
| `ternary_matmul/kernels/had_reader.cpp` | ours |  | 41 | 4 |  |
| `ternary_matmul/kernels/had_writer.cpp` | ours |  | 25 | 3 |  |
| `ternary_matmul/kernels/t2_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 102 | 6 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp`; uses tt-llk's internal srcA unpacker reconfiguration for BFP2_b |
| `ternary_matmul/kernels/t2_reader.cpp` | ours |  | 140 | 8 |  |
| `ternary_matmul/kernels/t2_wload.h` | ours |  | 36 | 5 |  |
| `ternary_matmul/kernels/t2_writer.cpp` | ours |  | 76 | 3 |  |
| `ternary_matmul/kernels/t2m_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 76 | 6 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp`; uses tt-llk's internal srcA unpacker reconfiguration for BFP2_b |
| `ternary_matmul/kernels/t2m_reader.cpp` | ours |  | 50 | 4 |  |
| `ternary_matmul/kernels/t2m_writer.cpp` | ours |  | 40 | 2 |  |
| `ternary_matmul/t2.py` | ours |  | 347 | 18 |  |
| `ternary_matmul/tests/test_ternary.py` | ours |  | 127 | 8 |  |
| `tests/test_host_guards.py` | ours |  | 654 | 7 | argument and cache guards run on the host with a stand-in ttnn |
| `tests/test_origins.py` | ours |  | 23 | 4 | every tracked file is listed in ORIGINS.md exactly once |
## Method

All counts are from a run on 2026-11-24 over the files of this tree (on `d600eca` with this change), against the version
this repository pins, tt-metal v0.81.1. The files the 0.1.2 fixes and release touched (`CHANGELOG.md`,
`dense_reader/kernels/dense_writer.cpp`, `dense_reader/linear.py`, `dense_reader/tests/test_dense_reader.py`,
`ternary_matmul/kernels/t2_writer.cpp`, `ternary_matmul/t2.py`, `ternary_matmul/tests/test_ternary.py`) were counted
again on 2026-11-28 against the same trees.
The files the 2026-12-03 changes add or change were counted on 2026-12-03 (both columns) against tt-metal's source
checkout at tag `v0.81.1` and the `ttnn` 0.81.1 wheel's tree without the SFPI compiler unpacked into it (29,851 text
files together); the lines found there are license headers, include lines, calls of public APIs and loop idioms. The
token comparison below was not rerun for them.
The files the 2026-12-04 changes add or change were counted on 2026-12-04 (both columns) against the same two trees
(29,897 text files read as UTF-8, the SFPI compiler and `.git` left out); the lines found there are license headers,
include lines, calls of public APIs and loop idioms. The token comparison below was not rerun for them.
The Hub projects (`hub/`) and the files their change touches (`.gitignore`, `AGENTS.md`, `CHANGELOG.md`, `README.md`,
`tests/test_origins.py`) were counted on 2026-12-04 (both columns) against tt-metal's source checkout at tag `v0.81.1`
with its submodules and the `ttnn` 0.81.1 wheel's `ttnn` package without the SFPI compiler (31,514 text files read as
UTF-8, `.git` left out); over eight files of the tree (`common/device.py`, `moe/moe8.py` and six more) the same count
gives the "Lines in tt-metal" their rows hold. A copy under `hub/*/torch-ext/*/_tensix_kernels/` keeps its source's
class and "Source"; its Python files differ from their sources only in the dropped sys.path line and the relative
imports. The token comparison below was not rerun for them.
The files the 2026-12-07 changes add or update (35 new files across `mhc/`, `ple/`, `moe/`, `gated_delta/`, and `hub/moe/`, plus 18 updated files, `README.md`, and `CHANGELOG.md`) were counted on 2026-12-07 (both columns) against the same `tt-metal` v0.81.1 and `ttnn` 0.81.1 line index; the lines found there are license headers, include lines, calls of public APIs and loop idioms. The token comparison below was not rerun for them.
`CHANGELOG.md` and `attention/tests/test_attention.py` were counted again on 2026-12-12 after the attention trace
check fix (both columns), against the same `tt-metal` v0.81.1 line index.
`CHANGELOG.md` and `int4/tests/test_int4.py` were counted again on 2026-12-12 after the int4 dequantize test fix, the same way.
For the 0.1.3 fixes, the "Lines compared" column of every row was recounted on 2026-11-28 (`git ls-files`, lines of
30 or more characters after whitespace normalization) and `tests/test_host_guards.py` was added. The "Lines in
tt-metal" column and the token comparison below were not rerun: they still describe the earlier runs, and the new
file's row had no count there ("n/a") until the 2026-12-04 count above.

1. **Line comparison.** Every line of 30 or more characters (whitespace-normalized), every line counted and duplicates
   included, of each file in the table was looked up in tt-metal v0.81.1 (its source checkout at tag `v0.81.1`,
   24,522 text files, plus the runtime tree of the `ttnn` 0.81.1 wheel, 6,665) and in
   transformers v5.13.0 (5,909), the GPTQ reference implementation
   [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) (commit `2d65066`, 41),
   [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ) (commit `9f7d370`, 172) and
   [llama.cpp](https://github.com/ggml-org/llama.cpp) (commit `d3c3e24`, 4,152). Of 10,757 lines
   compared, 728 are found in tt-metal's tree and 1 only in one of the other four trees. In the files of class
   "adapted", the lines found include lines of the tt-metal files they are adapted from (their rows give the counts);
   elsewhere they are license headers, import lines, calls of public APIs and common idioms.
2. **Tokens.** Each of the 116 `.py`, `.cpp`, `.h` and `.sh` files was compared with every Python, C, C++, CUDA and
   shell file of the same trees as a set of distinct 10-token sequences (comments dropped, and docstrings for Python):
   at most 36.84 % of a file's distinct sequences occur in any one upstream file (the highest is `conftest.py`, closest
   to `tt-metal/.github/actions/scripts/test_release_failure_tickets.py`; a file of 5 lines compared, so few sequences); 58 files reach 2.5 % or more. Among
   the files of class "ours" with 50 or more lines compared, the highest is 16.18 % (`gated_delta/kernels/gdn_compat.h`).
3. **Build.** Every kernel is compiled by tt-metal's JIT from stock tt-metal v0.81.1 headers when the tests run (on
   ttsim), so none uses a header, function or constant that stock tt-metal lacks.

## Third-party model code and configs

| File | Upstream | Revision | License |
|---|---|---|---|
| `gated_delta/kernels/gdn_compute.cpp` | [tenstorrent/tt-metal](https://github.com/tenstorrent/tt-metal) | v0.81.1 | Apache-2.0 |
| `gated_delta/kernels/gdn_reader.cpp` | tenstorrent/tt-metal | v0.81.1 | Apache-2.0 |
| `gated_delta/kernels/gdn_writer.cpp` | tenstorrent/tt-metal | v0.81.1 | Apache-2.0 |
| `gated_delta/kernels/gdn_ops.h` | tenstorrent/tt-metal | v0.81.1 | Apache-2.0 |
| `gated_delta/kernels/gdn_verify_compute.cpp` | tenstorrent/tt-metal | v0.81.1 | Apache-2.0 |
| `gated_delta/kernels/gdn_verify_reader.cpp` | tenstorrent/tt-metal | v0.81.1 | Apache-2.0 |
| `gated_delta/kernels/gdn_verify_writer.cpp` | tenstorrent/tt-metal | v0.81.1 | Apache-2.0 |

tt-metal's `chunk_gated_delta_rule` op is itself derived from flash-linear-attention's `naive_chunk_gated_delta_rule`
(https://github.com/fla-org/flash-linear-attention, MIT); [NOTICE](NOTICE) reproduces that license. No model code or
model configuration is included.
