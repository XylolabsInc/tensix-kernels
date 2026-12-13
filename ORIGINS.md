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
| `CHANGELOG.md` | ours |  | 130 | 0 | release notes |
| `CLAUDE.md` | ours |  | 124 | 0 | symbolic link to AGENTS.md |
| `README.md` | ours |  | 62 | 1 | documentation |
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
| `attention/kernels/sdpa_sink_compute.cpp` | ours |  | 102 | 13 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `attention/kernels/sdpa_sink_merge_compute.cpp` | ours |  | 47 | 7 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `attention/kernels/sdpa_sink_merge_reader.cpp` | ours |  | 27 | 4 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `attention/kernels/sdpa_sink_reader.cpp` | ours |  | 153 | 14 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `attention/kernels/sdpa_sink_writer.cpp` | ours |  | 42 | 4 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `attention/prep.py` | ours |  | 369 | 13 | written from the specification attention-prep.md |
| `attention/prep_kv.py` | ours |  | 169 | 22 | single-dispatch decode attention prep + direct Q + direct BFP8 paged KV update launcher |
| `attention/sdpa_sink.py` | ours |  | 176 | 14 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `attention/tests/test_attention.py` | ours |  | 272 | 9 | its float64 reference is the one attention-prep.md gives |
| `attention/tests/test_prep_kv.py` | ours |  | 75 | 3 | device parity tests for attention/prep_kv.py against float32 reference |
| `attention/tests/test_sdpa_sink.py` | ours |  | 173 | 5 | multi-tile and Split-K decode parity tests for `attention/sdpa_sink.py` |
| `common/__init__.py` | ours |  | 2 | 1 |  |
| `common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | `read_vcs` follows the read-VC assignment of tt-metal's `matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp`; the rest is ours |
| `common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | the SFPU functions take the form of tt-metal's `calculate_silu` (`ckernel_sfpu_silu.h`), and the "rows" helpers (`silu_rows`, `mul_rows`, ...) that of the helpers of the same names in tt-metal's `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp`; its shared lines are that form (loop header, `dst_reg` access, the bf16 convert) and include lines |
| `common/kernels/split.h` | ours |  | 19 | 1 | the split loaders' chunk pattern |
| `common/source.py` | ours |  | 18 | 1 | kernel source loader (header inlining) |
| `common/testing.py` | ours |  | 21 | 2 |  |
| `conftest.py` | ours |  | 7 | 4 |  |
| `dense_reader/README.md` | ours |  | 28 | 0 | documentation |
| `dense_reader/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `dense_reader/fast_linear.py` | ours |  | 400 | 15 | subblock-major contiguous TRID-ring decode and prefill linear op |
| `dense_reader/fast_rmsnorm.py` | ours |  | 238 | 17 | multi-core single-row decode RMSNorm op |
| `dense_reader/kernels/dense_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 206 | 11 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp` |
| `dense_reader/kernels/dense_reader.cpp` | ours |  | 119 | 5 |  |
| `dense_reader/kernels/dense_wload.h` | ours |  | 54 | 2 |  |
| `dense_reader/kernels/dense_writer.cpp` | ours |  | 174 | 5 |  |
| `dense_reader/kernels/fast_gated_gnorm_compute.cpp` | ours |  | 39 | 9 | FP32 gated group RMSNorm compute kernel for `fast_rmsnorm.py` |
| `dense_reader/kernels/fast_gated_gnorm_reader.cpp` | ours |  | 62 | 6 | 64B-aligned row-0 reader kernel for `gated_group_rmsnorm` |
| `dense_reader/kernels/fast_gated_gnorm_writer.cpp` | ours |  | 64 | 8 | packed tile unpacker and writer kernel for `gated_group_rmsnorm` |
| `dense_reader/kernels/fast_linear_compute.cpp` | ours |  | 79 | 2 | K-innermost FP32-dest compute kernel for `fast_linear.py` |
| `dense_reader/kernels/fast_linear_prefill_compute.cpp` | ours |  | 83 | 5 | L1-accumulating K-chunked prefill compute kernel for `fast_linear.py` |
| `dense_reader/kernels/fast_linear_prefill_reader.cpp` | ours |  | 31 | 2 | bank-staggered activation reader kernel for `fast_linear.py` prefill |
| `dense_reader/kernels/fast_linear_prefill_writer.cpp` | ours |  | 77 | 2 | weight loader and output writer kernel for `fast_linear.py` prefill |
| `dense_reader/kernels/fast_linear_reader.cpp` | ours |  | 118 | 8 | TRID-ring weight and activation reader kernel for `fast_linear.py` |
| `dense_reader/kernels/fast_linear_writer.cpp` | ours |  | 100 | 3 | TRID-ring split weight loader and output writer kernel for `fast_linear.py` |
| `dense_reader/kernels/fast_rmsnorm_compute.cpp` | ours |  | 63 | 11 | FP32 reduction and scale compute kernel for `fast_rmsnorm.py` |
| `dense_reader/kernels/fast_rmsnorm_reader.cpp` | ours |  | 195 | 13 | 64B-aligned row-0 reader kernel for `fast_rmsnorm.py` |
| `dense_reader/kernels/fast_rmsnorm_writer.cpp` | ours |  | 123 | 7 | tile writer kernel for `fast_rmsnorm.py` |
| `dense_reader/kernels/reduce2_add_rmsnorm_compute.cpp` | ours |  | 124 | 16 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/kernels/reduce2_add_rmsnorm_reader.cpp` | ours |  | 111 | 10 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/kernels/reduce2_add_rmsnorm_writer.cpp` | ours |  | 201 | 13 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/kernels/reduce2_post_rmsnorm_compute.cpp` | ours |  | 137 | 15 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/kernels/reduce2_post_rmsnorm_reader.cpp` | ours |  | 120 | 11 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/kernels/reduce2_post_rmsnorm_writer.cpp` | ours |  | 181 | 11 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/kernels/reduce2_unpack_compute.cpp` | ours |  | 29 | 8 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/kernels/reduce2_unpack_reader.cpp` | ours |  | 27 | 9 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/kernels/reduce2_unpack_writer.cpp` | ours |  | 43 | 8 | fused 1-rank / 2-rank dense-L1 partial reduction, unpack, and RMSNorm kernel |
| `dense_reader/linear.py` | ours |  | 518 | 9 |  |
| `dense_reader/tests/test_dense_reader.py` | ours |  | 190 | 8 |  |
| `dense_reader/tests/test_fast_linear_host.py` | ours |  | 104 | 4 | host-only unit tests for `fast_linear.py` |
| `dense_reader/tests/test_fast_rmsnorm.py` | ours |  | 87 | 2 | silicon parity tests for `dense_reader/fast_rmsnorm.py` |
| `dense_reader/tests/test_fast_rmsnorm_host.py` | ours |  | 9 | 1 | host-only unit tests for `fast_rmsnorm.py` |
| `dense_reader/tests/test_wave5_host.py` | ours |  | 62 | 2 | copy of attention/sdpa_sink.py (hub/sync.py) |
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
| `gated_delta/ORIGINS.md` | ours |  | 16 | 0 | documentation added to the inventory after the original comparison |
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
| `gated_delta/gdn_verify.py` | ours |  | 429 | 14 | Run R Gated DeltaNet decode steps in order in one device launch |
| `gated_delta/kernels/gdn_commit_reader.cpp` | ours |  | 29 | 3 | the commit kernels |
| `gated_delta/kernels/gdn_commit_writer.cpp` | ours |  | 25 | 3 | the commit kernels |
| `gated_delta/kernels/gdn_compat.h` | ours |  | 67 | 15 | one name for each compute-API call the kernels make, and partial-tile SFPU helpers on tt-metal's LLK entry points |
| `gated_delta/kernels/gdn_compute.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/compute/chunk_gated_delta_rule.cpp` (the "mono" program), Apache-2.0 | 344 | 35 | several heads per core; the q/k L2 norm and the q scale in the kernel; the WY inverse per 32 x 32 diagonal block; the gated RMSNorm of the output; the state update at float32 |
| `gated_delta/kernels/gdn_conv_compute.cpp` | ours |  | 38 | 4 | computes what upstream's `_causal_conv1d_decode_t1` and `_causal_conv1d_fir` compute (tt-metal v0.81.1, `models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py`) |
| `gated_delta/kernels/gdn_conv_reader.cpp` | ours |  | 136 | 9 | computes what upstream's `_causal_conv1d_decode_t1` and `_causal_conv1d_fir` compute (tt-metal v0.81.1, `models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py`) |
| `gated_delta/kernels/gdn_conv_writer.cpp` | ours |  | 43 | 6 | computes what upstream's `_causal_conv1d_decode_t1` and `_causal_conv1d_fir` compute (tt-metal v0.81.1, `models/experimental/gated_attention_gated_deltanet/tt/ttnn_gated_deltanet.py`) |
| `gated_delta/kernels/gdn_fast_reader.cpp` | ours |  | 239 | 13 | the verify step's fast data-movement path, written from the specification gdn-decode-step.md; it feeds `gdn_verify_compute.cpp` |
| `gated_delta/kernels/gdn_fast_writer.cpp` | ours |  | 155 | 14 | the verify step's fast data-movement path, written from the specification gdn-decode-step.md; it feeds `gdn_verify_compute.cpp` |
| `gated_delta/kernels/gdn_ops.h` | adapted | the tile helpers of `gdn_compute.cpp` (above), shared with the verify kernel; tt-metal v0.81.1, Apache-2.0 | 126 | 16 |  |
| `gated_delta/kernels/gdn_pconv_compute.cpp` | ours |  | 59 | 5 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pconv_reader.cpp` | ours |  | 43 | 5 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pconv_writer.cpp` | ours |  | 38 | 9 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pgates_compute.cpp` | ours |  | 36 | 5 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pgates_reader.cpp` | ours |  | 33 | 3 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_pgates_writer.cpp` | ours |  | 21 | 5 | bit for bit with upstream's `_causal_conv1d_fir` and the gate ops of its prefill, by using the same SFPU operations in the same order |
| `gated_delta/kernels/gdn_reader.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/reader_chunk_gated_delta_rule.cpp` and `chunk_gdn_gate_read.hpp`, Apache-2.0 | 187 | 27 | flat token-major or head-major inputs with a column offset; several heads per core |
| `gated_delta/kernels/gdn_verify_compute.cpp` | adapted | the tile helpers of `gdn_ops.h` and `gdn_compute.cpp` (above); tt-metal v0.81.1, Apache-2.0 | 560 | 15 | R decode steps of the gated delta rule in order on one state, as a speculative verify runs them |
| `gated_delta/kernels/gdn_verify_reader.cpp` | adapted | the tile helpers of `gdn_reader.cpp` (above); tt-metal v0.81.1, Apache-2.0 | 400 | 20 | R rows of the decode step a call, the gates packed per group, and q, k and output-gate rows gathered for the grouped normalization |
| `gated_delta/kernels/gdn_verify_writer.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/writer_chunk_gated_delta_rule.cpp`, Apache-2.0 | 161 | 14 | multi-row recurrent states and slots, output row gathering, gated normalization and folded convolution |
| `gated_delta/kernels/gdn_writer.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/writer_chunk_gated_delta_rule.cpp`, Apache-2.0 | 40 | 11 | flat or head-major output; several heads per core |
| `gated_delta/mamba2.py` | ours |  | 86 | 6 | Run a Nemotron-H Mamba-2 mixer in TT-NN |
| `gated_delta/run_tests.sh` | ours |  | 27 | 1 | every check of `gated_delta/tests/`, then the examples |
| `gated_delta/tests/_verdict.py` | ours |  | 25 | 1 | The pass or fail verdict of the checks that print their comparisons (check.py, check_rows.py, check_decode.py, check_conv.py, check_ssm.py) |
| `gated_delta/tests/check.py` | ours |  | 156 | 11 | Compare chunked gated delta-rule prefill with an fp64 recurrence on ttsim or a device |
| `gated_delta/tests/check_commit.py` | ours |  | 31 | 7 | Check batched page copies against their sources, bit for bit, on ttsim or a device |
| `gated_delta/tests/check_conv.py` | ours |  | 87 | 9 | Compare causal conv1d with upstream device ops and an fp64 reference |
| `gated_delta/tests/check_decode.py` | ours |  | 59 | 8 | Compare one Gated DeltaNet decode step with an fp64 recurrence from random state |
| `gated_delta/tests/check_fast.py` | ours |  | 197 | 12 | Check the verify's fast path against its existing path, bit for bit, on ttsim or a device |
| `gated_delta/tests/check_kda.py` | ours |  | 80 | 6 | Compare the verify kernel's KDA mode with an fp64 recurrence using synthetic inputs |
| `gated_delta/tests/check_mixer.py` | ours |  | 103 | 4 | Compare the Mamba-2 mixer with a host fp64 reference using the device's stored weights |
| `gated_delta/tests/check_pconv.py` | ours |  | 65 | 10 | Check prompt convolution and state outputs against upstream ops, bit for bit |
| `gated_delta/tests/check_pgates.py` | ours |  | 39 | 7 | Check prompt gates against stock ttnn ops, bit for bit over logical columns |
| `gated_delta/tests/check_rows.py` | ours |  | 106 | 5 | Compare multi-row verification with chained decode steps and an fp64 recurrence |
| `gated_delta/tests/check_sigmoid_gate.py` | ours |  | 101 | 5 | compare Gated DeltaNet sigmoid output gate mode with a float64 reference |
| `gated_delta/tests/check_ssm.py` | ours |  | 85 | 5 | Compare Mamba-2 decode and verification with an fp64 SSM recurrence |
| `hub/README.md` | ours |  | 27 | 0 | documentation |
| `hub/attention-prep-grouped/CARD.md` | ours |  | 31 | 0 | the kernel card (documentation) |
| `hub/attention-prep-grouped/build.toml` | ours |  | 4 | 0 | kernel-builder's build configuration |
| `hub/attention-prep-grouped/example.py` | ours |  | 6 | 1 | a runnable example |
| `hub/attention-prep-grouped/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/attention-prep-grouped/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/attention-prep-grouped/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/__init__.py` | ours |  | 38 | 1 | the kernel's entry points |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/__init__.py` | ours |  | 1 | 1 | a copy of `attention/__init__.py` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/join_compute.cpp` | ours |  | 13 | 5 | a copy of `attention/kernels/join_compute.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/join_reader.cpp` | ours |  | 51 | 11 | a copy of `attention/kernels/join_reader.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/join_writer.cpp` | ours |  | 14 | 3 | a copy of `attention/kernels/join_writer.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_compute.cpp` | ours |  | 55 | 9 | a copy of `attention/kernels/prep_compute.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_gate.cpp` | ours |  | 32 | 5 | a copy of `attention/kernels/prep_gate.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_kv_gate_mover.cpp` | ours |  | 22 | 2 | a copy of `attention/kernels/prep_kv_gate_mover.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_kv_k_reader.cpp` | ours |  | 87 | 3 | a copy of `attention/kernels/prep_kv_k_reader.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_kv_kv_writer.cpp` | ours |  | 32 | 5 | a copy of `attention/kernels/prep_kv_kv_writer.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_kv_q_reader.cpp` | ours |  | 56 | 3 | a copy of `attention/kernels/prep_kv_q_reader.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_kv_q_writer.cpp` | ours |  | 12 | 2 | a copy of `attention/kernels/prep_kv_q_writer.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_kv_qk_compute.cpp` | ours |  | 113 | 6 | a copy of `attention/kernels/prep_kv_qk_compute.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_kv_v_compute.cpp` | ours |  | 10 | 1 | a copy of `attention/kernels/prep_kv_v_compute.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_kv_v_reader.cpp` | ours |  | 55 | 2 | a copy of `attention/kernels/prep_kv_v_reader.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_reader.cpp` | ours |  | 96 | 13 | a copy of `attention/kernels/prep_reader.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/prep_writer.cpp` | ours |  | 84 | 5 | a copy of `attention/kernels/prep_writer.cpp` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_compute.cpp` | ours |  | 102 | 13 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_merge_compute.cpp` | ours |  | 47 | 7 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_merge_reader.cpp` | ours |  | 27 | 4 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_reader.cpp` | ours |  | 153 | 14 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_writer.cpp` | ours |  | 42 | 4 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/prep.py` | ours |  | 368 | 13 | a copy of `attention/prep.py` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/prep_kv.py` | ours |  | 168 | 22 | a copy of `attention/prep_kv.py` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/sdpa_sink.py` | ours |  | 175 | 14 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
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
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | a copy of `dense_reader/__init__.py` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/dense_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 206 | 11 | a copy of `dense_reader/kernels/dense_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/dense_reader.cpp` | ours |  | 119 | 5 | a copy of `dense_reader/kernels/dense_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/dense_wload.h` | ours |  | 54 | 2 | a copy of `dense_reader/kernels/dense_wload.h` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/dense_writer.cpp` | ours |  | 174 | 5 | a copy of `dense_reader/kernels/dense_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_compute.cpp` | ours |  | 39 | 9 | a copy of `dense_reader/kernels/fast_gated_gnorm_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_reader.cpp` | ours |  | 62 | 6 | a copy of `dense_reader/kernels/fast_gated_gnorm_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_writer.cpp` | ours |  | 64 | 8 | a copy of `dense_reader/kernels/fast_gated_gnorm_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_linear_compute.cpp` | ours |  | 79 | 2 | a copy of `dense_reader/kernels/fast_linear_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_compute.cpp` | ours |  | 83 | 5 | a copy of `dense_reader/kernels/fast_linear_prefill_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_reader.cpp` | ours |  | 31 | 2 | a copy of `dense_reader/kernels/fast_linear_prefill_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_writer.cpp` | ours |  | 77 | 2 | a copy of `dense_reader/kernels/fast_linear_prefill_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_linear_reader.cpp` | ours |  | 118 | 8 | a copy of `dense_reader/kernels/fast_linear_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_linear_writer.cpp` | ours |  | 100 | 3 | a copy of `dense_reader/kernels/fast_linear_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_compute.cpp` | ours |  | 63 | 11 | a copy of `dense_reader/kernels/fast_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_reader.cpp` | ours |  | 195 | 13 | a copy of `dense_reader/kernels/fast_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_writer.cpp` | ours |  | 123 | 7 | a copy of `dense_reader/kernels/fast_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_compute.cpp` | ours |  | 124 | 16 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_reader.cpp` | ours |  | 111 | 10 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_writer.cpp` | ours |  | 201 | 13 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_compute.cpp` | ours |  | 137 | 15 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_reader.cpp` | ours |  | 120 | 11 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_writer.cpp` | ours |  | 181 | 11 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_unpack_compute.cpp` | ours |  | 29 | 8 | a copy of `dense_reader/kernels/reduce2_unpack_compute.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_unpack_reader.cpp` | ours |  | 27 | 9 | a copy of `dense_reader/kernels/reduce2_unpack_reader.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/kernels/reduce2_unpack_writer.cpp` | ours |  | 43 | 8 | a copy of `dense_reader/kernels/reduce2_unpack_writer.cpp` (`hub/sync.py`) |
| `hub/dense-reader/torch-ext/dense_reader/_tensix_kernels/dense_reader/linear.py` | ours |  | 517 | 9 | a copy of `dense_reader/linear.py`, its imports made relative (`hub/sync.py`) |
| `hub/fast-linear/CARD.md` | ours |  | 29 | 0 | the kernel card (documentation) |
| `hub/fast-linear/build.toml` | ours |  | 3 | 0 | kernel-builder's build configuration |
| `hub/fast-linear/example.py` | ours |  | 14 | 2 | a runnable example |
| `hub/fast-linear/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/fast-linear/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/fast-linear/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/fast-linear/torch-ext/fast_linear/__init__.py` | ours |  | 57 | 2 | the kernel's entry points |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | a copy of `dense_reader/__init__.py` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/dense_reader/fast_linear.py` | ours |  | 399 | 15 | a copy of `dense_reader/fast_linear.py` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/dense_reader/kernels/fast_linear_compute.cpp` | ours |  | 79 | 2 | a copy of `dense_reader/kernels/fast_linear_compute.cpp` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_compute.cpp` | ours |  | 83 | 5 | a copy of `dense_reader/kernels/fast_linear_prefill_compute.cpp` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_reader.cpp` | ours |  | 31 | 2 | a copy of `dense_reader/kernels/fast_linear_prefill_reader.cpp` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_writer.cpp` | ours |  | 77 | 2 | a copy of `dense_reader/kernels/fast_linear_prefill_writer.cpp` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/dense_reader/kernels/fast_linear_reader.cpp` | ours |  | 118 | 8 | a copy of `dense_reader/kernels/fast_linear_reader.cpp` (`hub/sync.py`) |
| `hub/fast-linear/torch-ext/fast_linear/_tensix_kernels/dense_reader/kernels/fast_linear_writer.cpp` | ours |  | 100 | 3 | a copy of `dense_reader/kernels/fast_linear_writer.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/CARD.md` | ours |  | 24 | 0 | the kernel card (documentation) |
| `hub/fast-rmsnorm/build.toml` | ours |  | 3 | 0 | kernel-builder's build configuration |
| `hub/fast-rmsnorm/example.py` | ours |  | 14 | 2 | a runnable example |
| `hub/fast-rmsnorm/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/fast-rmsnorm/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/fast-rmsnorm/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/__init__.py` | ours |  | 38 | 3 | the kernel's entry points |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | a copy of `dense_reader/__init__.py` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/fast_rmsnorm.py` | ours |  | 237 | 17 | a copy of `dense_reader/fast_rmsnorm.py` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_compute.cpp` | ours |  | 63 | 11 | a copy of `dense_reader/kernels/fast_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_reader.cpp` | ours |  | 195 | 13 | a copy of `dense_reader/kernels/fast_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_writer.cpp` | ours |  | 123 | 7 | a copy of `dense_reader/kernels/fast_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_compute.cpp` | ours |  | 124 | 16 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_reader.cpp` | ours |  | 111 | 10 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_writer.cpp` | ours |  | 201 | 13 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_compute.cpp` | ours |  | 137 | 15 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_reader.cpp` | ours |  | 120 | 11 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_writer.cpp` | ours |  | 181 | 11 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_unpack_compute.cpp` | ours |  | 29 | 8 | a copy of `dense_reader/kernels/reduce2_unpack_compute.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_unpack_reader.cpp` | ours |  | 27 | 9 | a copy of `dense_reader/kernels/reduce2_unpack_reader.cpp` (`hub/sync.py`) |
| `hub/fast-rmsnorm/torch-ext/fast_rmsnorm/_tensix_kernels/dense_reader/kernels/reduce2_unpack_writer.cpp` | ours |  | 43 | 8 | a copy of `dense_reader/kernels/reduce2_unpack_writer.cpp` (`hub/sync.py`) |
| `hub/gated-delta/CARD.md` | ours |  | 31 | 0 | the kernel card (documentation) |
| `hub/gated-delta/build.toml` | ours |  | 3 | 0 | kernel-builder's build configuration |
| `hub/gated-delta/example.py` | ours |  | 12 | 2 | a runnable example |
| `hub/gated-delta/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/gated-delta/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/gated-delta/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/gated-delta/torch-ext/gated_delta/__init__.py` | ours |  | 45 | 1 | the kernel's entry points |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/gdn_commit.py` | ours |  | 61 | 5 | a copy of `gated_delta/gdn_commit.py` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/gdn_conv.py` | ours |  | 93 | 7 | a copy of `gated_delta/gdn_conv.py` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/gdn_decode.py` | ours |  | 19 | 1 | a copy of `gated_delta/gdn_decode.py` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/gdn_pconv.py` | ours |  | 157 | 19 | a copy of `gated_delta/gdn_pconv.py` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/gdn_scan.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/chunk_gdn_mono_program_factory.cpp` | 242 | 11 | a copy of `gated_delta/gdn_scan.py` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/gdn_verify.py` | ours |  | 429 | 14 | a copy of `gated_delta/gdn_verify.py` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_commit_reader.cpp` | ours |  | 29 | 3 | a copy of `gated_delta/kernels/gdn_commit_reader.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_commit_writer.cpp` | ours |  | 25 | 3 | a copy of `gated_delta/kernels/gdn_commit_writer.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_compat.h` | ours |  | 67 | 15 | a copy of `gated_delta/kernels/gdn_compat.h` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_compute.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/compute/chunk_gated_delta_rule.cpp` (the "mono" program), Apache-2.0 | 344 | 35 | a copy of `gated_delta/kernels/gdn_compute.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_conv_compute.cpp` | ours |  | 38 | 4 | a copy of `gated_delta/kernels/gdn_conv_compute.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_conv_reader.cpp` | ours |  | 136 | 9 | a copy of `gated_delta/kernels/gdn_conv_reader.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_conv_writer.cpp` | ours |  | 43 | 6 | a copy of `gated_delta/kernels/gdn_conv_writer.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_fast_reader.cpp` | ours |  | 239 | 13 | a copy of `gated_delta/kernels/gdn_fast_reader.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_fast_writer.cpp` | ours |  | 155 | 14 | a copy of `gated_delta/kernels/gdn_fast_writer.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_ops.h` | adapted | the tile helpers of `gdn_compute.cpp` (above), shared with the verify kernel; tt-metal v0.81.1, Apache-2.0 | 126 | 16 | a copy of `gated_delta/kernels/gdn_ops.h` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_pconv_compute.cpp` | ours |  | 59 | 5 | a copy of `gated_delta/kernels/gdn_pconv_compute.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_pconv_reader.cpp` | ours |  | 43 | 5 | a copy of `gated_delta/kernels/gdn_pconv_reader.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_pconv_writer.cpp` | ours |  | 38 | 9 | a copy of `gated_delta/kernels/gdn_pconv_writer.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_pgates_compute.cpp` | ours |  | 36 | 5 | a copy of `gated_delta/kernels/gdn_pgates_compute.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_pgates_reader.cpp` | ours |  | 33 | 3 | a copy of `gated_delta/kernels/gdn_pgates_reader.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_pgates_writer.cpp` | ours |  | 21 | 5 | a copy of `gated_delta/kernels/gdn_pgates_writer.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_reader.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/reader_chunk_gated_delta_rule.cpp` and `chunk_gdn_gate_read.hpp`, Apache-2.0 | 187 | 27 | a copy of `gated_delta/kernels/gdn_reader.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_verify_compute.cpp` | adapted | the tile helpers of `gdn_ops.h` and `gdn_compute.cpp` (above); tt-metal v0.81.1, Apache-2.0 | 560 | 15 | a copy of `gated_delta/kernels/gdn_verify_compute.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_verify_reader.cpp` | adapted | the tile helpers of `gdn_reader.cpp` (above); tt-metal v0.81.1, Apache-2.0 | 400 | 20 | a copy of `gated_delta/kernels/gdn_verify_reader.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_verify_writer.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/writer_chunk_gated_delta_rule.cpp`, Apache-2.0 | 161 | 14 | a copy of `gated_delta/kernels/gdn_verify_writer.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/kernels/gdn_writer.cpp` | adapted | tt-metal v0.81.1, `ttnn/cpp/ttnn/operations/transformer/chunk_gated_delta_rule/device/kernels/dataflow/writer_chunk_gated_delta_rule.cpp`, Apache-2.0 | 40 | 11 | a copy of `gated_delta/kernels/gdn_writer.cpp` (`hub/sync.py`) |
| `hub/gated-delta/torch-ext/gated_delta/_tensix_kernels/gated_delta/mamba2.py` | ours |  | 86 | 6 | a copy of `gated_delta/mamba2.py` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/CARD.md` | ours |  | 23 | 0 | the kernel card (documentation) |
| `hub/gated-group-rmsnorm/build.toml` | ours |  | 3 | 0 | kernel-builder's build configuration |
| `hub/gated-group-rmsnorm/example.py` | ours |  | 13 | 2 | a runnable example |
| `hub/gated-group-rmsnorm/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/gated-group-rmsnorm/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/gated-group-rmsnorm/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/__init__.py` | ours |  | 36 | 1 | the kernel's entry points |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | a copy of `dense_reader/__init__.py` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/dense_reader/fast_rmsnorm.py` | ours |  | 237 | 17 | a copy of `dense_reader/fast_rmsnorm.py` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_compute.cpp` | ours |  | 39 | 9 | a copy of `dense_reader/kernels/fast_gated_gnorm_compute.cpp` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_reader.cpp` | ours |  | 62 | 6 | a copy of `dense_reader/kernels/fast_gated_gnorm_reader.cpp` (`hub/sync.py`) |
| `hub/gated-group-rmsnorm/torch-ext/gated_group_rmsnorm/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_writer.cpp` | ours |  | 64 | 8 | a copy of `dense_reader/kernels/fast_gated_gnorm_writer.cpp` (`hub/sync.py`) |
| `hub/gdn-gates-sfpu/CARD.md` | ours |  | 36 | 0 | Hugging Face Kernel Hub card |
| `hub/gdn-gates-sfpu/build.toml` | ours |  | 3 | 0 | kernel-builder configuration |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/__init__.py` | ours |  | 73 | 2 | Hub package entry point |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | copy of package marker (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | copy of common/__init__.py (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | copy of common/device.py (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | copy of common/kernels/dense_ops.h (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | copy of common/kernels/split.h (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | copy of common/source.py (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | copy of dense_reader/__init__.py (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_compute.cpp` | ours |  | 63 | 11 | copy of dense_reader/kernels/fast_rmsnorm_compute.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_reader.cpp` | ours |  | 195 | 13 | copy of dense_reader/kernels/fast_rmsnorm_reader.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_writer.cpp` | ours |  | 123 | 7 | copy of dense_reader/kernels/fast_rmsnorm_writer.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/__init__.py` | ours |  | 2 | 1 | copy of strata/__init__.py (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/bh_fast_aux.py` | ours |  | 824 | 108 | copy of strata/bh_fast_aux.py (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/bh_kda_fast.py` | ours |  | 236 | 20 | copy of strata/bh_kda_fast.py (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_clamped_swiglu_compute.cpp` | ours |  | 21 | 8 | copy of strata/kernels/bh_clamped_swiglu_compute.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_clamped_swiglu_reader.cpp` | ours |  | 11 | 2 | copy of strata/kernels/bh_clamped_swiglu_reader.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_clamped_swiglu_writer.cpp` | ours |  | 9 | 4 | copy of strata/kernels/bh_clamped_swiglu_writer.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_gated_add.cpp` | ours |  | 72 | 7 | copy of strata/kernels/bh_gated_add.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_gdn_gates.cpp` | ours |  | 95 | 2 | copy of strata/kernels/bh_gdn_gates.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_gdn_gates_sfpu_compute.cpp` | ours |  | 20 | 6 | copy of strata/kernels/bh_gdn_gates_sfpu_compute.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_gdn_gates_sfpu_reader.cpp` | ours |  | 18 | 2 | copy of strata/kernels/bh_gdn_gates_sfpu_reader.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_gdn_gates_sfpu_writer.cpp` | ours |  | 12 | 2 | copy of strata/kernels/bh_gdn_gates_sfpu_writer.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_1pass_compute.cpp` | ours |  | 170 | 30 | copy of strata/kernels/bh_kda_1pass_compute.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_1pass_reader.cpp` | ours |  | 127 | 3 | copy of strata/kernels/bh_kda_1pass_reader.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_1pass_writer.cpp` | ours |  | 30 | 2 | copy of strata/kernels/bh_kda_1pass_writer.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_fscale_concat.cpp` | ours |  | 70 | 5 | copy of strata/kernels/bh_kda_fscale_concat.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_gnorm_compute.cpp` | ours |  | 59 | 16 | copy of strata/kernels/bh_kda_gnorm_compute.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_gnorm_reader.cpp` | ours |  | 44 | 3 | copy of strata/kernels/bh_kda_gnorm_reader.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_gnorm_writer.cpp` | ours |  | 11 | 3 | copy of strata/kernels/bh_kda_gnorm_writer.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_step_compute.cpp` | ours |  | 147 | 22 | copy of strata/kernels/bh_kda_step_compute.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_step_reader.cpp` | ours |  | 116 | 3 | copy of strata/kernels/bh_kda_step_reader.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_kda_step_writer.cpp` | ours |  | 20 | 3 | copy of strata/kernels/bh_kda_step_writer.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_local_max16.cpp` | ours |  | 63 | 5 | copy of strata/kernels/bh_local_max16.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_mla_prep_pack.cpp` | ours |  | 218 | 29 | copy of strata/kernels/bh_mla_prep_pack.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_rar_v2_compute.cpp` | ours |  | 42 | 7 | copy of strata/kernels/bh_rar_v2_compute.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_rar_v2_reader.cpp` | ours |  | 39 | 4 | copy of strata/kernels/bh_rar_v2_reader.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_rar_v2_writer.cpp` | ours |  | 97 | 9 | copy of strata/kernels/bh_rar_v2_writer.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_reduce_add_rmsnorm_compute.cpp` | ours |  | 77 | 7 | copy of strata/kernels/bh_reduce_add_rmsnorm_compute.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_reduce_add_rmsnorm_reader.cpp` | ours |  | 116 | 8 | copy of strata/kernels/bh_reduce_add_rmsnorm_reader.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_reduce_add_rmsnorm_writer.cpp` | ours |  | 41 | 4 | copy of strata/kernels/bh_reduce_add_rmsnorm_writer.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/bh_softmax_topk.cpp` | ours |  | 199 | 6 | copy of strata/kernels/bh_softmax_topk.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/kernels/ple_gather_160.cpp` | ours |  | 203 | 5 | copy of strata/kernels/ple_gather_160.cpp (hub/sync.py) |
| `hub/gdn-gates-sfpu/torch-ext/gdn_gates_sfpu/_tensix_kernels/strata/ple_gather_160.py` | ours |  | 134 | 9 | copy of strata/ple_gather_160.py (hub/sync.py) |
| `hub/lm-head-topk/CARD.md` | ours |  | 30 | 0 | the kernel card (documentation) |
| `hub/lm-head-topk/build.toml` | ours |  | 3 | 0 | kernel-builder's build configuration |
| `hub/lm-head-topk/example.py` | ours |  | 18 | 2 | a runnable example |
| `hub/lm-head-topk/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/lm-head-topk/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/lm-head-topk/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/lm-head-topk/tests/test_lm_head_topk.py` | ours |  | 53 | 6 | loads the kernel with `kernels.get_kernel`; its references are the repository tests' |
| `hub/lm-head-topk/torch-ext/lm_head_topk/__init__.py` | ours |  | 74 | 2 | the kernel's entry points (torch tensors in and out) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | a copy of `dense_reader/__init__.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/fast_linear.py` | ours |  | 399 | 15 | a copy of `dense_reader/fast_linear.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/dense_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 206 | 11 | a copy of `dense_reader/kernels/dense_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/dense_reader.cpp` | ours |  | 119 | 5 | a copy of `dense_reader/kernels/dense_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/dense_wload.h` | ours |  | 54 | 2 | a copy of `dense_reader/kernels/dense_wload.h` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/dense_writer.cpp` | ours |  | 174 | 5 | a copy of `dense_reader/kernels/dense_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_compute.cpp` | ours |  | 39 | 9 | a copy of `dense_reader/kernels/fast_gated_gnorm_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_reader.cpp` | ours |  | 62 | 6 | a copy of `dense_reader/kernels/fast_gated_gnorm_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_gated_gnorm_writer.cpp` | ours |  | 64 | 8 | a copy of `dense_reader/kernels/fast_gated_gnorm_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_linear_compute.cpp` | ours |  | 79 | 2 | a copy of `dense_reader/kernels/fast_linear_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_compute.cpp` | ours |  | 83 | 5 | a copy of `dense_reader/kernels/fast_linear_prefill_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_reader.cpp` | ours |  | 31 | 2 | a copy of `dense_reader/kernels/fast_linear_prefill_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_linear_prefill_writer.cpp` | ours |  | 77 | 2 | a copy of `dense_reader/kernels/fast_linear_prefill_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_linear_reader.cpp` | ours |  | 118 | 8 | a copy of `dense_reader/kernels/fast_linear_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_linear_writer.cpp` | ours |  | 100 | 3 | a copy of `dense_reader/kernels/fast_linear_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_compute.cpp` | ours |  | 63 | 11 | a copy of `dense_reader/kernels/fast_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_reader.cpp` | ours |  | 195 | 13 | a copy of `dense_reader/kernels/fast_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_writer.cpp` | ours |  | 123 | 7 | a copy of `dense_reader/kernels/fast_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_compute.cpp` | ours |  | 124 | 16 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_reader.cpp` | ours |  | 111 | 10 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_add_rmsnorm_writer.cpp` | ours |  | 201 | 13 | a copy of `dense_reader/kernels/reduce2_add_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_compute.cpp` | ours |  | 137 | 15 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_reader.cpp` | ours |  | 120 | 11 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_post_rmsnorm_writer.cpp` | ours |  | 181 | 11 | a copy of `dense_reader/kernels/reduce2_post_rmsnorm_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_unpack_compute.cpp` | ours |  | 29 | 8 | a copy of `dense_reader/kernels/reduce2_unpack_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_unpack_reader.cpp` | ours |  | 27 | 9 | a copy of `dense_reader/kernels/reduce2_unpack_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/kernels/reduce2_unpack_writer.cpp` | ours |  | 43 | 8 | a copy of `dense_reader/kernels/reduce2_unpack_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/dense_reader/linear.py` | ours |  | 517 | 9 | a copy of `dense_reader/linear.py`, its imports made relative (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/__init__.py` | ours |  | 1 | 1 | a copy of `lm_head_topk/__init__.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/fast_head.py` | ours |  | 206 | 10 | a copy of `lm_head_topk/fast_head.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/head_pick.py` | ours |  | 183 | 10 | a copy of `lm_head_topk/head_pick.py`, its imports made relative (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/fast_head_compute.cpp` | ours |  | 30 | 2 | a copy of `lm_head_topk/kernels/fast_head_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/fast_head_reader.cpp` | ours |  | 74 | 5 | a copy of `lm_head_topk/kernels/fast_head_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/fast_head_writer.cpp` | ours |  | 106 | 4 | a copy of `lm_head_topk/kernels/fast_head_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/head_pick_compute.cpp` | ours |  | 27 | 3 | a copy of `lm_head_topk/kernels/head_pick_compute.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/head_pick_reader.cpp` | ours |  | 76 | 4 | a copy of `lm_head_topk/kernels/head_pick_reader.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/head_pick_records.cpp` | ours |  | 75 | 4 | a copy of `lm_head_topk/kernels/head_pick_records.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/kernels/head_pick_writer.cpp` | ours |  | 44 | 3 | a copy of `lm_head_topk/kernels/head_pick_writer.cpp` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/lm_head_topk/lmhead.py` | ours |  | 124 | 2 | a copy of `lm_head_topk/lmhead.py`, its imports made relative (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/moe/__init__.py` | ours |  | 1 | 1 | a copy of `moe/__init__.py` (`hub/sync.py`) |
| `hub/lm-head-topk/torch-ext/lm_head_topk/_tensix_kernels/moe/moe8.py` | ours |  | 776 | 22 | a copy of `moe/moe8.py` (`hub/sync.py`) |
| `hub/mhc/CARD.md` | ours |  | 29 | 0 | the kernel card (documentation) |
| `hub/mhc/build.toml` | ours |  | 2 | 0 | kernel-builder's build configuration |
| `hub/mhc/example.py` | ours |  | 5 | 1 | a runnable example |
| `hub/mhc/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/mhc/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/mhc/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/mhc/torch-ext/mhc/__init__.py` | ours |  | 49 | 1 | the kernel's entry points |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/__init__.py` | ours |  | 2 | 1 | a copy of `mhc/__init__.py` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_down_up_compute.cpp` | ours |  | 72 | 7 | a copy of `mhc/kernels/mhc_down_up_compute.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_down_up_reader.cpp` | ours |  | 105 | 8 | a copy of `mhc/kernels/mhc_down_up_reader.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_down_up_writer.cpp` | ours |  | 147 | 6 | a copy of `mhc/kernels/mhc_down_up_writer.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_mega_compute.cpp` | ours |  | 410 | 11 | a copy of `mhc/kernels/mhc_mega_compute.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_mega_reader.cpp` | ours |  | 349 | 23 | a copy of `mhc/kernels/mhc_mega_reader.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_mega_writer.cpp` | ours |  | 438 | 15 | a copy of `mhc/kernels/mhc_mega_writer.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_pre_compute.cpp` | ours |  | 66 | 4 | a copy of `mhc/kernels/mhc_pre_compute.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_pre_reader.cpp` | ours |  | 74 | 7 | a copy of `mhc/kernels/mhc_pre_reader.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_pre_writer.cpp` | ours |  | 38 | 2 | a copy of `mhc/kernels/mhc_pre_writer.cpp` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/kernels/mhc_sfpu.h` | ours |  | 71 | 15 | a copy of `mhc/kernels/mhc_sfpu.h` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/mega.py` | ours |  | 318 | 13 | a copy of `mhc/mega.py` (`hub/sync.py`) |
| `hub/mhc/torch-ext/mhc/_tensix_kernels/mhc/mhc4.py` | ours |  | 299 | 16 | a copy of `mhc/mhc4.py` (`hub/sync.py`) |
| `hub/moe/CARD.md` | ours |  | 33 | 0 | the kernel card (documentation) |
| `hub/moe/build.toml` | ours |  | 2 | 0 | kernel-builder's build configuration |
| `hub/moe/example.py` | ours |  | 19 | 2 | a runnable example |
| `hub/moe/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/moe/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/moe/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/moe/tests/test_moe.py` | ours |  | 75 | 8 | loads the kernel with `kernels.get_kernel`; its references are the repository tests' |
| `hub/moe/torch-ext/moe/__init__.py` | ours |  | 138 | 7 | the kernel's entry points (torch tensors in and out) |
| `hub/moe/torch-ext/moe/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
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
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_dn_compute.cpp` | ours |  | 38 | 4 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_dn_reader.cpp` | ours |  | 107 | 6 | a copy of `moe/kernels/moe_fast_dn_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_dn_writer.cpp` | ours |  | 100 | 8 | a copy of `moe/kernels/moe_fast_dn_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_gu_compute.cpp` | ours |  | 49 | 7 | a copy of `moe/kernels/moe_fast_gu_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_gu_reader.cpp` | ours |  | 199 | 13 | a copy of `moe/kernels/moe_fast_gu_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_gu_writer.cpp` | ours |  | 137 | 6 | a copy of `moe/kernels/moe_fast_gu_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_up_compute.cpp` | ours |  | 38 | 6 | a copy of `moe/kernels/moe_fast_up_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_up_reader.cpp` | ours |  | 126 | 10 | a copy of `moe/kernels/moe_fast_up_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_fast_up_writer.cpp` | ours |  | 103 | 5 | a copy of `moe/kernels/moe_fast_up_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp.h` | ours |  | 33 | 1 | a copy of `moe/kernels/moe_grp.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 114 | 3 | a copy of `moe/kernels/moe_grp_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_plan.cpp` | ours |  | 88 | 7 | a copy of `moe/kernels/moe_grp_plan.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_grp_reader.cpp` | ours |  | 158 | 8 | a copy of `moe/kernels/moe_grp_reader.cpp` (`hub/sync.py`) |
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
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_route.cpp` | ours |  | 255 | 19 | a copy of `moe/kernels/moe_route.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_router_fused_compute.cpp` | ours |  | 45 | 4 | a copy of `moe/kernels/moe_router_fused_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_router_fused_reader.cpp` | ours |  | 37 | 2 | a copy of `moe/kernels/moe_router_fused_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_router_fused_writer.cpp` | ours |  | 249 | 24 | a copy of `moe/kernels/moe_router_fused_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_router_math.h` | ours |  | 65 | 1 | a copy of `moe/kernels/moe_router_math.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_sigmoid_q30.h` | ours |  | 69 | 1 | a copy of `moe/kernels/moe_sigmoid_q30.h` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_upr2_writer.cpp` | ours |  | 71 | 5 | a copy of `moe/kernels/moe_upr2_writer.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_upr_compute.cpp` | ours |  | 24 | 3 | a copy of `moe/kernels/moe_upr_compute.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/kernels/moe_upr_reader.cpp` | ours |  | 90 | 10 | a copy of `moe/kernels/moe_upr_reader.cpp` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/moe8.py` | ours |  | 776 | 22 | a copy of `moe/moe8.py`, its imports made relative (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/moe_fast.py` | ours |  | 212 | 14 | a copy of `moe/moe_fast.py` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/moe_grouped.py` | ours |  | 393 | 7 | a copy of `moe/moe_grouped.py`, its imports made relative (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/moe_relu2.py` | ours |  | 207 | 13 | a copy of `moe/moe_relu2.py` (`hub/sync.py`) |
| `hub/moe/torch-ext/moe/_tensix_kernels/moe/router_fused.py` | ours |  | 177 | 6 | a copy of `moe/router_fused.py` (`hub/sync.py`) |
| `hub/ple/CARD.md` | ours |  | 31 | 0 | the kernel card (documentation) |
| `hub/ple/build.toml` | ours |  | 2 | 0 | kernel-builder's build configuration |
| `hub/ple/example.py` | ours |  | 9 | 2 | a runnable example |
| `hub/ple/flake.lock` | ours |  | 16 | 0 | written by Nix: the pinned revisions of kernel-builder and its inputs |
| `hub/ple/flake.nix` | ours |  | 4 | 0 | the Nix flake kernel-builder builds, in the form of kernel-builder's template |
| `hub/ple/tests/__init__.py` | ours |  | 1 | 1 | package marker (license header only) |
| `hub/ple/torch-ext/ple/__init__.py` | ours |  | 44 | 1 | the kernel's entry points |
| `hub/ple/torch-ext/ple/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | package marker of the copy (written by `hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | a copy of `common/__init__.py` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | a copy of `common/device.py` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | a copy of `common/kernels/dense_ops.h` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | a copy of `common/kernels/split.h` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | a copy of `common/source.py` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/__init__.py` | ours |  | 4 | 1 | a copy of `ple/__init__.py` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/fused.py` | ours |  | 210 | 22 | a copy of `ple/fused.py` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/gather.py` | ours |  | 214 | 7 | a copy of `ple/gather.py` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/ple_conv_ring_compute.cpp` | ours |  | 73 | 4 | a copy of `ple/kernels/ple_conv_ring_compute.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/ple_conv_ring_reader.cpp` | ours |  | 78 | 6 | a copy of `ple/kernels/ple_conv_ring_reader.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/ple_conv_ring_writer.cpp` | ours |  | 90 | 5 | a copy of `ple/kernels/ple_conv_ring_writer.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/ple_gate_compute.cpp` | ours |  | 78 | 5 | a copy of `ple/kernels/ple_gate_compute.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/ple_gate_reader.cpp` | ours |  | 70 | 9 | a copy of `ple/kernels/ple_gate_reader.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/ple_gate_writer.cpp` | ours |  | 98 | 8 | a copy of `ple/kernels/ple_gate_writer.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/ple_gather_int2.cpp` | ours |  | 149 | 7 | a copy of `ple/kernels/ple_gather_int2.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/ple_sfpu.h` | ours |  | 88 | 18 | a copy of `ple/kernels/ple_sfpu.h` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/tok_advance_ring.cpp` | ours |  | 48 | 4 | a copy of `ple/kernels/tok_advance_ring.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/kernels/tok_merge_advance.cpp` | ours |  | 48 | 4 | a copy of `ple/kernels/tok_merge_advance.cpp` (`hub/sync.py`) |
| `hub/ple/torch-ext/ple/_tensix_kernels/ple/tok_ring.py` | ours |  | 49 | 4 | a copy of `ple/tok_ring.py` (`hub/sync.py`) |
| `hub/sinkhorn-mhc/CARD.md` | ours |  | 31 | 0 | Hugging Face Kernel Hub card |
| `hub/sinkhorn-mhc/build.toml` | ours |  | 3 | 0 | kernel-builder configuration |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/__init__.py` | ours |  | 38 | 1 | Hub package entry point |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | copy of package marker (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | copy of common/__init__.py (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | copy of common/device.py (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | copy of common/kernels/dense_ops.h (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | copy of common/kernels/split.h (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | copy of common/source.py (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | copy of dense_reader/__init__.py (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_compute.cpp` | ours |  | 63 | 11 | copy of dense_reader/kernels/fast_rmsnorm_compute.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_reader.cpp` | ours |  | 195 | 13 | copy of dense_reader/kernels/fast_rmsnorm_reader.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_writer.cpp` | ours |  | 123 | 7 | copy of dense_reader/kernels/fast_rmsnorm_writer.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/__init__.py` | ours |  | 2 | 1 | copy of strata/__init__.py (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/bh_fast_aux.py` | ours |  | 824 | 108 | copy of strata/bh_fast_aux.py (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/bh_sinkhorn_mhc.py` | ours |  | 135 | 12 | copy of strata/bh_sinkhorn_mhc.py (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_glm53_mhc_collapse.cpp` | ours |  | 204 | 17 | copy of strata/kernels/bh_glm53_mhc_collapse.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_glm53_mhc_inject.cpp` | ours |  | 73 | 5 | copy of strata/kernels/bh_glm53_mhc_inject.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_mhc_mix_compute.cpp` | ours |  | 16 | 3 | copy of strata/kernels/bh_mhc_mix_compute.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_mhc_mix_reader.cpp` | ours |  | 38 | 3 | copy of strata/kernels/bh_mhc_mix_reader.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_mhc_mix_writer.cpp` | ours |  | 12 | 4 | copy of strata/kernels/bh_mhc_mix_writer.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_mhc_proj_partial_compute.cpp` | ours |  | 25 | 5 | copy of strata/kernels/bh_mhc_proj_partial_compute.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_mhc_proj_partial_reader.cpp` | ours |  | 61 | 2 | copy of strata/kernels/bh_mhc_proj_partial_reader.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_mhc_proj_partial_writer.cpp` | ours |  | 17 | 5 | copy of strata/kernels/bh_mhc_proj_partial_writer.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_mhc_rms_flat_reader.cpp` | ours |  | 55 | 3 | copy of strata/kernels/bh_mhc_rms_flat_reader.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_sinkhorn_fpu_compute.cpp` | ours |  | 26 | 12 | copy of strata/kernels/bh_sinkhorn_fpu_compute.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_sinkhorn_fpu_reader.cpp` | ours |  | 60 | 3 | copy of strata/kernels/bh_sinkhorn_fpu_reader.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_sinkhorn_fpu_writer.cpp` | ours |  | 98 | 6 | copy of strata/kernels/bh_sinkhorn_fpu_writer.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_sinkhorn_mhc.cpp` | ours |  | 106 | 14 | copy of strata/kernels/bh_sinkhorn_mhc.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_sinkhorn_mhc_batch.cpp` | ours |  | 98 | 7 | copy of strata/kernels/bh_sinkhorn_mhc_batch.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/bh_sinkhorn_reduce_4x4.cpp` | ours |  | 147 | 8 | copy of strata/kernels/bh_sinkhorn_reduce_4x4.cpp (hub/sync.py) |
| `hub/sinkhorn-mhc/torch-ext/sinkhorn_mhc/_tensix_kernels/strata/kernels/strata_compat.h` | ours |  | 28 | 11 | copy of strata/kernels/strata_compat.h (hub/sync.py) |
| `hub/strata-moe/CARD.md` | ours |  | 35 | 0 | Hugging Face Kernel Hub card |
| `hub/strata-moe/build.toml` | ours |  | 3 | 0 | kernel-builder configuration |
| `hub/strata-moe/torch-ext/strata_moe/__init__.py` | ours |  | 107 | 1 | Hub package entry point |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/__init__.py` | ours |  | 2 | 1 | copy of package marker (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/common/__init__.py` | ours |  | 2 | 1 | copy of common/__init__.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/common/device.py` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.cpp` | 77 | 9 | copy of common/device.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/common/kernels/dense_ops.h` | ours, follows tt-metal | `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_silu.h`; `models/demos/gpt_oss/tt/fused_decode/kernels/stream_gate_up_compute.cpp` | 116 | 40 | copy of common/kernels/dense_ops.h (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/common/kernels/split.h` | ours |  | 19 | 1 | copy of common/kernels/split.h (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/common/source.py` | ours |  | 18 | 1 | copy of common/source.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/dense_reader/__init__.py` | ours |  | 1 | 1 | copy of dense_reader/__init__.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_compute.cpp` | ours |  | 63 | 11 | copy of dense_reader/kernels/fast_rmsnorm_compute.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_reader.cpp` | ours |  | 195 | 13 | copy of dense_reader/kernels/fast_rmsnorm_reader.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/dense_reader/kernels/fast_rmsnorm_writer.cpp` | ours |  | 123 | 7 | copy of dense_reader/kernels/fast_rmsnorm_writer.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/__init__.py` | ours |  | 2 | 1 | copy of strata/__init__.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/bh_fast_aux.py` | ours |  | 824 | 108 | copy of strata/bh_fast_aux.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/bh_group_router.py` | ours |  | 96 | 15 | copy of strata/bh_group_router.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_clamped_swiglu_compute.cpp` | ours |  | 21 | 8 | copy of strata/kernels/bh_clamped_swiglu_compute.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_clamped_swiglu_reader.cpp` | ours |  | 11 | 2 | copy of strata/kernels/bh_clamped_swiglu_reader.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_clamped_swiglu_writer.cpp` | ours |  | 9 | 4 | copy of strata/kernels/bh_clamped_swiglu_writer.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_gated_add.cpp` | ours |  | 72 | 7 | copy of strata/kernels/bh_gated_add.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_group_router.cpp` | ours |  | 96 | 9 | copy of strata/kernels/bh_group_router.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_group_router_logits.cpp` | ours |  | 134 | 15 | copy of strata/kernels/bh_group_router_logits.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_moe_bucket.cpp` | ours |  | 92 | 6 | copy of strata/kernels/bh_moe_bucket.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_moe_scatter.cpp` | ours |  | 94 | 3 | copy of strata/kernels/bh_moe_scatter.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_rar_v2_compute.cpp` | ours |  | 42 | 7 | copy of strata/kernels/bh_rar_v2_compute.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_rar_v2_reader.cpp` | ours |  | 39 | 4 | copy of strata/kernels/bh_rar_v2_reader.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_rar_v2_writer.cpp` | ours |  | 97 | 9 | copy of strata/kernels/bh_rar_v2_writer.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_reduce_add_rmsnorm_compute.cpp` | ours |  | 77 | 7 | copy of strata/kernels/bh_reduce_add_rmsnorm_compute.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_reduce_add_rmsnorm_reader.cpp` | ours |  | 116 | 8 | copy of strata/kernels/bh_reduce_add_rmsnorm_reader.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/bh_reduce_add_rmsnorm_writer.cpp` | ours |  | 41 | 4 | copy of strata/kernels/bh_reduce_add_rmsnorm_writer.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/strata_compat.h` | ours |  | 28 | 11 | copy of strata/kernels/strata_compat.h (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/strata_fwht128.cpp` | ours |  | 120 | 13 | copy of strata/kernels/strata_fwht128.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/strata_moe_dn.cpp` | ours |  | 545 | 28 | copy of strata/kernels/strata_moe_dn.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/strata_moe_dn_bfp4_batch.cpp` | ours |  | 112 | 14 | copy of strata/kernels/strata_moe_dn_bfp4_batch.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/strata_moe_dn_mckp_batch.cpp` | ours |  | 187 | 18 | copy of strata/kernels/strata_moe_dn_mckp_batch.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/strata_moe_gu.cpp` | ours |  | 623 | 35 | copy of strata/kernels/strata_moe_gu.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/strata_moe_gu_bfp4_batch.cpp` | ours |  | 247 | 17 | copy of strata/kernels/strata_moe_gu_bfp4_batch.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/kernels/strata_moe_gu_mckp_batch.cpp` | ours |  | 333 | 20 | copy of strata/kernels/strata_moe_gu_mckp_batch.cpp (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/strata_format.py` | ours |  | 105 | 5 | copy of strata/strata_format.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/strata_moe.py` | ours |  | 884 | 45 | copy of strata/strata_moe.py (hub/sync.py) |
| `hub/strata-moe/torch-ext/strata_moe/_tensix_kernels/strata/strata_moe_prefill.py` | ours |  | 287 | 23 | copy of strata/strata_moe_prefill.py (hub/sync.py) |
| `hub/sync.py` | ours |  | 155 | 3 | writes the Hub projects' copies of the packages |
| `hub/upload.py` | ours |  | 111 | 6 | bytecode-safe Hugging Face Kernel Hub build and upload helper |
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
| `lm_head_topk/fast_head.py` | ours |  | 207 | 10 | single-dispatch K-innermost TRID-ring BFP4 LM head launcher and FastDeviceHead wrapper |
| `lm_head_topk/head_pick.py` | ours |  | 185 | 10 |  |
| `lm_head_topk/kernels/fast_head_compute.cpp` | ours |  | 30 | 2 | K-innermost FP32-dest LM head compute kernel |
| `lm_head_topk/kernels/fast_head_reader.cpp` | ours |  | 74 | 5 | TRID-ring subblock-major BFP4 LM head reader kernel |
| `lm_head_topk/kernels/fast_head_writer.cpp` | ours |  | 106 | 4 | TRID-ring writer with overlapped NaN-safe SWAR top-k scan for fast_head.py |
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
| `moe/kernels/moe_fast_dn_compute.cpp` | ours |  | 38 | 4 | copy of attention/sdpa_sink.py (hub/sync.py) |
| `moe/kernels/moe_fast_dn_reader.cpp` | ours |  | 107 | 6 | TRID-ring + XROWS MoE down projection reader kernel |
| `moe/kernels/moe_fast_dn_writer.cpp` | ours |  | 100 | 8 | TRID-ring MoE down projection writer kernel |
| `moe/kernels/moe_fast_gu_compute.cpp` | ours |  | 49 | 7 | compact exact-width SiLU SwiGLU MoE gate/up compute kernel |
| `moe/kernels/moe_fast_gu_reader.cpp` | ours |  | 199 | 13 | TRID-ring + XROWS + compact/split_last MoE gate/up reader kernel |
| `moe/kernels/moe_fast_gu_writer.cpp` | ours |  | 137 | 6 | TRID-ring + compact/split_last MoE gate/up writer kernel |
| `moe/kernels/moe_fast_up_compute.cpp` | ours |  | 38 | 6 | compact exact-width ReLU^2 non-gated MoE up compute kernel |
| `moe/kernels/moe_fast_up_reader.cpp` | ours |  | 126 | 10 | TRID-ring + XROWS non-gated ReLU^2 MoE up reader kernel |
| `moe/kernels/moe_fast_up_writer.cpp` | ours |  | 103 | 5 | TRID-ring non-gated ReLU^2 MoE up writer kernel |
| `moe/kernels/moe_grp.h` | ours |  | 33 | 1 | the walk the grouped expert kernels share, written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_compute.cpp` | ours, follows tt-metal | `ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm_large_block_zm_fused_bias_activation.cpp` | 114 | 3 | the matmul loop follows tt-metal's `bmm_large_block_zm_fused_bias_activation.cpp`; written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_plan.cpp` | ours |  | 88 | 7 | written from the specification moe-grouped-prefill.md |
| `moe/kernels/moe_grp_reader.cpp` | ours |  | 158 | 8 | written from the specification moe-grouped-prefill.md |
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
| `moe/kernels/moe_route.cpp` | ours |  | 255 | 19 |  |
| `moe/kernels/moe_router_fused_compute.cpp` | ours |  | 45 | 4 | fused Split-K MoE router compute kernel |
| `moe/kernels/moe_router_fused_reader.cpp` | ours |  | 37 | 2 | fused Split-K MoE router reader kernel |
| `moe/kernels/moe_router_fused_writer.cpp` | ours |  | 249 | 24 | fused Split-K MoE router writer and top-k selector kernel |
| `moe/kernels/moe_router_math.h` | ours |  | 65 | 1 | shared math helpers for fused Split-K MoE routing |
| `moe/kernels/moe_sigmoid_q30.h` | ours |  | 69 | 1 | a fixed-point sigmoid table; `moe8.sigmoid_table()` regenerates it exactly (the test checks it) |
| `moe/kernels/moe_upr2_writer.cpp` | ours |  | 71 | 5 | two-loader union-of-experts ReLU^2 MoE up prefill writer kernel |
| `moe/kernels/moe_upr_compute.cpp` | ours |  | 24 | 3 | union-of-experts ReLU^2 MoE up prefill compute kernel |
| `moe/kernels/moe_upr_reader.cpp` | ours |  | 90 | 10 | union-of-experts ReLU^2 MoE up prefill reader kernel |
| `moe/moe8.py` | ours |  | 777 | 22 |  |
| `moe/moe_fast.py` | ours |  | 213 | 14 | TRID-ring + XROWS + compact fast MoE decode launchers consuming moe8.pack() tensors |
| `moe/moe_grouped.py` | ours |  | 394 | 7 | written from the specification moe-grouped-prefill.md |
| `moe/moe_relu2.py` | ours |  | 208 | 13 | banked BFP4 non-gated ReLU^2 MoE packer and decode/prefill launchers |
| `moe/router_fused.py` | ours |  | 178 | 6 | fused Split-K MoE router host launcher and planner |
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
| `ple/kernels/tok_merge_advance.cpp` | ours |  | 48 | 4 | single-core multi-shard pick merge and token-ring advance kernel |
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
| `strata/__init__.py` | ours |  | 2 | 1 | Strata kernels package marker |
| `strata/bh_fast_aux.py` | ours |  | 825 | 108 | zero-semaphore router, GDN/KDA gate and mHC auxiliary wrappers |
| `strata/bh_group_router.py` | ours |  | 96 | 15 | group-limited sigmoid top-k router wrapper |
| `strata/bh_kda_fast.py` | ours |  | 236 | 20 | hardware-FPU 1-pass and 2-pass KDA recurrence and gated RMSNorm wrappers |
| `strata/bh_sinkhorn_mhc.py` | ours |  | 135 | 12 | 4-stream Sinkhorn-Knopp mHC projection, collapse and inject wrapper |
| `strata/kernels/bh_clamped_swiglu_compute.cpp` | ours |  | 21 | 8 | Tensix device kernel (bh_clamped_swiglu_compute.cpp) |
| `strata/kernels/bh_clamped_swiglu_reader.cpp` | ours |  | 11 | 2 | Tensix device kernel (bh_clamped_swiglu_reader.cpp) |
| `strata/kernels/bh_clamped_swiglu_writer.cpp` | ours |  | 9 | 4 | Tensix device kernel (bh_clamped_swiglu_writer.cpp) |
| `strata/kernels/bh_gated_add.cpp` | ours |  | 72 | 7 | Tensix device kernel (bh_gated_add.cpp) |
| `strata/kernels/bh_gdn_gates.cpp` | ours |  | 95 | 2 | Tensix device kernel (bh_gdn_gates.cpp) |
| `strata/kernels/bh_gdn_gates_sfpu_compute.cpp` | ours |  | 20 | 6 | Tensix device kernel (bh_gdn_gates_sfpu_compute.cpp) |
| `strata/kernels/bh_gdn_gates_sfpu_reader.cpp` | ours |  | 18 | 2 | Tensix device kernel (bh_gdn_gates_sfpu_reader.cpp) |
| `strata/kernels/bh_gdn_gates_sfpu_writer.cpp` | ours |  | 12 | 2 | Tensix device kernel (bh_gdn_gates_sfpu_writer.cpp) |
| `strata/kernels/bh_glm53_mhc_collapse.cpp` | ours |  | 204 | 17 | Tensix device kernel (bh_glm53_mhc_collapse.cpp) |
| `strata/kernels/bh_glm53_mhc_inject.cpp` | ours |  | 73 | 5 | Tensix device kernel (bh_glm53_mhc_inject.cpp) |
| `strata/kernels/bh_group_router.cpp` | ours |  | 96 | 9 | Tensix device kernel (bh_group_router.cpp) |
| `strata/kernels/bh_group_router_logits.cpp` | ours |  | 134 | 15 | Tensix device kernel (bh_group_router_logits.cpp) |
| `strata/kernels/bh_kda_1pass_compute.cpp` | ours |  | 170 | 30 | Tensix device kernel (bh_kda_1pass_compute.cpp) |
| `strata/kernels/bh_kda_1pass_reader.cpp` | ours |  | 127 | 3 | Tensix device kernel (bh_kda_1pass_reader.cpp) |
| `strata/kernels/bh_kda_1pass_writer.cpp` | ours |  | 30 | 2 | Tensix device kernel (bh_kda_1pass_writer.cpp) |
| `strata/kernels/bh_kda_fscale_concat.cpp` | ours |  | 70 | 5 | Tensix device kernel (bh_kda_fscale_concat.cpp) |
| `strata/kernels/bh_kda_gnorm_compute.cpp` | ours |  | 59 | 16 | Tensix device kernel (bh_kda_gnorm_compute.cpp) |
| `strata/kernels/bh_kda_gnorm_reader.cpp` | ours |  | 44 | 3 | Tensix device kernel (bh_kda_gnorm_reader.cpp) |
| `strata/kernels/bh_kda_gnorm_writer.cpp` | ours |  | 11 | 3 | Tensix device kernel (bh_kda_gnorm_writer.cpp) |
| `strata/kernels/bh_kda_step_compute.cpp` | ours |  | 147 | 22 | Tensix device kernel (bh_kda_step_compute.cpp) |
| `strata/kernels/bh_kda_step_reader.cpp` | ours |  | 116 | 3 | Tensix device kernel (bh_kda_step_reader.cpp) |
| `strata/kernels/bh_kda_step_writer.cpp` | ours |  | 20 | 3 | Tensix device kernel (bh_kda_step_writer.cpp) |
| `strata/kernels/bh_local_max16.cpp` | ours |  | 63 | 5 | Tensix device kernel (bh_local_max16.cpp) |
| `strata/kernels/bh_mhc_mix_compute.cpp` | ours |  | 16 | 3 | Tensix device kernel (bh_mhc_mix_compute.cpp) |
| `strata/kernels/bh_mhc_mix_reader.cpp` | ours |  | 38 | 3 | Tensix device kernel (bh_mhc_mix_reader.cpp) |
| `strata/kernels/bh_mhc_mix_writer.cpp` | ours |  | 12 | 4 | Tensix device kernel (bh_mhc_mix_writer.cpp) |
| `strata/kernels/bh_mhc_proj_partial_compute.cpp` | ours |  | 25 | 5 | Tensix device kernel (bh_mhc_proj_partial_compute.cpp) |
| `strata/kernels/bh_mhc_proj_partial_reader.cpp` | ours |  | 61 | 2 | Tensix device kernel (bh_mhc_proj_partial_reader.cpp) |
| `strata/kernels/bh_mhc_proj_partial_writer.cpp` | ours |  | 17 | 5 | Tensix device kernel (bh_mhc_proj_partial_writer.cpp) |
| `strata/kernels/bh_mhc_rms_flat_reader.cpp` | ours |  | 55 | 3 | Tensix device kernel (bh_mhc_rms_flat_reader.cpp) |
| `strata/kernels/bh_mla_prep_pack.cpp` | ours |  | 218 | 29 | Tensix device kernel (bh_mla_prep_pack.cpp) |
| `strata/kernels/bh_moe_bucket.cpp` | ours |  | 92 | 6 | Tensix device kernel (bh_moe_bucket.cpp) |
| `strata/kernels/bh_moe_scatter.cpp` | ours |  | 94 | 3 | Tensix device kernel (bh_moe_scatter.cpp) |
| `strata/kernels/bh_rar_v2_compute.cpp` | ours |  | 42 | 7 | Tensix device kernel (bh_rar_v2_compute.cpp) |
| `strata/kernels/bh_rar_v2_reader.cpp` | ours |  | 39 | 4 | Tensix device kernel (bh_rar_v2_reader.cpp) |
| `strata/kernels/bh_rar_v2_writer.cpp` | ours |  | 97 | 9 | Tensix device kernel (bh_rar_v2_writer.cpp) |
| `strata/kernels/bh_reduce_add_rmsnorm_compute.cpp` | ours |  | 77 | 7 | Tensix device kernel (bh_reduce_add_rmsnorm_compute.cpp) |
| `strata/kernels/bh_reduce_add_rmsnorm_reader.cpp` | ours |  | 116 | 8 | Tensix device kernel (bh_reduce_add_rmsnorm_reader.cpp) |
| `strata/kernels/bh_reduce_add_rmsnorm_writer.cpp` | ours |  | 41 | 4 | Tensix device kernel (bh_reduce_add_rmsnorm_writer.cpp) |
| `strata/kernels/bh_sinkhorn_fpu_compute.cpp` | ours |  | 26 | 12 | Tensix device kernel (bh_sinkhorn_fpu_compute.cpp) |
| `strata/kernels/bh_sinkhorn_fpu_reader.cpp` | ours |  | 60 | 3 | Tensix device kernel (bh_sinkhorn_fpu_reader.cpp) |
| `strata/kernels/bh_sinkhorn_fpu_writer.cpp` | ours |  | 98 | 6 | Tensix device kernel (bh_sinkhorn_fpu_writer.cpp) |
| `strata/kernels/bh_sinkhorn_mhc.cpp` | ours |  | 106 | 14 | Tensix device kernel (bh_sinkhorn_mhc.cpp) |
| `strata/kernels/bh_sinkhorn_mhc_batch.cpp` | ours |  | 98 | 7 | Tensix device kernel (bh_sinkhorn_mhc_batch.cpp) |
| `strata/kernels/bh_sinkhorn_reduce_4x4.cpp` | ours |  | 147 | 8 | Tensix device kernel (bh_sinkhorn_reduce_4x4.cpp) |
| `strata/kernels/bh_softmax_topk.cpp` | ours |  | 199 | 6 | Tensix device kernel (bh_softmax_topk.cpp) |
| `strata/kernels/ple_gather_160.cpp` | ours |  | 203 | 5 | Tensix device kernel (ple_gather_160.cpp) |
| `strata/kernels/strata_compat.h` | ours |  | 28 | 11 | Tensix device kernel (strata_compat.h) |
| `strata/kernels/strata_fwht128.cpp` | ours |  | 120 | 13 | Tensix device kernel (strata_fwht128.cpp) |
| `strata/kernels/strata_moe_dn.cpp` | ours |  | 545 | 28 | Tensix device kernel (strata_moe_dn.cpp) |
| `strata/kernels/strata_moe_dn_bfp4_batch.cpp` | ours |  | 112 | 14 | Tensix device kernel (strata_moe_dn_bfp4_batch.cpp) |
| `strata/kernels/strata_moe_dn_mckp_batch.cpp` | ours |  | 187 | 18 | Tensix device kernel (strata_moe_dn_mckp_batch.cpp) |
| `strata/kernels/strata_moe_gu.cpp` | ours |  | 623 | 35 | Tensix device kernel (strata_moe_gu.cpp) |
| `strata/kernels/strata_moe_gu_bfp4_batch.cpp` | ours |  | 247 | 17 | Tensix device kernel (strata_moe_gu_bfp4_batch.cpp) |
| `strata/kernels/strata_moe_gu_mckp_batch.cpp` | ours |  | 333 | 20 | Tensix device kernel (strata_moe_gu_mckp_batch.cpp) |
| `strata/ple_gather_160.py` | ours |  | 134 | 9 | 160-dim INT4/INT2 PLE packing and gather wrapper |
| `strata/strata_format.py` | ours |  | 105 | 5 | Strata v1.2 format, FWHT-128, compact scales and CPU reference |
| `strata/strata_moe.py` | ours |  | 885 | 45 | zero-semaphore Strata mixed-precision MoE decode wrapper |
| `strata/strata_moe_prefill.py` | ours |  | 288 | 23 | batched expert-grouped Strata MoE prefill wrapper |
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
| `tests/test_gdn_mesh_host.py` | ours |  | 121 | 0 | host unit tests for mesh-sharded GDN conv, prefill conv, and verify tap packing |
| `tests/test_origins.py` | ours |  | 23 | 4 | every tracked file is listed in ORIGINS.md exactly once |
| `tests/test_strata_host.py` | ours |  | 127 | 5 | host tests for strata package and Hub projects |
| `tests/test_wave4_host.py` | ours |  | 91 | 4 | host-only unit tests for BFP8 MoE, ReLU-squared grouped MoE, and mesh fast_linear packing |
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
| `attention/sdpa_sink.py` | Original | Single-dispatch paged GQA decode attention with optional per-head sinks |
| `attention/kernels/sdpa_sink_reader.cpp` | Original | Stage-1 paged KV and optional sink reader for `attention/sdpa_sink.py` |
| `attention/kernels/sdpa_sink_compute.cpp` | Original | Stage-1 online FP32 FlashAttention compute for `attention/sdpa_sink.py` |
| `attention/kernels/sdpa_sink_writer.cpp` | Original | Concatenated L1 head writer and Split-K partial writer for `attention/sdpa_sink.py` |
| `attention/kernels/sdpa_sink_merge_reader.cpp` | Original | Stage-2 Split-K partial state reader for `attention/sdpa_sink.py` |
| `attention/kernels/sdpa_sink_merge_compute.cpp` | Original | Stage-2 Split-K FP32 merge compute for `attention/sdpa_sink.py` |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_reader.cpp` | Original | Hub mirror of `attention/kernels/sdpa_sink_reader.cpp` |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_compute.cpp` | Original | Hub mirror of `attention/kernels/sdpa_sink_compute.cpp` |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_writer.cpp` | Original | Hub mirror of `attention/kernels/sdpa_sink_writer.cpp` |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_merge_reader.cpp` | Original | Hub mirror of `attention/kernels/sdpa_sink_merge_reader.cpp` |
| `hub/attention-prep-grouped/torch-ext/attention_prep_grouped/_tensix_kernels/attention/kernels/sdpa_sink_merge_compute.cpp` | Original | Hub mirror of `attention/kernels/sdpa_sink_merge_compute.cpp` |
