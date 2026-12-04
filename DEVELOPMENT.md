# How this repository is developed

tensix-kernels is written for Tenstorrent Tensix NPUs from Tenstorrent's open software stack only.

## What is used

- **Upstream code and tools:** tt-metal and TT-NN at the version pinned in this repository (v0.81.1), the ttsim
  simulator, tt-forge and tt-mlir where named, and Tenstorrent's public documentation and community answers.
- **Model code and weights:** public Hugging Face repositories under the licenses their cards declare; files adapted
  from them keep their copyright lines and are listed in ORIGINS.md.
- **Our own designs:** each change starts as a written specification of our own design (the algorithm, the data
  layout, the API, the tests and their tolerances). The specification is reviewed before any code is written, and it
  contains no third-party code.

## What is not used

While code for this repository is developed, nothing is used from any hardware vendor other than Tenstorrent's open
releases: no other vendor's SDK, source code, documentation, test facility or hardware. Defaults that depend on a
device (core counts, memory banks, L1 sizes) are read from the device at run time; tuned settings are starting
points, not measurements of a particular device.

## How a change is made

1. A specification is written and reviewed for third-party content.
2. A developer who works only from the specification and the public stack implements it in a clean checkout that
   holds this repository, the pinned upstream release and ttsim, and nothing else.
3. The change runs on ttsim through the checks named in AGENTS.md and RUNNING.md; its results are compared with
   float64 or bf16 references at the tolerances the specification fixes.
4. Every file's origin is recorded in ORIGINS.md (and NOTICE for files that follow tt-metal), with SPDX headers.
5. Each commit is reviewed for third-party content, including a token comparison against code we may not use, before
   it is pushed; commits are signed.

## Releases before this process

v0.1.0 (2026-11-16) predates it. It was written by Xylolabs from upstream tt-metal, TT-NN and ttsim only (see
ORIGINS.md), and before release a token comparison against code we may not use found no match beyond upstream
code. Releases after v0.1.0 follow the process above.

## Log

| Date | Change | Specification (name, MD5) | Upstream | Checks |
|---|---|---|---|---|
| 2026-11-24 | docs(origins): record every file's origin | 01-origins-md.md, 0fb963254532e4ff23a9568d4dce868a | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | pytest tests/test_origins.py (2 passed), gated_delta/tests/check.py on ttsim (exit 0), ruff check and format of tests/test_origins.py (clean; the older files carry findings that predate this change) |
| 2026-12-03 | feat(attention): attention_prep and gated_join | attention-prep.md, 766134d13aafe239fbf0b8ed392a0f87 | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | attention/tests/test_attention.py on ttsim (13 passed, 774 comparisons; the trace checks print SKIP under slow dispatch), examples/attention_example.py (exit 0), tests/test_origins.py (2 passed) |
| 2026-12-03 | feat(gated_delta): the verify step's fast data-movement path | gdn-decode-step.md, 485800ebf820524c3c7f2a6a079de27a | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | gated_delta/tests/check_fast.py on ttsim (small at R 1 to 4, qwen-32 and qwen-48 at R 1 and 4: every word of o, state, slots, conv state and window equal to the existing path's; the poison switch, its control, the state ring at 2, the fallback and the refusals; float64 within the public bars; the trace check prints SKIP under slow dispatch), gated_delta/run_tests.sh with TT_METAL_MODELS, tests/test_origins.py. The optional compute groupings of the specification's section 3.4 are not part of this change (head_batch=True is refused) |
| 2026-12-04 | feat(moe): the grouped-expert MoE for chunks of more than 32 rows | moe-grouped-prefill.md, 4c0bc45f5641f6df73e5fe4371551eb2 | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | moe/tests/test_moe_grouped.py on ttsim (the six cases of the specification: route_rows, the plan, the gather and the combine against their references exactly; yt written whole after a NaN fill; y against float64 at HiFi4 and HiFi2 and against the R-row ops; mb, nocs, rot, depth, rows_per_call and a row permutation bit for bit; nh 2; S = 100; the down bias; the trace check prints SKIP under slow dispatch), moe/tests/test_moe.py and examples/moe_example.py (the route kernel's tile loop), tests/test_host_guards.py (the refusals and the no-read-back check with a stand-in ttnn), tests/test_origins.py |
| 2026-12-04 | feat(prefill_glu): the fused GLU projections for prompt rows | glu-prefill-matmul.md, ff1ab7b41d85ff149cfd4d10b6c5aa39 | tt-metal/TT-NN v0.81.1, ttsim v1.16.0 | prefill_glu/tests/test_glu_matmul.py on ttsim (the ten cases of the specification, each with bfloat4_b and bfloat8_b weights, interleaved and width-sharded, at LoFi and HiFi4, the first also bfloat16 and HiFi2: raw g and u word for word against ttnn.linear, exact h word for word against the stock chain, the fp32 mode and gelu_tanh against float64 within the specification's bars, the untouched columns, the cache, the in-place block, the joined product and the fallback row block; the trace check prints SKIP under slow dispatch), examples/prefill_glu_example.py, tests/test_host_guards.py (the refusals), tests/test_origins.py. The optional fused epilogue of the specification's section 4 is not part of this change (the two-step form runs) |
| 2026-12-04 | feat(hub): Hugging Face Kernel Hub projects for dense_reader, lm_head_topk and moe | none: packaging of the existing packages (copies written by hub/sync.py) with torch-tensor entry points; no new device code | tt-metal/TT-NN v0.81.1, ttsim v1.16.0, huggingface/kernels 95535fd (kernel-builder 0.20.0-dev0), kernels 0.19.1 | kernel-builder check-config; each project built by kernel-builder's flake (build-and-copy, Nix 2.36.0 without its sandbox, which the build container cannot give: the layout, op registration and get_kernel load checks, the symbols and the digest), kernel-tool check-builds, kernels describe-api and info; each project's tests through kernels.get_kernel with LOCAL_KERNELS on ttsim Blackhole (dense-reader 9, lm-head-topk 8, moe 16, all passed) and Wormhole (8 of 9, 1 of 8, 2 of 16: the rest stop in ttsim as the repository's own tests do on Wormhole); python hub/sync.py --check; tests/test_origins.py |
