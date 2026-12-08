# AGENTS.md

Instructions for AI coding agents (Codex, Claude Code and others) working in this repository.
`CLAUDE.md` is a symlink to this file.

## What this is

Device kernels for LLM inference on Tenstorrent Tensix NPUs. They are written against stock tt-metal / ttnn 0.83.0,
launched from Python through `ttnn.generic_op`, and compiled by tt-metal's JIT at their first call; nothing in
tt-metal is rebuilt or patched. The README covers each package; each package's README gives its API, formats and
test.

## Layout

| Path | Content |
|---|---|
| `common/` | `source.py` (kernel loader, header inlining), `device.py` (device helpers), `testing.py`, `kernels/dense_ops.h`, `kernels/split.h` |
| `dense_reader/` | `linear.py`: `matmul`, `linear`, `native_weight`, top-k records, block lists |
| `lm_head_topk/` | `lmhead.DeviceHead`, `fast_head.FastDeviceHead`, `head_pick` |
| `moe/` | `moe8`: `pack`, `pack_cached`, `route`, `gate_up`, `down` and the `*_rows` forms; `moe_fast`: TRID-ring `gate_up_fast` and `down_fast`; `moe_grouped`: chunks of more than 32 rows, each chosen expert read once; `router_fused`: fused Split-K router |
| `int4/` | `w4a16` |
| `ternary_matmul/` | `t2` |
| `attention/` | `prep`: `attention_prep` and `gated_join`; `prep_kv`: `attn_prep_kv` (fused Q/K prep + direct DRAM Q + direct BFP8 paged KV cache update) |
| `prefill_glu/` | `glu_matmul`: a GLU MLP's gate and up projections for prompt rows with the activation and the product fused |
| `gated_delta/` | the gated delta rule, KDA and Mamba-2: `gdn_scan` (prefill), `gdn_verify` and `gdn_decode`, `gdn_conv`, `gdn_pconv`, `gdn_commit`, `mamba2` |
| `examples/`, `scripts/` | one example per package outside `gated_delta/` (which has its own); `setup_ttsim.sh` and `run_checks.sh` |
| `hub/` | Hugging Face Kernel Hub projects (kernel-builder, `torch-noarch`, backend `cpu`): `dense-reader`, `lm-head-topk`, `moe`; `hub/sync.py` writes their copies of the packages |
| `NOTICE`, `ORIGINS.md`, `gated_delta/ORIGINS.md` | where every file comes from |

Each package has `kernels/`, its tests (`tests/test_*.py`; `gated_delta/tests/check_*.py`) and a README.

## Setup and checks

Without a card, on ttsim, as [RUNNING.md](RUNNING.md) gives step by step:

```
scripts/setup_ttsim.sh DIR        # a Python 3.12 venv with ttnn 0.83.0 and torch, ttsim, the soc descriptor, SFPI 7.96.0
. DIR/env.sh
scripts/run_checks.sh             # 8 package test files and 7 examples, ending "run_checks.sh: all passed"
gated_delta/run_tests.sh          # gated_delta's 11 checks and 4 examples, ending "run_tests: 15 passed, 0 failed, 0 skipped"
```

- One package: `python -s <package>/tests/test_<name>.py` (dense_reader 11, lm_head_topk 6, moe 7 and moe_grouped 7,
  int4 4, ternary_matmul 8, attention 13, prefill_glu 11). All of them, the two origin tests and the 25 host guard
  tests (94 total in a git checkout):
  `pytest -s -p no:cacheprovider <tree>`. One `gated_delta` check: `python gated_delta/tests/check_<name>.py`.
- Run from outside the tree: tt-metal writes `generated/` in the working directory. Unset `PYTHONPATH` and
  `LD_LIBRARY_PATH` if they point at another torch.
- A change to `common/`, `dense_reader/`, `lm_head_topk/` or `moe/` is followed by `python hub/sync.py`, so that the
  Hub projects' copies stay equal to the packages (`python hub/sync.py --check` exits 1 otherwise).
- A change to a kernel or to its Python launcher runs that package's checks and example on ttsim before it is
  committed. Before a release, run everything, and `gated_delta/run_tests.sh` with `TT_METAL_MODELS` set (a tt-metal
  checkout whose `models/` imports), so that `check_pconv` and `check_pgates` run instead of being skipped.

## Rules for every package

- **Never widen a bar or drop a comparison to make a change pass**, and never model the simulator's rounding in a
  reference. A change that moves a bit-for-bit pair apart is a bug until explained.
- **Stock tt-metal only.** No patched tt-metal, and no API or tensor format that exists only outside upstream. The
  internals used beyond the documented kernel API are listed under "tt-metal internals" below and work on
  tt-metal v0.83.x; re-check them on any version bump, and a new one needs its line there.
- **Origins and headers.** Every source file starts with SPDX `Apache-2.0` and Xylolabs' copyright. Nothing is copied
  from tt-metal or any other code base, except the seven `gated_delta/` kernel files adapted from tt-metal v0.81.1's
  `chunk_gated_delta_rule` op (`gdn_compute.cpp`, `gdn_ops.h`, `gdn_reader.cpp`, `gdn_writer.cpp`,
  `gdn_verify_compute.cpp`, `gdn_verify_reader.cpp` and `gdn_verify_writer.cpp`). They keep Tenstorrent's SPDX copyright
  line above ours and name their tt-metal source, and `gated_delta/ORIGINS.md` lists their changes. A file whose
  structure follows a tt-metal file keeps that file's Tenstorrent SPDX lines verbatim above ours, says what was modified
  and from which tt-metal v0.81.1 path, and, like the seven, is named in `NOTICE` and in the `ORIGINS.md` that covers
  it. `NOTICE` keeps tt-metal's attribution block.
- **Nothing device-specific is fixed.** DRAM bank count, worker grid and L1 come from the device. The other defaults
  (loader counts, cores per bank) are plain settings; the docs do not say how they were chosen.
- **Correctness only.** No timing claims, and no device or board names, speeds, bandwidth, clocks, power or
  temperatures in code or docs. Tests and docs name the reference each result is compared with.
- **User docs only.** The READMEs say what a package does, its API, formats, limits and test, and how to install and
  run it. No design rationale, tuning or performance notes, and no measured numbers.
- **Seed every random tensor.**
- **Public material only.** Use public sources (tt-metal, ttnn, ttsim, Tenstorrent's documentation) and nothing you
  can't publish under Apache-2.0.

## dense_reader, lm_head_topk, moe, int4, ternary_matmul

Bars (do not change without a reason):

- References are float64: x rounded to bf16 times the weight's own device values.
- HiFi4 cases: 1 % relative error with PCC > 0.9999 (ternary_matmul 0.5 %; the dense fp32 output 0.1 %).
- HiFi2, the ops' default: moe 1.6 %, ternary_matmul 1.5 % and 0.8 %, int4 and dense_reader 1 %.
- Bit for bit: split shares and one against two loaders, block lists against one call per block, top-k records
  against the op's own output, the device pick against the host rescore, the pack cache against a fresh pack.
- `moe_grouped` (`moe/tests/test_moe_grouped.py`): route_rows bit for bit with `moe8.route` per 32-row tile; the
  plan, the gather and yt's coverage exact; each y a bf16 neighbor of the exact float32 sum of the device's partials
  and within 1 ulp of its round to nearest even; y against float64 as above (HiFi4 1 % and PCC 0.9999, HiFi2 1.6 %);
  against the R-row ops 0.1 %; `nh` 2 against 1 0.1 %; bit for bit across `mb`, `nocs`, `rot`, `depth`,
  `rows_per_call` and a row permutation; the down bias's term 1 %.

Limits an agent must keep:

- `max_banks` / `common.device.MAX_BANKS` caps the DRAM banks a weight is sharded over, and a weight sharded over
  more is refused. Keep the cap and the refusal.
- Decode only: rows ≤ 32 (top-k ≤ 16 rows, rows × k ≤ 64), except `moe_grouped` (chunks of more than 32 rows; k_s ≤
  16, k_s × nh ≤ 8, at most 65536 gathered rows a call). Weights are DRAM width-sharded: `bfloat8_b`,
  `bfloat4_b` or `bfloat16` for dense_reader; BFP4 packs for moe; int4 and BFP2 for int4 and ternary_matmul.

## attention

Bars (`attention/tests/test_attention.py`): against the float64 reference of the same bf16 inputs, relative L2
error at most 0.5 % and PCC at least 0.9999 per output tensor (q, k, a normed v, the gated join); bit for bit (as
integers) for copies, padding rows (+0), work splits, T rows against one-row calls, repeated calls, DRAM against L1
sources, the two gate layouts and the cache write. The trace check needs fast dispatch and prints SKIP on ttsim.

## prefill_glu

Bars (`prefill_glu/tests/test_glu_matmul.py`): raw g and u word for word against `ttnn.linear` on the same configs;
exact h word for word against the stock chain (`silu`, `gelu`); the float32 mode and `gelu_tanh` against float64 by
mean relative error, at most 1.05 times the stock chain's (`silu`, `gelu`, float32 mode) or the host 16-bit model's
on the device's own g and u (`gelu_tanh`), plus 1e-6; every mode at HiFi4 within 1 % relative L2 error and PCC above
0.9999 of float64; the columns outside the written range, two identical calls, a cached program against a fresh one
and the fallback row block word for word. Compare words, not floats. The trace check needs fast dispatch and prints
SKIP on ttsim.

## gated_delta

Bars (`gated_delta/tests/_verdict.py`; every check exits 1 on a miss; `run_tests.sh` exits 0 only when all pass):

- Against the float64 reference (`gdn_scan.torch_recurrent` and each test's own): relative L2 error ≤ 2 % and
  PCC ≥ 0.9999 on every compared tensor, outputs and final states. Tighter where a test says so: `check_kda.py` 1 %;
  `check_mixer.py` 1.5 % on the output, 1 % on the state.
- Bit for bit: R rows in one verify call against R chained one-row calls; each state slot against the state after its
  row; T conv tokens in one call against T one-token calls; the conv state's shift; the prompt conv and gates against
  upstream's stock ops; the commit against its sources; the verify's fast path (`fast=`) against its existing path
  (o, state, slots, conv state, window).
- A comparison line saying `DIFFERENT`, or a NaN or inf anywhere, fails.

State layouts (all TILE_LAYOUT; verify/decode recurrent states and convolution states are caller-owned and updated
in place; prefill allocates its final state unless `out_state` is supplied):

- Gated delta rule and KDA recurrent state: `[B, HV, K, V]`, key dim K as rows, value dim V as columns;
  o = q·S, S' = exp(g)·S + β·kᵀ(v − k·exp(g)·S). The same order as flash-linear-attention's and Hugging Face
  Qwen3-Next's `recurrent_state`. float32; the gated delta rule also takes bf16; KDA requires float32.
  Prefill (`gdn_scan.gated_delta_rule`) takes `initial_state` in any shape with that tile order (`[B·HV, K, V]`
  works) or `None` for zeros, and returns `final_state` `[B, HV, K, V]` or writes it into `out_state` (which may be
  `initial_state` itself).
- Verify and decode (`gdn_verify.gated_delta_verify`, `gdn_decode.gated_delta_decode` at R = 1): the state is read
  once and the state after the last row is written back into it. `slots` are R − 1 tensors laid out exactly as the
  state; `slots[r]` is the state after row r. Rejecting draft rows means committing the right slot into the state
  (`gdn_commit.commit`). R is 1 to 32 a call.
- Conv state: `[B, 3, C]` bf16, rows 0 to 2 the last three inputs, oldest first. Kernel size 4: tap k goes with state
  row k, tap 3 with the new token. Shifted in place; T is 1 to 29 tokens a call, with an optional window
  `[B, 3 + T, C]` for T > 1.
- Mamba-2 SSM state: `[B, HV, N, P]`, d_state N as rows, head dim P as columns, float32 by default; bf16 storage is also accepted. Updates use fp32 Dst. That is the transpose of
  Hugging Face Mamba2's cache (`[B, H, P, N]`): loading or saving one transposes the last two dims.
- Gates: raw a and b at element columns `a_col + hv` and `b_col + hv` of their tensors (g and β computed in the kernel
  from `raw_gates = (a_neg, dt_bias)`), or g and β directly without `raw_gates`.
- Shapes: head dims and channel counts are multiples of 32, and value heads a multiple of key heads.

## tt-metal internals

Used beyond the documented kernel API; they work on tt-metal v0.83.x:

- `_llk_unpack_reconfig_data_format_srca_impl_` with `get_local_cb_interface(get_operand_id(cb)).fifo_page_size`,
  `p_dim_stride_target` and `DataFormat::Bfp2_b` (the BFP2_b srcA switch of `ternary_matmul/kernels/t2_compute.cpp`
  and `t2m_compute.cpp`);
- `MEM_ZEROS_BASE` and `MEM_ZEROS_SIZE` (`lm_head_topk`, `moe`, `ternary_matmul`, `attention`, `mhc`, and `flung` readers and writers);
- the `SFPU_UNARY_CALL` and `SFPU_BINARY_CALL` macros with `ckernel::sfpu::calculate_*` functions
  (`calculate_silu`, `calculate_sfpu_binary_mul`) and `_sfpu_sigmoid_` in `common/kernels/dense_ops.h`, plus
  `llk_unpack_AB_matmul_init`, `llk_unpack_AB_matmul`, `llk_math_matmul_init`, and `llk_math_matmul` in
  `mhc/kernels/mhc_mega_compute.cpp`;
- in `gated_delta/`: `_llk_math_eltwise_unary_sfpu_params_` and `_llk_math_eltwise_binary_sfpu_params_` (the
  partial-tile SFPU helpers in `kernels/gdn_compat.h`), `ckernel::sfpu::calculate_softplus`, `calculate_sigmoid`,
  `calculate_silu`, `calculate_sfpu_binary`, `calculate_sfpu_binary_mul`, `calculate_rsqrt` and `calculate_clamp`,
  `TTI_STALLWAIT`, and `MEM_ZEROS_BASE`.

## Style

- Follow the surrounding code: Python as the packages write it, C++ kernels in the form of the existing kernels.
- American spelling in code, comments and docs.
- Plain, short docs: say what a thing does, what it is compared with, and how to run it.
- Commits: Conventional Commits with a gitmoji, imperative mood, header under 72 characters, for example
  `fix(moe): 🐛 keep the router's top-k order for ties`. One change per commit, signed.
