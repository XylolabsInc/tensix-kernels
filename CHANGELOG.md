# Changelog

## 0.6.1 (2027-01-01)

### Added

- `fast_rmsnorm.reduce4_post_pre_rmsnorm_fp32` adds up four ranks' partial rows, applies the post-norm, the float32
  residual and an optional layer scalar, and returns the next pre-norm, in one program. `pack_dense_norm_weight` packs its
  post-norm weight.

## 0.6.0 (2026-12-31)

### Changed

- TT-NN 0.85.0 and SFPI 8.6.0.
- On Blackhole, the prompt GLU computes `silu(gate) * up` in one SFPU call, as `ttnn.mul` does in TT-NN 0.85.0.

### Fixed

- The grouped MoE reader makes each read address for the NoC that carries the request.

## 0.5.3 (2026-12-30)

### Added

- `attention/mla_decode.py`: one decode step of multi-head latent attention for GLM-4.7-Flash. It splits the joined query and latent projection, applies the
  norms and the rotary embedding, writes the latent cache and expands the values.
- `moe_relu2`: the host pack from experts already stored as BFP4 or BFP8 tiles, with padding for tensor parallel and an
  optional cache on disk.

## 0.5.2 (2026-12-30)

### Added

- Routing for expert counts that are not a multiple of 32 and for output scales up to 16, in `moe8.route` and the fused router. Nemotron-3.5-Bolt-74B-A9B needs both.

## 0.5.1 (2026-12-30)

### Added

- `moe8.route(kind="sigmoid_logit_add")` for Kolibri-1.1: the top k by logit plus bias, weights from the sigmoid without the
  bias. Kolibri needs this version; on 0.5.0 it stops with an assertion.

## 0.5.0 (2026-12-29)

### Added

- `ple/`: a table in BFP4 (`pack_ple_bfp4_pages`, `PleTable(bits=4)`), 72 bytes a row instead of 40. `ple_gather_int2` returns
  its values exactly, so a table exported in BFP4 is no longer rounded a second time.
- `moe8.pack_host_tiles`: the host pack from experts already stored as BFP4 or BFP8 tiles, without decoding and encoding them.

## 0.4.0 (2026-12-28)

### Added

- Four-rank decode for dense models: single-row reduction, residual addition and RMSNorm in one op, with an optional
  second norm ([guide](docs/dense-tp4.md)).
- `gated_delta/mamba2_scan.py`: Mamba-2 prompts in chunks instead of one token at a time, with an FP32 prompt
  convolution and exact BF16 history. It is also in the gated-delta Hub package.
- A Python distribution with the kernel sources, and a source distribution with the usage guide.

### Fixed

- On Blackhole, a data-movement core could send bytes from before its last store. The PLE ring and gate writers and
  the mHC pre reader could also multicast an old flag and leave peers waiting. These sends now wait for the store, in
  attention, dense and RMSNorm, Flung, gated delta, LM head, mHC, MoE, prefill GLU, Strata and ternary matmul. We have
  seen no wrong output from this race and did not measure how often it happens.
- RMSNorm and the four-chip reduction also wait for the last store before they hand data to the next circular buffer. The
  other kernels do this only when built with `TK_ENABLE_CB_STORE_READBACK`.
- The unused rows of a dense projection tile are zero before it is returned, and updates to cached launch arguments
  are serialized.
- The dense-reader, fast-rmsnorm, gated-group-rmsnorm and LM head Hub packages hold only the operations they expose.

## 0.3.0 (2026-12-27)

- `attention/batch_prep.py`: `batch_attention_prep` normalizes and rotates Q and K for up to 32 users and writes K and V
  into their paged caches in one op; `batch_attention_join` puts the attention output into the rows the output projection
  reads. Both need BF16 caches and one Blackhole chip.
- `strata/`: experts are uploaded in pages of at most 32 KiB. With ttnn 0.83.0, sharded pages above 130,880 bytes that
  are not a multiple of 4,096 could hang a model while it loaded.
- `dense_reader/fast_linear.py`: `pack_weight` takes `tiles` (and `glu_tiles`), the weight's own BFP tiles as an export
  stores them, and only puts them in bank order. The device bytes are the same as from packing the values.
- `lm_head_topk`: `FastDeviceHead` and `lmhead_topk_op` take up to 32 rows in one pass over the head's weights
  (`FastDeviceHead.API_VERSION` 2). One row gives the same records as before.

## 0.2.0 (2026-12-22)

### Added

- `scripts/install.sh` creates `.venv` with ttnn 0.83.0, a CPU build of torch 2.15.0, pytest and SFPI 7.96.0; `--ttsim`
  sets up the simulator in `.ttsim/`.
- `pytest --host-only` runs the guard and planner tests against a stand-in ttnn, with no device and no ttnn wheel.
- `gated_delta`: `gdn_verify.prepare_folded_decode` packs a layer's decode coefficients before a trace capture, and
  `common.device.decode_l1` holds one L1 budget across warmup and capture.
- `moe/moe_relu2.py`: `clamp_limit` for the clamped squared ReLU, `relu(L * tanh(x / L))^2`, and `bfloat8_b` weights;
  `moe_fast.down_fast` takes `ep_skip`.
- `strata/`: added hardware-FPU 1-pass and 2-pass KDA recurrence (`bh_kda_fast.py`, `bh_kda_{1pass,step,gnorm}_*.cpp`), hardware-FPU 4x4 Sinkhorn reduction (`bh_sinkhorn_fpu_*.cpp`), fused 4-chip mHC injection (`mhc_inject_reduce4`), dual-NOC reduce-add-RMSNorm (`bh_rar_v2_*.cpp`, `bh_reduce_add_rmsnorm_*.cpp`, `reduce4`, `reduce_add_rmsnorm`, `reduce_add_rmsnorm_v2`), MLA Q/KV prep/pack (`bh_mla_prep_pack.cpp`), fused SFPU clamped SwiGLU (`bh_clamped_swiglu_*.cpp`), gated shared-expert add (`bh_gated_add.cpp`), per-chip vocabulary argmax (`bh_local_max16.cpp`), direct-logits group-limited router (`bh_group_router_logits.cpp`), fused shared-expert decode and `gu_ps` paired splitting in `strata_moe` / `strata_moe_prefill`, and updated `hub/{strata-moe,sinkhorn-mhc,gdn-gates-sfpu}`.
- `dense_reader/fast_rmsnorm`, `moe/moe_fast`, `moe/kernels/moe_route.cpp`, `gated_delta/gdn_verify.py`, `lm_head_topk/{fast_head,head_pick}.py`: added two-RISC zero-modulo row-0 streaming in `fast_rmsnorm`, fused FP32 residual preload and weighted `down_bias` accumulation in `moe_fast.down_fast` (`moe_fast_dn_compute.cpp`), piecewise-linear sigmoid bounds in `moe_route.cpp`, one-head-per-core folded-convolution planning in `gated_delta`, multi-chip `1xN` mesh sharding in `FastDeviceHead` / `head_pick`, and symlink-safe `Path(__file__).parent` kernel path resolution.
- `strata/`: added zero-semaphore Strata v1.2 mixed-precision MoE decode and batched prefill kernels (`strata_format.py`, `strata_moe.py`, `strata_moe_prefill.py`, `strata_fwht128.cpp`, `strata_moe_{gu,dn}*.cpp`, `bh_moe_{bucket,scatter}.cpp`), 4-stream Sinkhorn-Knopp mHC kernels (`bh_sinkhorn_mhc.py`, `bh_sinkhorn_mhc*.cpp`, `bh_glm53_mhc_{collapse,inject}.cpp`, `bh_sinkhorn_reduce_4x4.cpp`, `bh_mhc_*`), SFPU/BRISC GDN gates, KDA f-scale concat, group/softmax top-k routers (`bh_fast_aux.py`, `bh_group_router.py`), and 160-dim INT4/INT2 PLE gather (`ple_gather_160.py`).
- `hub/` projects (`hub/sync.py`): added Hugging Face Kernel Hub projects for `strata-moe`, `sinkhorn-mhc`, and `gdn-gates-sfpu`.
- `dense_reader/fast_linear.py`: added `sbw=1` subblock support and automatic `sbw=1` selection for narrow non-GLU projections (`nt_real <= banks`), distributing tiles across banks.
- `dense_reader/kernels/fast_rmsnorm_{reader,writer}.cpp`: replaced per-word volatile L1 staging copies with a single `invalidate_l1_cache()` and memory fence before CB push and NOC writes.
- `hub/` projects (`hub/sync.py`): updated `dense-reader`, `lm-head-topk` (adding `FastLMHead` /
  `prepare_fast_head` for `bfloat4_b`, `bfloat8_b`, `bfloat16`), and `moe` (adding `bfloat8_b`,
  `moe_fast`, `moe_relu2`, `router_fused`), and added Hugging Face Kernel Hub projects for
  `fast-linear`, `fast-rmsnorm`, `gated-group-rmsnorm`, `gated-delta`, `attention-prep-grouped`,
  `mhc`, and `ple`.
- `moe/moe8.py`, `moe/moe_fast.py`, `moe/moe_grouped.py`: added native `bfloat8_b` expert packing
  and execution (`TB=1088`), plus non-gated `act="relu2"` grouped MoE support.
- `dense_reader/fast_linear.py` (`fast_linear_{reader,compute}.cpp`): added multi-chip 1-D mesh
  column/row packing (`mesh_chips`, `mesh_axis`) with output topology update, fused `glu_act=2`
  (ReLU-squared), and optional per-column `scale_tensor` fusion.
- `dense_reader/fast_rmsnorm.py` (`fast_rmsnorm_{reader,compute,writer}.cpp`): overlapped NOC
  staging reads with CB setup and packed per-core rows into compact dense tiles.
- `gated_delta/kernels/gdn_fast_writer.cpp`: overlapped initial state DRAM reads into `cb_S0`
  while the reader fetches inputs.
- `dense_reader/fast_rmsnorm.py` (`dense_reader/kernels/fast_gated_gnorm_*.cpp`): single-row decode
  gated group RMSNorm (`gated_group_rmsnorm`) splitting channel groups across independent cores with
  FP32 SiLU gating, HiFi4 sum-of-squares reduction, FP32 rsqrt, and single BF16 rounding.
- `attention/prep.py`: single-launch `attention_prep_grouped` and `gated_join_grouped` for multi-group
  1-head paged caches over the existing prep and join kernels.
- `moe/moe_relu2.py` (`moe/kernels/moe_fast_up_*.cpp`, `moe/kernels/moe_upr*.cpp`): banked BFP4_b
  non-gated ReLU-squared MoE (`up -> relu(x)^2 * w -> down`) sharing `moe8`/`moe_fast` down layout
  with host disk cache (`pack_relu2_host`, `pack_relu2_cached`).
- `moe/moe_fast.py` (`moe/kernels/moe_fast_gu_{reader,writer}.cpp`): added multi-group (`G <= 4`),
  inline per-expert `gu_bias`, `kblock=True`, and `swiglu_oai` clamped activation support.
- `dense_reader/fast_linear.py` (`dense_reader/kernels/fast_linear_prefill_*.cpp`): K-chunked M-blocked
  prefill path using FP32 packer L1 accumulation (`pack_reconfig_l1_acc`) and `UnpackToDestFp32`
  final readback with bank-staggered activation reads over the same packed weight layout.
- `dense_reader/fast_rmsnorm.py`: fused optional BF16/FP32 `residual`, post-norm `scalar`, and FP32
  `out_dtype` modes preserving separate-op BF16 rounding semantics.
- `lm_head_topk/fast_head.py`: extended `pack_lmhead_subblock`, `lmhead_topk_op`, and `FastDeviceHead`
  from BFP4-only to native `bfloat8_b` and `bfloat16` weights with configurable `fidelity`.
- `dense_reader/fast_linear.py` (`dense_reader/kernels/fast_linear_*.cpp`): subblock-major contiguous TRID-ring
  K-innermost linear op supporting BFP4 (bit-exact `HiFi3` promotion), BFP8, and BF16 weights with fused SwiGLU/
  GeGLU, overlapped residual preload (`TRID 7`), row-0 decode (`XROWS=2`), and multi-group prefill.
- `dense_reader/fast_rmsnorm.py` (`dense_reader/kernels/fast_rmsnorm_*.cpp`): multi-core 64B-aligned single-row
  decode RMSNorm with FP32 reduction matching single-core `ttnn.rms_norm` within 1 BF16 ULP.
- `dense_reader/linear.py` & `dense_compute.cpp`: `NS == 1` single-Dst-acquire path, wider `cores_per_bank`
  planning on larger grids, and bit-exact BFP4 `HiFi4 -> HiFi3` promotion (`dense_reader` and `moe_fast`).
- Fixed `gated_delta/tests/check_fast.py` trace helper preserving fixed `a_neg/dt/w`, and fixed `moe/moe_grouped.py`
  & `prefill_glu/glu_matmul.py` device identity checks to use `.device().id()` instead of Python `id()`.
- `mhc/mega.py` (`mhc/kernels/mhc_mega_*.cpp`, `mhc/tests/test_mhc_mega.py`): single-dispatch 4-stream manifold
  Hyper-Connections mega-kernel (`mhc_mega_op`, `pack_w_down_mega`, `pack_w_up_mega`, `pack_gamma_mega`,
  `pack_router_mega`) with live-face reads, compact 256 B/tile gamma packing, local constant generation,
  128 B Face-0 dual-NOC all-reduce, optional live-row outputs, and fused MoE router with parallel Top-K
  (`fast_topk=2`).
- `lm_head_topk/fast_head.py` (`lm_head_topk/kernels/fast_head_*.cpp`, `lm_head_topk/tests/test_fast_head.py`):
  single-dispatch K-innermost TRID-ring BFP4 LM head (`pack_lmhead_subblock`, `lmhead_topk_op`, `FastDeviceHead`)
  with NaN-safe SWAR top-k scan feeding `head_pick.pick`.
- `moe/moe_fast.py` (`moe/kernels/moe_fast_*.cpp`, `moe/tests/test_moe_fast.py`): TRID-ring + XROWS + `split_last`
  + compact exact-width decode ops (`gate_up_fast`, `down_fast`) consuming `moe8.pack()` tensors without repacking.
- `attention/prep_kv.py` (`attention/kernels/prep_kv_*.cpp`, `attention/tests/test_prep_kv.py`): single-dispatch
  decode head prep (`attn_prep_kv`) fusing Q/K RMSNorm, partial RoPE, direct DRAM Q output, direct BFP8 paged
  KV cache update, and optional gate copy for fused or split QKV inputs.
- `gated_delta`: `GDN_VF_COLD_OS` (`cold_os` parameter in `gdn_verify.py` and `gdn_decode.py`) compiling once-a-call
  helpers in `gdn_verify_compute.cpp` with `-Os` while preserving bit-exact outputs.
- `flung/`: semi-autoregressive FLUX-style Text-DiT kernels (`flung/ops.py`, `flung/kernels/flung_*.cpp`):
  persistent KV tail writer (`flung_kv_write`), FP32-dest fused SwiGLU split (`flung_swiglu_split`), and 6-way
  direct `ROW_MAJOR` modulation LUT unpacker (`flung_mod_split6`), with `flung/tests/test_flung.py` and host guards.
- `dense_reader` and `lm_head_topk`: NaN-safe 32-bit SWAR row pre-filter (`topk_swar=True`) in `dense_writer.cpp`
  that skips scalar top-k updates when a packed tile row cannot beat the running floor.
- `gated_delta`: sigmoid output gate mode (`output_gate_type="sigmoid"`, `GATE_SIGMOID=1`) in `gdn_scan.py`,
  `gdn_verify.py`, `gdn_decode.py`, `gdn_compute.cpp`, and `gdn_verify_compute.cpp`, with
  `gated_delta/tests/check_sigmoid_gate.py`.
- `moe`: fused Split-K router (`moe/router_fused.py`, `moe/kernels/moe_router_fused_*.cpp`, `moe_router_math.h`) and
  shared-expert slot packing (`append_shared_expert` in `moe/moe8.py`), with `moe/tests/test_router_fused.py`.
- `mhc/`: 4-stream manifold Hyper-Connections kernels (`mhc/mhc4.py`, `mhc/kernels/mhc_*.cpp`, `mhc_sfpu.h`):
  `mhc_pre` and `mhc_inject_pre` (FP32 RMSNorm, stream injection, and pre-mix) and `mhc_down_up` / `mhc_down_mid` /
  `mhc_up_combine` (fused `down_proj` with `H_res`/`H_post` stream residual merge), with `mhc/tests/test_mhc.py`.
- `ple/`: Per-Layer Embedding kernels (`ple/gather.py`, `ple/fused.py`, `ple/tok_ring.py`, `ple/kernels/*.cpp`,
  `ple_sfpu.h`): symmetric INT2-b32 gather with n-gram hashing, `ple_gate_fused`, `ple_conv_ring_add_fused`, and
  single-core `tok_advance_ring`, with `ple/tests/test_ple.py`.
- `tests/test_host_guards.py`: host guard and numerical oracle tests for `topk_swar`, sigmoid GDN gating,
  `moe/router_fused.py`, `mhc/mhc4.py`, and `ple/`.
- `hub/`: projects for the Hugging Face Kernel Hub, built with kernel-builder (`torch-noarch`, backend `cpu`), for
  `dense_reader` (`Xylolabs/dense-reader`), `lm_head_topk` (`Xylolabs/lm-head-topk`) and `moe` (`Xylolabs/moe`):
  entry points that take and return torch tensors, a copy of the packages each runs (`hub/sync.py`), a card, an
  example and tests that load the kernel with `kernels.get_kernel`.
- `prefill_glu`: `glu_matmul`, a GLU MLP's gate and up projections for prompt rows in one 2-D multicast matmul
  program per column block (the stock program config's grid and blocks, the gate's and the up's columns of a pass
  side by side), with the activation (`silu`, `gelu`, `gelu_tanh`) and the product fused and h written into its
  columns of the joined output; weights `bfloat4_b`, `bfloat8_b` or `bfloat16`, interleaved or width-sharded, read in
  place from wider tensors; an exact mode bit for bit with the stock `ttnn.linear` and `ttnn.mul` chain, a float32
  mode and a raw mode; with `examples/prefill_glu_example.py`.
- `moe_grouped`: one MoE layer's routed experts for a chunk of more than 32 rows, each chosen expert's packed weights
  read once for all its rows: routing of every row on the device (`route_rows`, the route kernel over runs of row
  tiles), a counting-sort plan by expert on one core, a gather (`ttnn.embedding`), expert units of 1, 2 or 4 row
  tiles with an optional split of I, a float32 scatter and an in-order float32 combine; `moe()` for the whole layer
  and `add_down_bias` with stock ops. Nothing is read back to the host.
- `attention`: `attention_prep`, an attention layer's decode-step head preparation in one dispatch (per-head q / k / v
  RMSNorm, rotate-half RoPE over a full or partial rotary width, the output gate's split for the interleaved and
  blocked q layouts, an optional bf16 KV-cache write at a position read on the device), and `gated_join`, the decode
  SDPA's heads joined and times sigmoid(gate) per element or per head; with `examples/attention_example.py`.
- `gated_delta_verify` (and `gated_delta_decode`) takes a second data-movement path for 1 to 4 rows with one group of
  items a core (`fast=`, `state_ring=`; `fast_takes()`): span reads, reads split over both data-movement cores, the
  states read into a ring by the writer; bit for bit with the existing path, which still runs any other call.

### Changed

- `hub/`: each Kernel Hub repository now ends in `-Tenstorrent-Tensix` (`Xylolabs/moe` is now
  `Xylolabs/moe-Tenstorrent-Tensix`, and the same for the other 12 projects), and `hub/upload.py` reads the repository
  id from the project's `build.toml`. The Hub redirects the old ids.
- Pin tt-metal / ttnn to 0.83.0 and SFPI to 7.96.0 for the ttsim setup.

### Fixed

- `attention/sdpa_sink`: the merge step adds every split's numerator, the running numerator stays in FP32, and a cached
  program checks its buffers against the free L1 again.
- `moe8.route`: cached programs are keyed by the device and the logits' row stride.
- `moe8`: `bfloat8_b` packs use their own tile size in every reader and writer, and `down` skips the read on a core with no
  columns.
- `dense_reader/fast_rmsnorm`: the post-norm scalar applies after the residual add, and BF16 outputs are rounded.
- `gated_delta/mamba2.py`: the lower clamp of dt comes from `time_step_limit` (0 when the config has none).
  `time_step_min` was used before, which clamped small steps.
- `strata/strata_moe.py`: padding of unequal expert shards keeps each DRAM bank's byte stream.
- `hub/upload.py` finds Hugging Face's `kernels` package when a package's own `kernels/` directory is on `sys.path`.
- `attention/sdpa_sink`: stage 1 now rescales the running denominator `l` with the same broadcast alpha as the
  numerator. `l` used the FP32 alpha while the numerator used its TF32 broadcast, so outputs drifted low each time the
  running max rose: 1.6 % at 4,096 tokens with one split and steadily rising scores, on a Blackhole p300c.
- `hub/sync.py`, `hub/upload.py`: disabled bytecode emission (`PYTHONDONTWRITEBYTECODE=1`), excluded and pruned `__pycache__` / `*.pyc` artifacts during sync and staging, and enforced `ignore_patterns` plus remote tree checks on Hub uploads.
- `attention/tests/test_attention.py` writes each case's inputs to the device before the trace capture and always ends
  the capture: on a Blackhole p300c chip (fast dispatch, where the trace check runs) the writes inside the capture
  stopped it ("Writes are not supported during trace capture") and the unended capture failed every later case, 13
  of 13; now 13 pass. ttsim skips the trace check.
- `int4/tests/test_int4.py` compares the dequantized bfloat8_b weight with TT-NN's own host bfloat8_b rounding of q * s
  (below 1 %, PCC above 0.9999) and with q * s itself at PCC 0.9998: no bfloat8_b copy of these values reaches PCC
  0.9999 against q * s (the host rounding gives 0.99987), so the test failed on a Blackhole p300c chip although the
  device matches the host rounding (PCC 0.99997).
- `pytest -s .` at the root leaves `hub/` out: the Hub projects' `tests` packages collided there and stopped the
  collection, so none of the package suites ran.
- The Hub cards, examples and tests pass `trust_remote_code=[repo]` to `get_kernel`: kernels 0.19 refuses a kernel
  of a publisher the Hub does not mark trusted, which Xylolabs is not.
- `lm_head_topk` clears the record slots a call with a smaller plan no longer writes, so an earlier call's logits cannot win.
- `moe_route.cpp` saturates the routing bounds and the softmax difference instead of overflowing, and compares group
  sums without saturating distinct sums into ties.
- The plan and program caches of `dense_reader` are keyed by device, and each cached device's wrapper is kept alive so
  its id is not reused.
- `dense_reader.linear` refuses `activation="silu"` together with a supplied `out` buffer (AssertionError); it wrote the
  raw matmul into `out` and returned another tensor.

## 0.1.3

### Fixed

- `head_pick.pick` and `pick_records` take at most 32 rows, the rows of the output page, and refuse an `out` that is
  not a `[1, 1, 32, 32]` uint32 row-major tensor interleaved in DRAM.
- `gdn_commit.commit` refuses pairs whose destination is another pair's source or destination, as the copies are
  unordered.
- The pack cache of `moe8` fingerprints every byte of the weights, not every 4093rd value; a cache made before this
  release is taken again with `rebuild=True`.
- `int4_weight`, `ternary_weight` and `moe8.pack` and `pack_cached` check an explicit `banks` against the device's
  banks and against `max_banks` or `MAX_BANKS` (ValueError).

## 0.1.2

### Fixed

- `dense_reader.linear` and `ternary_matmul.t2.linear` treat every leading dimension of x as rows.
- `rotate_rows` no longer reuses another sign mask's rotation after a buffer address is reused.
- The top-k candidate writers rank -0 with +0 and every NaN above all values, as lm_head_topk's pick does.
- The dense_reader planner counts the residual and top-k record CBs in its L1 fit.
