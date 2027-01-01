<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-kernels</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-C%2B%2B-007ec6" alt="Language C++">
  <a href="https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="RUNNING.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

Faster kernels for running LLMs on Tenstorrent chips with TT-NN, Tenstorrent's library. [tensix-runner](https://github.com/XylolabsInc/tensix-runner) and [tt-strata](https://github.com/XylolabsInc/tt-strata) use them, and your own TT-NN code can call them through `ttnn.generic_op`. With them, Qwen3-4B with its MLP weights packed in BFP4 (4-bit) decodes at [105.0 tokens/s](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/tenstorrent-blackhole.md) on one Blackhole chip in traced batch-1 decode at an empty context, with a 180 W limit and MTP off (2026-12-21).

## Quickstart with agents

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/tensix-kernels by following its docs/agent-quickstart.md
```

## Slowstart for humans

These steps are for Ubuntu 24.04 on x86-64 and need no card. They install TT-NN 0.85.0 with Tenstorrent's Blackhole simulator and run one kernel test on it. tt-metal, Tenstorrent's low-level library, compiles the kernels when they are first called. `PIP_EXTRA_INDEX_URL` picks the small CPU build of PyTorch:

```sh
sudo apt update && sudo apt install -y curl git python3.12 python3.12-venv libatomic1 libmpc3 xz-utils
git clone --branch v0.6.1 --depth 1 https://github.com/XylolabsInc/tensix-kernels.git
cd tensix-kernels
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu ./scripts/install.sh --ttsim
source .ttsim/env.sh
python -s dense_reader/tests/test_dense_reader.py
```

The test compares the kernels' results with references and prints this near the end:

```text
12 passed, 0 failed
```

With a Tenstorrent card and its driver ([tt-installer](https://github.com/tenstorrent/tt-installer)), run `./scripts/install.sh` and `source .venv/bin/activate` instead, then the same test. `scripts/run_checks.sh` runs the main tests and examples, and [Tests](#tests) lists the rest. [RUNNING.md](RUNNING.md) gives each step by hand, and each package's README has its API and formats.

## Packages

| Package | Contents |
|---|---|
| [`dense_reader/`](dense_reader/README.md) | BFP4/BFP8/BF16 decode matmul with fused output stages (column scales, SwiGLU/GeGLU, residual add, FP32 output), top-k records (optional SWAR pre-filter), and block lists |
| [`lm_head_topk/`](lm_head_topk/README.md) | Top-k vocabulary search (or single-dispatch BFP4 `FastDeviceHead`), exact BF16 rescore on host or device, and draft-head record picks |
| [`moe/`](moe/README.md) | Sparse MoE layer: on-device softmax/sigmoid routing (plus Split-K router), 1-to-32 row and chunked grouped-expert execution, and BFP4/shared-expert packing |
| [`int4/`](int4/README.md) | Single-token INT4 matmul (group-32 scales) and multi-row dequantize to `bfloat8_b` |
| [`ternary_matmul/`](ternary_matmul/README.md) | Ternary `bfloat2_b` matmul with group scales and optional fused block Hadamard rotation |
| [`attention/`](attention/README.md) | Single-dispatch decode head prep (`attention_prep`, `gated_join`, fused `attn_prep_kv` with direct DRAM Q and BFP8 paged KV update) for 1 to 4 rows, and `batch_attention_prep` and `batch_attention_join` for up to 32 users |
| [`prefill_glu/`](prefill_glu/README.md) | Fused 2D multicast gate/up GLU prefill matmul (SwiGLU/GeGLU) with exact, FP32, and raw check modes |
| [`gated_delta/`](gated_delta/README.md) | Linear-attention ops for hybrid models: Gated DeltaNet (SiLU/sigmoid gates), Kimi Delta Attention, Mamba-2 chunked prefill and state, causal conv, and speculative state slots |
| `mhc/` | 4-stream manifold Hyper-Connections (mHC) kernels: Sinkhorn mixing, fused `down_proj` + residual merge, and single-dispatch `mhc_mega_op` |
| `ple/` | Per-Layer Embedding (PLE) gather from an INT2-b32 or BFP4 table with n-gram hashing, fused PLE gate/dilated-conv ring decode, and token-ring advance |
| `strata/` | Zero-semaphore Strata MoE decode/prefill, 4-stream Sinkhorn mHC, FPU KDA recurrence, dual-NOC reduce-add-RMSNorm, MLA prep, routers, and 160-dim PLE gather |
| [`flung/`](flung/README.md) | FLUNG-8B semi-autoregressive kernels: persistent KV tail writer, FP32-dest SwiGLU split, and 6-way `ROW_MAJOR` modulation LUT unpacker |
| `common/` | Kernel source loader, device/compute helpers (`kernels/dense_ops.h`, `kernels/split.h`), and test runner |
| `examples/`, `scripts/` | Per-package examples, `setup_ttsim.sh`, and `run_checks.sh` |
| [`hub/`](hub/README.md) | 13 Hugging Face Kernel Hub (`kernel-builder`) packages (`dense-reader`, `fast-linear`, `fast-rmsnorm`, `gated-group-rmsnorm`, `lm-head-topk`, `moe`, `gated-delta`, `attention-prep-grouped`, `mhc`, `ple`, `strata-moe`, `sinkhorn-mhc`, `gdn-gates-sfpu`), published as `Xylolabs/<project>-Tenstorrent-Tensix` |

## Usage

[Dense TP4 decode](docs/dense-tp4.md) covers the packed projection output and the four-partial residual and RMSNorm APIs.

These kernels expect Blackhole's L1 data cache off, which is TT-NN's default, so leave the `TT_METAL_ENABLE_L1_DATA_CACHE_*` environment variables unset.

```python
import sys; sys.path.insert(0, "path/to/tensix-kernels")
import torch, ttnn
from dense_reader import linear

device = ttnn.open_device(device_id=0)
w, _ = linear.native_weight(device, torch.randn(4096, 2048) * 0.02, ttnn.bfloat8_b)
x = ttnn.from_torch(torch.randn(1, 1, 1, 2048, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
y = linear.matmul(x, w, None)  # [1, 1, 1, 4096] bf16
```

## Tests

Run individual package tests directly (`python -s <package>/tests/test_*.py`), or run the full suites:

```sh
pytest -s .                  # package suites and host guard tests
scripts/run_checks.sh        # package suites plus seven examples (RUNNING.md)
gated_delta/run_tests.sh     # gated_delta checks and four examples (gated_delta/README.md)
```

## License

Apache License, Version 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
