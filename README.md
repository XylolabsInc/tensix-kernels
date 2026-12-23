<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-kernels</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/language-C%2B%2B-007ec6" alt="Language C++">
  <a href="https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb"><img src="https://img.shields.io/badge/Hugging%20Face-collection-ffbf00" alt="Hugging Face collection"></a>
  <a href="RUNNING.md"><img src="https://img.shields.io/badge/docs-read-007ec6" alt="Documentation"></a>
</p>

These kernels run LLM operations on Tenstorrent chips through `ttnn.generic_op`. With a [device or ttsim set up](RUNNING.md), run the dense-reader kernel tests.

```sh
python -s dense_reader/tests/test_dense_reader.py
```

Using these kernels, packed BFP4 Qwen3-4B decoded [113.82 tokens/s](https://github.com/XylolabsInc/npu-benchmarks/blob/main/docs/tenstorrent-blackhole.md) on one Blackhole chip in traced batch-1 decode at an empty context, with MTP off.

[Hugging Face collection](https://huggingface.co/collections/Xylolabs/tenstorrent-tensix-bfp4-bfp8-6b043e4d8a67f2e9f58155cb) · [Xylolabs](https://xylolabs.com)

## Packages

| Package | Contents |
|---|---|
| [`dense_reader/`](dense_reader/README.md) | BFP4/BFP8/BF16 decode matmul with fused output stages (column scales, SwiGLU/GeGLU, residual add, FP32 output), top-k records (optional SWAR pre-filter), and block lists |
| [`lm_head_topk/`](lm_head_topk/README.md) | Top-k vocabulary search (or single-dispatch BFP4 `FastDeviceHead`), exact BF16 rescore on host or device, and draft-head record picks |
| [`moe/`](moe/README.md) | Sparse MoE layer: on-device softmax/sigmoid routing (plus Split-K router), 1-to-32 row and chunked grouped-expert execution, and BFP4/shared-expert packing |
| [`int4/`](int4/README.md) | Single-token INT4 matmul (group-32 scales) and multi-row dequantize to `bfloat8_b` |
| [`ternary_matmul/`](ternary_matmul/README.md) | Ternary `bfloat2_b` matmul with group scales and optional fused block Hadamard rotation |
| [`attention/`](attention/README.md) | Single-dispatch decode head prep (`attention_prep`, `gated_join`, fused `attn_prep_kv` with direct DRAM Q and BFP8 paged KV update) for 1 to 4 rows |
| [`prefill_glu/`](prefill_glu/README.md) | Fused 2D multicast gate/up GLU prefill matmul (SwiGLU/GeGLU) with exact, FP32, and raw check modes |
| [`gated_delta/`](gated_delta/README.md) | Linear-attention ops for hybrid models: Gated DeltaNet (SiLU/sigmoid gates), Kimi Delta Attention, Mamba-2 state/mixer, causal conv, and speculative state slots |
| `mhc/` | 4-stream manifold Hyper-Connections (mHC) kernels: Sinkhorn mixing, fused `down_proj` + residual merge, and single-dispatch `mhc_mega_op` |
| `ple/` | Per-Layer Embedding (PLE) INT2-b32 gather with n-gram hashing, fused PLE gate/dilated-conv ring decode, and token-ring advance |
| `strata/` | Zero-semaphore Strata MoE decode/prefill, 4-stream Sinkhorn mHC, FPU KDA recurrence, dual-NOC reduce-add-RMSNorm, MLA prep, routers, and 160-dim PLE gather |
| [`flung/`](flung/README.md) | FLUNG-8B semi-autoregressive kernels: persistent KV tail writer, FP32-dest SwiGLU split, and 6-way `ROW_MAJOR` modulation LUT unpacker |
| `common/` | Kernel source loader, device/compute helpers (`kernels/dense_ops.h`, `kernels/split.h`), and test runner |
| `examples/`, `scripts/` | Per-package examples, `setup_ttsim.sh`, and `run_checks.sh` |
| [`hub/`](hub/README.md) | 13 Hugging Face Kernel Hub (`kernel-builder`) packages (`dense-reader`, `fast-linear`, `fast-rmsnorm`, `gated-group-rmsnorm`, `lm-head-topk`, `moe`, `gated-delta`, `attention-prep-grouped`, `mhc`, `ple`, `strata-moe`, `sinkhorn-mhc`, `gdn-gates-sfpu`), published as `Xylolabs/<project>-Tenstorrent-Tensix` |

## Quickstart

tensix-kernels holds device kernels for LLM inference on Tenstorrent chips: decode matmuls, top-k heads, MoE, attention prep and linear attention. Python launches them through `ttnn.generic_op`, and tt-metal compiles each one at its first call, so nothing is built ahead of time.

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/tensix-kernels.git
cd tensix-kernels
```

1. `scripts/install.sh` builds `.venv` with ttnn 0.83.0, a CPU build of torch 2.15.0, pytest, and SFPI 7.96.0 (the kernel compiler, which the ttnn wheel leaves out). Activate it with `source .venv/bin/activate`.
2. With no card, `scripts/install.sh --ttsim` puts Tenstorrent's simulator and an `env.sh` to source in `.ttsim/`.
3. Each package's test compares its kernels against float64 references or bit for bit; `scripts/run_checks.sh` runs them all.

[RUNNING.md](RUNNING.md) gives each step by hand, and each package's README gives its API, formats and test.

[docs/agent-quickstart.md](docs/agent-quickstart.md) has a prompt for coding agents, the host checks and the common failures.

## Usage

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
