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

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tensix-kernels for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names: run the host-only tests. Note: do not import ttnn yet.
4. Run the smoke test. It should end with:
   65 passed
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Explain which kernel to use for a BFP4 decode matmul and write a minimal example."
- "Run the test suite for one package on ttsim."

The host tests need no card. Everything that imports ttnn opens a chip or the simulator, one process per chip, so the agent asks first. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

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

## Quickstart (for agents)

The kernels need TT-NN `ttnn==0.83.0` (tt-metal v0.83.0), SFPI 7.96.0 and, without a card, ttsim v1.16.0. Prerequisites:

```sh
uname -sm                     # Linux x86_64 (ttnn 0.83.0 ships no other wheels)
ldd --version | head -1       # glibc 2.34 or newer
uv --version                  # uv 0.9.8 (tested); without uv, scripts/install.sh uses python3.12 -m venv
python3.12 --version          # Python 3.12.x
df -Pk . | awk 'NR==2 {print ($4 >= 8388608) ? "disk-ok" : "need 8 GiB"}'   # disk-ok
cat /sys/module/tenstorrent/version                           # needs the device: TT-KMD version, e.g. 2.12.0
cat '/sys/class/tenstorrent/tenstorrent!0/tt_fw_bundle_ver'   # needs the device: firmware bundle, e.g. 19.15.0.0
```

Install a host-only environment from the v0.2.0 tag. It has no ttnn and opens no device:

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/tensix-kernels.git && cd tensix-kernels
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python pytest==9.2.0 numpy==2.5.5
```

Smoke test without a device: the host guard tests import every package against a stand-in ttnn (`conftest.py`) and check the argument and cache guards that run before any device call.

```sh
.venv/bin/python -m pytest -q -p no:cacheprovider --host-only tests/test_host_guards.py 2>&1 | tail -n 1 | sed 's/ in .*//'
# expected: 65 passed
```

Needs the device (or ttsim). These steps install and import ttnn:

```sh
./scripts/install.sh            # .venv: Python 3.12, torch 2.15.0 (CPU), ttnn 0.83.0, pytest, SFPI 7.96.0
source .venv/bin/activate
python -c "import importlib.metadata as m; print(m.version('ttnn'))"   # 0.83.0
python -s dense_reader/tests/test_dense_reader.py
```

Without a card, use Blackhole ttsim:

```sh
./scripts/install.sh --ttsim    # .ttsim/: venv, ttnn 0.83.0, torch 2.15.0, ttsim v1.16.0, SFPI 7.96.0, env.sh
source .ttsim/env.sh
python -s dense_reader/tests/test_dense_reader.py
```

`--ttsim` builds its venv with `python3.12 -m venv`; if a uv-managed CPython 3.12 comes first on `PATH`, give `PYTHON=/usr/bin/python3.12`. One process holds device 0 at a time; check for other holders with `tt-smi` before running on a card. The full suites are under [Tests](#tests), and the rules for changing a kernel are in [AGENTS.md](AGENTS.md).

Common failures:

- `AttributeError: module 'torch._C' has no attribute '_dlpack_exchange_api'` → another torch is on `LD_LIBRARY_PATH` or `PYTHONPATH`; `unset LD_LIBRARY_PATH PYTHONPATH`.
- `OSError: [Errno 39] Directory not empty: '.../bfp8_cache.old'` → `TMPDIR` is on NFS; point it at a local disk.
- `install.sh: ttnn 0.83.0 ships wheels for Linux x86_64 only.` → install on a Linux x86_64 host.
- `Missing python3.12 (or install uv).` → install uv or Python 3.12.
- `run_checks.sh: failed: ...` → rerun each named check alone (`python -s <package>/tests/test_<name>.py`) for its full output.

Outputs:

- `.venv/`: the environment from `scripts/install.sh`, with SFPI in `.venv/lib/python3.12/site-packages/ttnn/runtime/sfpi/`.
- `.ttsim/`: `venv/`, `sim/` (`libttsim_bh.so`, `soc_descriptor.yaml`), `env.sh`, and tt-metal's and TT-NN's caches (`cache/`) and temporary files (`tmp/`).
- `generated/` in the working directory: tt-metal's logs (`WORKDIR=...` moves them for `run_checks.sh`).
- `gated_delta/logs/`: the output of each `gated_delta/run_tests.sh` run.

### Slow start (for humans)

tensix-kernels holds device kernels for LLM inference on Tenstorrent chips: decode matmuls, top-k heads, MoE, attention prep and linear attention. Python launches them through `ttnn.generic_op`, and tt-metal compiles each one at its first call, so nothing is built ahead of time.

1. `scripts/install.sh` builds `.venv` with ttnn 0.83.0, a CPU build of torch 2.15.0, pytest, and SFPI 7.96.0 (the kernel compiler, which the ttnn wheel leaves out).
2. With no card, `scripts/install.sh --ttsim` puts Tenstorrent's simulator and an `env.sh` to source in `.ttsim/`.
3. Each package's test compares its kernels against float64 references or bit for bit; `scripts/run_checks.sh` runs them all.

[RUNNING.md](RUNNING.md) gives each step by hand, and each package's README gives its API, formats and test.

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
