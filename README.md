<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup-dark.svg">
    <img src="https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/main/assets/xylolabs-lockup.svg" alt="Xylolabs" width="360">
  </picture>
</p>

<h1 align="center">tensix-kernels</h1>

<p align="center"><b>Decode, MoE and attention kernels for Tenstorrent chips on stock ttnn</b></p>

<p align="center">
  <img alt="Decode matmul: BFP4 / BFP8 / BF16" src="https://img.shields.io/badge/decode%20matmul-BFP4%20%2F%20BFP8%20%2F%20BF16-41B9B9">
  <img alt="MoE: supported" src="https://img.shields.io/badge/MoE-supported-41B9B9">
  <img alt="Linear attention: supported" src="https://img.shields.io/badge/linear%20attention-supported-41B9B9">
  <img alt="ttsim: supported" src="https://img.shields.io/badge/ttsim-supported-41B9B9">
  <img alt="Kernel Hub: 13 projects" src="https://img.shields.io/badge/Kernel%20Hub-13%20projects-41B9B9">
  <br>
  <img alt="Tenstorrent Tensix" src="https://img.shields.io/badge/Tenstorrent-Tensix-6C3BAA">
  <img alt="Python 3.10 / 3.12" src="https://img.shields.io/badge/Python-3.10%20%2F%203.12-3776AB?logo=python&amp;logoColor=white">
  <img alt="C++ device kernels" src="https://img.shields.io/badge/C%2B%2B-device%20kernels-00599C?logo=cplusplus&amp;logoColor=white">
  <img alt="ttnn 0.83.0" src="https://img.shields.io/badge/ttnn-0.83.0-6C3BAA">
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-555555">
</p>

[Hugging Face](https://huggingface.co/Xylolabs)

Device kernels for LLM inference on Tenstorrent Tensix devices, launched from Python through `ttnn.generic_op` on stock
tt-metal and ttnn.

| Package | Contents |
|---|---|
| [`dense_reader/`](dense_reader/README.md) | A matmul for decode with `bfloat8_b`, `bfloat4_b` or `bfloat16` weights and fused output stages (per-column scales, SwiGLU / GeGLU, a residual add, fp32 output), top-k records (with an optional NaN-safe 32-bit SWAR row pre-filter), and block lists (one call over several weights) |
| [`lm_head_topk/`](lm_head_topk/README.md) | An LM head that returns token ids: top-k candidates over vocabulary blocks (or single-dispatch subblock-major BFP4 `FastDeviceHead`), then an exact bf16 rescore and pick on the host or on the device, and a records-only pick for draft heads |
| [`moe/`](moe/README.md) | A mixture-of-experts layer that reads only the chosen experts: routing on the device (softmax or sigmoid, top-k, and a fused Split-K router), gate/up and down for one token (`moe8` and TRID-ring `moe_fast`) and for up to 32 rows, the grouped-expert layer for longer chunks (each chosen expert read once a chunk), `bfloat4_b` expert packing and shared-expert slot packing |
| [`int4/`](int4/README.md) | An int4-weight matmul for one token with a scale per 32 inputs, and the dequantize to `bfloat8_b` for many rows |
| [`ternary_matmul/`](ternary_matmul/README.md) | A ternary-weight matmul (BFP2_b tiles) with group scales and an optional fused block Hadamard rotation, for one token and for many rows |
| [`attention/`](attention/README.md) | An attention layer's decode-step head preparation in one dispatch (`attention_prep`, `gated_join`, and fused `attn_prep_kv` with direct DRAM Q output and direct BFP8 paged KV cache update) for 1 to 4 token rows |
| [`prefill_glu/`](prefill_glu/README.md) | A GLU MLP's gate and up projections for prompt rows in one 2-D multicast matmul program per column block, with the activation (SwiGLU or GeGLU) and the product fused, written into the joined product's columns; an exact mode equal to the stock TT-NN chain, a float32 mode and a raw check mode |
| [`gated_delta/`](gated_delta/README.md) | The linear-attention layers of hybrid models: the gated delta rule (Gated DeltaNet, with SiLU or sigmoid output gates and optional `-Os` cold helper compilation), Kimi Delta Attention and the Mamba-2 state update, as a chunked prefill, a recurrent step of 1 to 32 rows a call with state slots for speculative verify, the causal conv with its rolling state, and a whole Mamba-2 mixer |
| `mhc/` | 4-stream manifold Hyper-Connections (mHC) fused kernels: Sinkhorn-projected stream mixing (`mhc_pre`, `mhc_inject_pre`), fused `down_proj` + stream residual merge (`mhc_down_up`, `mhc_down_mid`, `mhc_up_combine`), and single-dispatch `mhc_mega_op` with compact gamma, live-face reads, dual-NOC all-reduce, and optional fused MoE routing |
| `ple/` | Per-Layer Embedding (PLE) kernels: symmetric INT2-b32 gather with n-gram hashing, fused PLE gate and dilated-conv ring decode (`ple_gate_fused`, `ple_conv_ring_add_fused`), and device-side token-ring advance (`tok_advance_ring`) |
| `strata/` | Zero-semaphore Strata mixed-precision MoE decode (with fused shared experts and `gu_ps` splitting) and batched prefill (`strata_format`, `strata_moe`, `strata_moe_prefill`, `fwht128`), 4-stream Sinkhorn-Knopp mHC (`bh_sinkhorn_mhc`, `bh_sinkhorn_fpu_*`, `mhc_rms_flat`, `mhc_proj_sinkhorn`, `mhc_collapse`, `mhc_inject`, `mhc_inject_reduce4`), hardware-FPU 1-pass and 2-pass KDA recurrence (`bh_kda_fast`), dual-NOC reduce-add-RMSNorm (`bh_rar_v2_*`, `bh_reduce_add_rmsnorm_*`), MLA prep/pack, clamped SwiGLU, gated residual add, shard argmax (`local_max16`), SFPU/BRISC GDN gates, group/softmax top-k routers (`bh_group_router`, `bh_fast_aux`), and 160-dim INT4/INT2 PLE gather (`ple_gather_160`) |
| [`flung/`](flung/README.md) | FLUNG-8B semi-autoregressive denoising kernels: persistent KV tail writer (`flung_kv_write`), FP32-dest fused SwiGLU split (`flung_swiglu_split`), and 6-way direct `ROW_MAJOR` modulation LUT unpacker (`flung_mod_split6`) |
| `common/` | The kernel source loader, device helpers, compute helpers (`kernels/dense_ops.h`, `kernels/split.h`) and the test runner |
| `examples/` | One example per package outside `gated_delta/` (which has its own) |
| `scripts/` | `setup_ttsim.sh` (the install for running on ttsim) and `run_checks.sh` (the package suites and seven examples) |
| [`hub/`](hub/README.md) | Hugging Face Kernel Hub projects (kernel-builder) for `dense-reader`, `fast-linear`, `fast-rmsnorm`, `gated-group-rmsnorm`, `lm-head-topk`, `moe`, `gated-delta`, `attention-prep-grouped`, `mhc`, `ple`, `strata-moe`, `sinkhorn-mhc` and `gdn-gates-sfpu` |

## Requirements

- Python 3.10 or 3.12 with `torch`, and `pip install ttnn==0.83.0` (wheels for Linux x86_64 with glibc 2.34 or later).
- A Tenstorrent card, or [ttsim](https://github.com/tenstorrent/ttsim), Tenstorrent's simulator (v1.16.0).
- SFPI 7.96.0 in ttnn's `runtime` directory (below); the ttnn wheel does not include it.
- tt-metal v0.83.x. The kernels use its compute API and a few internals that [AGENTS.md](AGENTS.md) lists.

## Setup

```
# ttsim, in place of a card
curl -LO https://github.com/tenstorrent/ttsim/releases/download/v1.16.0/libttsim_bh.so
curl -L -o soc_descriptor.yaml https://raw.githubusercontent.com/tenstorrent/tt-metal/v0.83.0/tt_metal/soc_descriptors/blackhole_140_arch.yaml
export TT_METAL_SIMULATOR=$PWD/libttsim_bh.so TT_METAL_SLOW_DISPATCH_MODE=1
# SFPI, into ttnn's runtime directory
curl -LO https://github.com/tenstorrent/sfpi/releases/download/7.96.0/sfpi_7.96.0_x86_64_debian.txz
echo 'e66f4452a3cb50ed1477e690e5af1e2dbdc06894c2472e11dc91c8038a9d1d9e  sfpi_7.96.0_x86_64_debian.txz' | sha256sum -c -
tar -xJf sfpi_7.96.0_x86_64_debian.txz -C "$(python -c 'import os, ttnn; print(os.path.dirname(ttnn.__file__))')/runtime"
```

For tt-metal older than v0.83, `soc_descriptor.yaml` must sit beside the simulator library.

[RUNNING.md](RUNNING.md) gives the same setup as a script (`scripts/setup_ttsim.sh`).

## Use

```python
import sys; sys.path.insert(0, "path/to/tensix-kernels")
import torch, ttnn
from dense_reader import linear

device = ttnn.open_device(device_id=0)
w, _ = linear.native_weight(device, torch.randn(4096, 2048) * 0.02, ttnn.bfloat8_b)   # [out, in] -> [1, 1, in, out]
x = ttnn.from_torch(torch.randn(1, 1, 1, 2048, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device)
y = linear.matmul(x, w, None)                                                     # [1, 1, 1, 4096] bf16
```

## Tests

Each package's tests (`<package>/tests/`) run as plain scripts or under pytest:

```
python -s dense_reader/tests/test_dense_reader.py
python -s lm_head_topk/tests/test_lm_head.py
python -s lm_head_topk/tests/test_fast_head.py
python -s moe/tests/test_moe.py
python -s moe/tests/test_moe_fast.py
python -s moe/tests/test_moe_grouped.py
python -s moe/tests/test_router_fused.py
python -s int4/tests/test_int4.py
python -s ternary_matmul/tests/test_ternary.py
python -s attention/tests/test_attention.py
python -s attention/tests/test_prep_kv.py
python -s prefill_glu/tests/test_glu_matmul.py
python -s mhc/tests/test_mhc.py
python -s mhc/tests/test_mhc_mega.py
python -s ple/tests/test_ple.py
python -s flung/tests/test_flung.py
pytest -s .                       # the package suites, the origin tests and the host guard tests
scripts/run_checks.sh             # the package suites, then seven examples (RUNNING.md)
gated_delta/run_tests.sh          # gated_delta's checks and its four examples (gated_delta/README.md)
```

## License

Apache License, Version 2.0 ([LICENSE](LICENSE)). Files that follow tt-metal files are credited in [NOTICE](NOTICE)
and [ORIGINS.md](ORIGINS.md).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
