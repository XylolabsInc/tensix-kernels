<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup-dark.svg">
  <img src="https://raw.githubusercontent.com/XylolabsInc/tensix-bfp-gptq/main/assets/xylolabs-lockup.svg" alt="Xylolabs" height="40">
</picture>

# tensix-kernels

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![ttnn](https://img.shields.io/badge/ttnn-0.81.1-5B2C83)](https://github.com/tenstorrent/tt-metal/releases/tag/v0.81.1)
[![ttsim](https://img.shields.io/badge/checks%20run%20on-ttsim-5B2C83)](https://github.com/tenstorrent/ttsim)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-models-FFD21E)](https://huggingface.co/Xylolabs)

</div>

Device kernels for LLM inference on Tenstorrent Tensix devices, launched from Python through `ttnn.generic_op` on stock
tt-metal and ttnn. tt-metal's JIT compiles them at the first call; nothing in tt-metal is rebuilt or patched.

tensix-kernels is developed from Tenstorrent's open software stack only ([DEVELOPMENT.md](DEVELOPMENT.md)).
[ORIGINS.md](ORIGINS.md) lists where every file comes from and how the files were compared with tt-metal and other
code bases.

| Package | What |
|---|---|
| [`dense_reader/`](dense_reader/README.md) | A matmul for decode with `bfloat8_b`, `bfloat4_b` or `bfloat16` weights and fused output stages (per-column scales, SwiGLU / GeGLU, a residual add, fp32 output), top-k records, and block lists (one call over several weights) |
| [`lm_head_topk/`](lm_head_topk/README.md) | An LM head that returns token ids: top-k candidates over vocabulary blocks, then an exact bf16 rescore and pick on the host or on the device, and a records-only pick for draft heads |
| [`moe/`](moe/README.md) | A mixture-of-experts layer that reads only the chosen experts: routing on the device (softmax or sigmoid, top-k), gate/up and down for one token and for up to 32 rows, the grouped-expert layer for longer chunks (each chosen expert read once a chunk), `bfloat4_b` expert packing |
| [`int4/`](int4/README.md) | An int4-weight matmul for one token with a scale per 32 inputs, and the dequantize to `bfloat8_b` for many rows |
| [`ternary_matmul/`](ternary_matmul/README.md) | A ternary-weight matmul (BFP2_b tiles) with group scales and an optional fused block Hadamard rotation, for one token and for many rows |
| [`attention/`](attention/README.md) | An attention layer's decode-step head preparation in one dispatch (per-head q / k / v RMSNorm, rotate-half RoPE over a full or partial width, the output gate's split, an optional bf16 KV-cache write) and the gated head join after the decode SDPA, for 1 to 4 token rows |
| [`prefill_glu/`](prefill_glu/README.md) | A GLU MLP's gate and up projections for prompt rows in one 2-D multicast matmul program per column block, with the activation (SwiGLU or GeGLU) and the product fused, written into the joined product's columns; an exact mode equal to the stock TT-NN chain, a float32 mode and a raw check mode |
| [`gated_delta/`](gated_delta/README.md) | The linear-attention layers of hybrid models: the gated delta rule (Gated DeltaNet), Kimi Delta Attention and the Mamba-2 state update, as a chunked prefill, a recurrent step of 1 to 32 rows a call with state slots for speculative verify, the causal conv with its rolling state, and a whole Mamba-2 mixer |
| `common/` | Shared pieces: the kernel source loader, device helpers, compute helpers (`kernels/dense_ops.h`, `kernels/split.h`) and the test runner |
| `examples/` | One runnable example per package outside `gated_delta/` (which has its own): build inputs, call the public API, compare with torch |
| `scripts/` | `setup_ttsim.sh` (the install for running on ttsim) and `run_checks.sh` (the package suites and seven examples); see [RUNNING.md](RUNNING.md) |

## Requirements

- Python 3.10 or 3.12 with `torch`, and `pip install ttnn==0.81.1` (ttnn 0.81.1 ships wheels for Linux x86_64 with
  glibc 2.34 or later). The compute kernels use the compute API of tt-metal v0.81 (`compute_kernel_hw_startup`,
  `matmul_block_init`), which older releases name differently.
- A Tenstorrent card, or [ttsim](https://github.com/tenstorrent/ttsim), Tenstorrent's simulator (v1.16.0).
- SFPI 7.89.0, the version tt-metal v0.81.1 uses. The wheel does not include it and `python -m ttnn.download_sfpi`
  does not work in 0.81.1, so unpack it into ttnn's `runtime` directory by hand:

```
curl -LO https://github.com/tenstorrent/ttsim/releases/download/v1.16.0/libttsim_bh.so
curl -L -o soc_descriptor.yaml https://raw.githubusercontent.com/tenstorrent/tt-metal/v0.81.1/tt_metal/soc_descriptors/blackhole_140_arch.yaml
export TT_METAL_SIMULATOR=$PWD/libttsim_bh.so TT_METAL_SLOW_DISPATCH_MODE=1
curl -LO https://github.com/tenstorrent/sfpi/releases/download/7.89.0/sfpi_7.89.0_x86_64_debian.txz
tar -xJf sfpi_7.89.0_x86_64_debian.txz -C "$(python -c 'import os, ttnn; print(os.path.dirname(ttnn.__file__))')/runtime"
```

`soc_descriptor.yaml` must sit beside the simulator library for tt-metal older than v0.83.

[RUNNING.md](RUNNING.md) gives this setup step by step (`scripts/setup_ttsim.sh`) and runs the package suites and
seven examples (`scripts/run_checks.sh`). The steps were run from scratch with ttsim v1.16.0, Python 3.12.3, ttnn 0.81.1
and torch 2.15.0 from PyPI. No check has run on a card. The kernels also use a few tt-metal internals
beyond the documented kernel API, which work on tt-metal v0.81.x and are listed in [AGENTS.md](AGENTS.md).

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

Each package has a correctness test against torch (`<package>/tests/`). They run as plain scripts or under pytest
(the root `conftest.py` opens one device for the session):

```
python -s dense_reader/tests/test_dense_reader.py
python -s lm_head_topk/tests/test_lm_head.py
python -s moe/tests/test_moe.py
python -s moe/tests/test_moe_grouped.py
python -s int4/tests/test_int4.py
python -s ternary_matmul/tests/test_ternary.py
python -s attention/tests/test_attention.py
python -s prefill_glu/tests/test_glu_matmul.py
pytest -s .                       # the package suites, the origin tests and the host guard tests
scripts/run_checks.sh             # the package suites, then seven examples (RUNNING.md)
gated_delta/run_tests.sh          # gated_delta's checks and its four examples (gated_delta/README.md)
```

## License

Apache License, Version 2.0 ([LICENSE](LICENSE)). Parts follow the structure of tt-metal files, credited in
[NOTICE](NOTICE); [ORIGINS.md](ORIGINS.md) lists each file's origin, and
[gated_delta/ORIGINS.md](gated_delta/ORIGINS.md) details the origins of its kernels and modules.
