# Running the checks

The setup and checks below run on ttsim, Tenstorrent's simulator, on Linux x86_64.

## Versions

| Step | Version |
|---|---|
| Python venv | Python 3.12.3 (`python3 -m venv`) |
| `ttnn` | 0.85.0, the PyPI wheel |
| `torch` | 2.16.0, the PyPI wheel |
| Simulator | ttsim v1.16.0 (`libttsim_bh.so` from tenstorrent/ttsim's GitHub release) |
| Soc descriptor | tt-metal v0.85.0's `tt_metal/soc_descriptors/blackhole_140_arch.yaml`, beside the simulator library |
| SFPI | 8.6.0 (`sfpi_8.6.0_x86_64_debian.txz` from tenstorrent/sfpi's GitHub release) |

## 1. Install

```
scripts/setup_ttsim.sh DIR        # PYTHON=python3.12 and TTSIM_VERSION=v1.16.0 by default
```

`PYTHON` must be a Python 3.12 whose `venv` module works (on Debian and Ubuntu, the `python3.12-venv` package). A
uv-managed CPython 3.12 first on `PATH` fails in `ensurepip`; then give `PYTHON=/usr/bin/python3.12`.

`DIR` gets a venv with `ttnn==0.85.0` and `torch==2.16.0` from PyPI, ttsim and the soc descriptor in `DIR/sim`, SFPI
8.6.0 unpacked into the venv's `ttnn/runtime`, and `DIR/env.sh`. By hand:

```
python3.12 -m venv DIR/venv
DIR/venv/bin/python -m pip install ttnn==0.85.0 torch==2.16.0
mkdir -p DIR/sim
curl -L -o DIR/sim/libttsim_bh.so https://github.com/tenstorrent/ttsim/releases/download/v1.16.0/libttsim_bh.so
curl -L -o DIR/sim/soc_descriptor.yaml https://raw.githubusercontent.com/tenstorrent/tt-metal/v0.85.0/tt_metal/soc_descriptors/blackhole_140_arch.yaml
curl -L -o DIR/sim/sfpi_8.6.0_x86_64_debian.txz https://github.com/tenstorrent/sfpi/releases/download/8.6.0/sfpi_8.6.0_x86_64_debian.txz
echo 'f5aa33087bab1d27005f15f41b3e3e135ad7d56a17b1f2d2459eff6338d63ec1  DIR/sim/sfpi_8.6.0_x86_64_debian.txz' | sha256sum -c -
mkdir -p DIR/venv/lib/python3.12/site-packages/ttnn/runtime
tar -xJf DIR/sim/sfpi_8.6.0_x86_64_debian.txz -C DIR/venv/lib/python3.12/site-packages/ttnn/runtime
```

For ttsim, `soc_descriptor.yaml` must sit beside the simulator library.

## 2. Environment

```
. DIR/env.sh
```

It puts the venv first on `PATH` and sets `TT_METAL_SIMULATOR`, `TT_METAL_SLOW_DISPATCH_MODE=1`, `TT_METAL_CACHE` and
`TTNN_CONFIG_OVERRIDES` (caches and temporary directories inside `DIR`). Unset `PYTHONPATH`, `PYTHONHOME` and
`LD_LIBRARY_PATH` if they point at another Python or torch installation. For a manual install, put `DIR/venv/bin`
first on `PATH`, set `TT_METAL_SIMULATOR` to the absolute path of `DIR/sim/libttsim_bh.so`, and set
`TT_METAL_SLOW_DISPATCH_MODE=1`; the script writes `DIR/env.sh`, but the manual install does not.

## 3. Checks

```
scripts/run_checks.sh             # or: scripts/run_checks.sh DIR/env.sh
```

It runs each package's test, then each example, on device 0, and ends with `run_checks.sh: all passed` or the list
of what failed (exit 1). tt-metal writes its logs under `generated/` in the current directory; `WORKDIR=...` runs the
processes elsewhere. `RUN="..."` puts a command in front of each process. Each test also runs on its own
(`python -s <package>/tests/test_<name>.py [test names]`) and under pytest: `python -m pip install pytest`, then
`pytest -s -p no:cacheprovider <path to the tree>`.

| Check | What it compares |
|---|---|
| `dense_reader/tests/test_dense_reader.py` | the matmul against float64 references (three weight formats, scales, prefill, GLU, residual, fp32 output, fewer banks), and bit for bit across configurations (split loaders, block lists, top-k records) |
| `lm_head_topk/tests/test_lm_head.py` | the top-k records and the host and device picks, token for token |
| `moe/tests/test_moe.py` | route, gate_up and down (one row and R rows) against float64 references at HiFi4 and HiFi2, and bit for bit across loaders, cores per bank, split shares and the pack cache |
| `moe/tests/test_moe_grouped.py` | the grouped-expert layer on six model-shaped cases: each step against its reference (the route bit for bit with `route` per tile, the plan, the gather and the combine exactly), y against float64 at HiFi4 and HiFi2 and against the R-row ops, and bit for bit across its options and a row permutation |
| `int4/tests/test_int4.py` | the int4 matmul at HiFi4 and HiFi2 and the dequantize against torch, and one loader against two |
| `ternary_matmul/tests/test_ternary.py` | the ternary kernels and the Hadamard at HiFi4 and HiFi2 against torch, and bit for bit across weight formats, loaders and output layouts |
| `prefill_glu/tests/test_glu_matmul.py` | the fused GLU projections on ten cases, each with `bfloat4_b` and `bfloat8_b` weights, interleaved and width-sharded, at LoFi and HiFi4: raw g and u word for word against `ttnn.linear`, exact h word for word against the stock chain, the float32 mode and the tanh GELU against float64, the columns outside the written range unchanged |
| `attention/tests/test_attention.py` | the head preparation and the gated join on ten public models' head shapes at 1, 2 and 4 token rows against float64 references, and bit for bit for copies, padding rows, work splits, T rows against one-row calls, repeated calls, DRAM against L1 sources, the two gate layouts and the KV-cache write |
| `examples/dense_reader_example.py` | one token through a `bfloat8_b` matmul against torch |
| `examples/lm_head_topk_example.py` | token ids from a `bfloat4_b` device head with the device pick against a bf16 head in torch |
| `examples/moe_example.py` | route, gate_up and down for one token of a 32-expert top-4 layer against a float64 reference |
| `examples/int4_example.py` | one token through the int4 matmul against torch |
| `examples/ternary_matmul_example.py` | one token through the ternary matmul against torch |
| `examples/prefill_glu_example.py` | a SwiGLU block's gate and up projections for 128 prompt rows (`bfloat8_b`, exact mode) against the stock chain word for word and against float64 |
| `examples/attention_example.py` | one Qwen3.5-shaped gated attention decode step (the prep with the cache write, TT-NN's decode SDPA, the join) against float64 |

## gated_delta

`gated_delta/` has its own runner, `gated_delta/run_tests.sh`: every check in `gated_delta/tests/`, then its four
examples, with each run's output kept in `gated_delta/logs/`.

```
export TT_METAL_SIMULATOR=/path/to/libttsim_bh.so TT_METAL_SLOW_DISPATCH_MODE=1
export TT_METAL_MODELS=/path/to/tt-metal       # optional: adds check_pconv and check_pgates
gated_delta/run_tests.sh                       # or gated_delta/run_tests.sh /path/to/python
```

The examples also run on their own (from `gated_delta/`): `python examples/gated_deltanet.py` (a prompt through the
scan, then decode steps), `python examples/verify.py` (4 rows in one verify call, the state slots and a 2-row
rollback through `gdn_commit`), `python examples/conv.py` (an 8-token chunk, then one-token steps) and
`python examples/mamba2_mixer.py` (a 16-token prompt and 2 decode steps).

It ends with `run_tests: 15 passed, 0 failed, 0 skipped` (with `TT_METAL_MODELS` set).
