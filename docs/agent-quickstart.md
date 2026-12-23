<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up tensix-kernels with a coding agent

```sh
claude "Set up https://github.com/XylolabsInc/tensix-kernels by following its docs/agent-quickstart.md"
```

Start it in an empty folder. Codex and other coding agents take the same text.

## For the agent

- Ask the user before you use sudo, install or load a driver, open a card or import `ttnn`.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Run the host-only tests and do not import `ttnn` yet. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  65 passed
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Explain which kernel to use for a BFP4 decode matmul and write a minimal example."
- "Run the test suite for one package on ttsim."

The host tests need no card. Everything that imports `ttnn` opens a chip or the simulator, one process per chip.

## Steps

The kernels need TT-NN `ttnn==0.83.0` (tt-metal v0.83.0), SFPI 7.96.0 and, without a card, ttsim v1.16.0. Prerequisites:

```sh
uname -sm                     # Linux x86_64 (ttnn 0.83.0 ships no other wheels)
ldd --version | head -1       # glibc 2.34 or newer
uv --version                  # uv 0.9.8 (tested); the host-only steps need it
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
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu ./scripts/install.sh --ttsim    # .ttsim/: venv, ttnn 0.83.0, torch 2.15.0 (CPU), ttsim v1.16.0, SFPI 7.96.0, env.sh
source .ttsim/env.sh
python -s dense_reader/tests/test_dense_reader.py
```

`--ttsim` builds its venv with `python3.12 -m venv`; if a uv-managed CPython 3.12 comes first on `PATH`, give `PYTHON=/usr/bin/python3.12`. One process holds device 0 at a time; check for other holders with `tt-smi` before running on a card. The full suites are under [Tests](../README.md#tests), and the rules for changing a kernel are in [AGENTS.md](../AGENTS.md).

Common failures:

- `ImportError: libatomic.so.1` from `import ttnn`, or `libmpc.so.3: cannot open shared object file` when a kernel compiles → `sudo apt install libatomic1 libmpc3` (Debian and Ubuntu).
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
