<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Set up tensix-kernels with a coding agent

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tensix-kernels for me.
1. Read its README.md, AGENTS.md and docs/agent-quickstart.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow the steps in docs/agent-quickstart.md with the release they name: run the host-only tests. Note: do not import ttnn yet.
4. Run the smoke test. It should end with:
   65 passed
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Explain which kernel to use for a BFP4 decode matmul and write a minimal example."
- "Run the test suite for one package on ttsim."

The host tests need no card. Everything that imports ttnn opens a chip or the simulator, one process per chip, so the agent asks first. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](../AGENTS.md) has the rules for working on the code.

## Steps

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
