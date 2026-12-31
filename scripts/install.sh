#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# Set up a Python 3.12 environment with torch, ttnn 0.85.0, pytest, SFPI 8.6.0, and optional Blackhole ttsim.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "$0")/.." && pwd)
VENV="${VENV:-$HERE/.venv}"
TTSIM=0
TTSIM_DIR="${TTSIM_DIR:-$HERE/.ttsim}"
SFPI_VERSION=8.6.0
SFPI_SHA256=f5aa33087bab1d27005f15f41b3e3e135ad7d56a17b1f2d2459eff6338d63ec1

usage() {
    cat <<EOF
Usage: install.sh [--venv DIR] [--ttsim] [--ttsim-dir DIR]

Options:
  --venv DIR       Python 3.12 virtual environment for hardware hosts (default: ./.venv)
  --ttsim          Delegate to scripts/setup_ttsim.sh to also install Blackhole ttsim + env.sh
  --ttsim-dir DIR  Output directory when --ttsim is set (default: ./.ttsim)
  -h, --help       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv) VENV="${2:?Missing venv directory}"; shift 2 ;;
        --ttsim) TTSIM=1; shift ;;
        --ttsim-dir) TTSIM_DIR="${2:?Missing ttsim directory}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ "$(uname -s)-$(uname -m)" != "Linux-x86_64" ]]; then
    echo "install.sh: ttnn 0.85.0 ships wheels for Linux x86_64 only." >&2
    exit 1
fi

if [[ $TTSIM -eq 1 ]]; then
    bash "$HERE/scripts/setup_ttsim.sh" "$TTSIM_DIR"
    "$TTSIM_DIR/venv/bin/python" -m pip install --quiet pytest
    echo "Activate with: source \"$TTSIM_DIR/env.sh\""
    exit 0
fi

if command -v uv >/dev/null 2>&1; then
    [[ -x "$VENV/bin/python" ]] || uv venv --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python "$VENV/bin/python" ttnn==0.85.0 pytest
else
    command -v python3.12 >/dev/null 2>&1 || { echo "Missing python3.12 (or install uv)." >&2; exit 1; }
    [[ -x "$VENV/bin/python" ]] || python3.12 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --quiet torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
    "$VENV/bin/python" -m pip install --quiet ttnn==0.85.0 pytest
fi

TTNN=$("$VENV/bin/python" -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("ttnn").origin))')
RT="$TTNN/runtime"
if ! grep -Fxq "Version: $SFPI_VERSION" "$RT/sfpi/README.md" 2>/dev/null; then
    SV="$TTNN/tt_metal/sfpi-version"
    sfpi_ver=$(sed -n "s/^sfpi_version='\\([^']*\\)'\$/\\1/p" "$SV")
    sfpi_hash=$(sed -n "s/^sfpi_x86_64_debian_txz_hash='\\([0-9a-f]*\\)'\$/\\1/p" "$SV")
    [[ "$sfpi_ver" == "$SFPI_VERSION" ]] || { echo "Unexpected SFPI version in wheel: ${sfpi_ver:-?}" >&2; exit 1; }
    [[ "$sfpi_hash" == "$SFPI_SHA256" ]] || { echo "Unexpected SFPI hash in wheel." >&2; exit 1; }
    TMP_DL=$(mktemp -d "${TMPDIR:-/tmp}/tensix-kernels-sfpi.XXXXXX")
    trap 'rm -rf "$TMP_DL"' EXIT
    TXZ="sfpi_${SFPI_VERSION}_x86_64_debian.txz"
    curl -fsSL -o "$TMP_DL/$TXZ" "https://github.com/tenstorrent/sfpi/releases/download/$SFPI_VERSION/$TXZ"
    echo "$SFPI_SHA256  $TMP_DL/$TXZ" | sha256sum -c --quiet
    mkdir -p "$RT"
    rm -rf "${RT:?}/sfpi"  # an older compiler must not stay mixed in
    tar -xJf "$TMP_DL/$TXZ" -C "$RT"
fi

echo "Environment ready: source \"$VENV/bin/activate\""
