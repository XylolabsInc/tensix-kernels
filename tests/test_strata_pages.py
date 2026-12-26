# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The pages in which Strata experts go to the chips: the same bytes per DRAM bank, and never a page on which TT-Metal
0.83.0 loses the end of its command queue. Host only."""

import importlib
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

LIMIT, FETCH, PIECE, HEAD = 130880, 131072, 4096, 48


@pytest.fixture
def strata_moe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    monkeypatch.delitem(sys.modules, "strata.strata_moe", raising=False)
    yield importlib.import_module("strata.strata_moe")
    sys.modules.pop("strata.strata_moe", None)


def parts(page, left):
    """Do host and chip part when `left` bytes remain in the queue and one row of `page` bytes is written?
    Host: write_sharded_buffer_to_core in impl/buffers/dispatch.cpp. Chip: read_from_pcie in cq_prefetch.cpp."""
    pieces = -(-page // PIECE) if page > LIMIT else 1
    done = 0
    while done < pieces:
        size = PIECE if pieces > 1 else page
        fits = (min(left, FETCH) - HEAD) // size
        host_jumps = fits <= 0
        if host_jumps:
            fits = (FETCH - HEAD) // size
        rest = pieces - done
        take = 1 if rest == 1 else min(rest - 1, fits)
        data = page - done * PIECE if rest == 1 else take * PIECE
        command = (HEAD + data + 63) // 64 * 64
        if host_jumps != (command > left):
            return True
        if host_jumps:
            return False
        left -= command
        done += take
    return False


def ends_that_part(page):
    return sum(parts(page, left) for left in range(64, page + 8192, 64))


def test_the_queue_model_finds_the_known_case():
    assert ends_that_part(246976) == 45  # 1,280 to 4,096 bytes left
    assert ends_that_part(61 * PIECE) == 0  # no short last piece
    assert ends_that_part(127680) == ends_that_part(16384) == 0  # one piece


@pytest.mark.parametrize("width", [246976, 249664, 181248, 235520, 136128, 127680, 33088, 32768, 10880, 64])
def test_pages_keep_the_bytes_and_the_queue(strata_moe, width):
    chips, rows, banks = 2, 16, 4
    arr = np.random.default_rng(width).integers(0, 256, (chips, rows, banks * width), dtype=np.uint8)
    out, n, page = strata_moe.bank_pages(arr, rows, width, banks)
    assert out.shape == (chips, n, banks * page) and page % 64 == 0 and page <= 32768
    assert ends_that_part(page) == 0
    for b in range(banks):
        want = arr[:, :, b * width : (b + 1) * width].reshape(chips, -1)
        got = out[:, :, b * page : (b + 1) * page].reshape(chips, -1)
        assert np.array_equal(got[:, : want.shape[1]], want) and not got[:, want.shape[1] :].any()
    one, *_ = strata_moe.bank_pages(arr[0], rows, width, banks)
    assert np.array_equal(one, out[0])
