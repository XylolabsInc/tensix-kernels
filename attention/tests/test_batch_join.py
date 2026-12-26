# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

import pytest
import torch

ttnn = pytest.importorskip("ttnn")
from attention.batch_prep import batch_attention_join, batch_join_fits  # noqa: E402
from attention.tests import test_batch_prep as prep_test  # noqa: E402

blackhole = prep_test.blackhole


def source(users, padded_heads, dim, step):
    rng = torch.Generator().manual_seed(users + dim + 43 * step)
    # Finite, distinct BF16 word patterns, including negative zero.
    raw = torch.randint(0, 0x7F80, (1, users, padded_heads, dim), generator=rng, dtype=torch.int16)
    raw[:, ::2] ^= -32768
    raw[:, :, 0, 0] = -32768
    return ttnn.from_torch(raw.view(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def check(result, host, users, heads, dim):
    expected = torch.zeros((1, 1, 32, heads * dim), dtype=torch.int16)
    expected[:, :, :users] = prep_test.words(host)[:, :, :heads].reshape(1, 1, users, heads * dim)
    assert tuple(result.shape) == (1, 1, users, heads * dim)
    assert result.memory_config() == ttnn.L1_MEMORY_CONFIG
    actual = prep_test.words(ttnn.reshape(result, result.padded_shape))
    assert torch.equal(actual, expected)
    print(f"B{users} H{heads} D{dim} join: 0 / {actual.numel():,} words differ")


@pytest.mark.parametrize("users", range(2, 33))
def test_join_words(blackhole, users):
    heads, dim = 3, 64
    host = source(users, 32, dim, 0)
    x = ttnn.to_device(host, blackhole, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert batch_join_fits(x)
    result = batch_attention_join(x, heads=heads)
    check(result, host, users, heads, dim)


@pytest.mark.parametrize(("shape", "transpose"), [([16, 32], False), ([32, 16], False), ([32, 32], True)])
def test_join_refuses_nonstandard_tiles(blackhole, shape, transpose):
    host = torch.zeros((1, 2, 32, 64), dtype=torch.bfloat16)
    x = ttnn.from_torch(
        host, tile=ttnn.Tile(shape, transpose), layout=ttnn.TILE_LAYOUT,
        device=blackhole, memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    with pytest.raises(ValueError, match="32x32 tiles"):
        batch_attention_join(x, heads=32)


@pytest.mark.parametrize(("users", "heads", "dim"), [(8, 32, 128), (16, 40, 192), (32, 64, 256)])
def test_join_replay(blackhole, users, heads, dim):
    padded_heads = -(-heads // 32) * 32
    host = source(users, padded_heads, dim, 0)
    x = ttnn.to_device(host, blackhole, memory_config=ttnn.L1_MEMORY_CONFIG)
    warmup = batch_attention_join(x, heads=heads)
    check(warmup, host, users, heads, dim)
    ttnn.deallocate(warmup)
    trace = ttnn.begin_trace_capture(blackhole, cq_id=0)
    result = batch_attention_join(x, heads=heads)
    ttnn.end_trace_capture(blackhole, trace, cq_id=0)
    try:
        for step in (1, 2):
            host = source(users, padded_heads, dim, step)
            ttnn.copy_host_to_device_tensor(host, x)
            ttnn.execute_trace(blackhole, trace, cq_id=0, blocking=True)
            check(result, host, users, heads, dim)
    finally:
        ttnn.release_trace(blackhole, trace)
