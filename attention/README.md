<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# attention

Single-dispatch decode attention-prep and output-gate kernels in `prep.py` (`kernels/`), launched via `ttnn.generic_op`:

- `attention_prep`: transforms 1-to-4 token `q/k/v` (and optional gate) projections into TT-NN decode SDPA / KV-cache layout, fusing per-head RMSNorm (`q`, `k`, optional `v`), rotate-half RoPE (full or partial), gate splitting, and optional inline bf16 KV-cache update.
- `gated_join`: packs decode SDPA per-head outputs back into one row per token and applies an optional vector or per-head sigmoid output gate.
- `batch_attention_prep` in `batch_prep.py` prepares Q and writes K and V into disjoint paged KV caches for 1 to 32 users on one Blackhole chip.
- `batch_attention_join` in the same module copies paged SDPA output into the rows for the output projection.
- `mla_decode.prepare` and `mla_decode.expand_value` in `mla_decode.py` run the latent attention of GLM-4.7-Flash for one token on one or two chips, before and after TT-NN's flash MLA.

## API

```python
q, k, v, gate = attention_prep(
    src, cos=None, sin=None, q_weight=None, k_weight=None, *,
    heads, kv_heads, head_dim, rotary_dim=None, gate="none",
    q_norm=True, k_norm=True, v_norm=False, kv_from_k=False,
    eps=1e-6, memory_config=ttnn.L1_MEMORY_CONFIG, cache=None,
    heads_per_core=32, col_split=1, gate_cores=None,
)
y = gated_join(
    o, gate=None, *, heads, head_dim,
    gate_mode="vector", gate_offset=0,
    memory_config=ttnn.L1_MEMORY_CONFIG, cores=None,
)
```

Full tensor shapes, gate column layouts (`none`/`interleaved`/`blocked`), `cache=` dict options, work-split knobs, fp32 numerics, and limits live in [docs/attention.md](../docs/attention.md).

The batched launcher takes BF16 tiled QKV `[1, 1, B, (H+2G)D]` and cos/sin `[1, 1, B, D]`, native BF16 norm weights, BF16 caches `[pages, G, 32, D]` and INT32 positions and page-table rows. Each user must own disjoint physical pages. The returned Q is height-sharded in L1 with one shard per user. An unsupported shape or layout returns `None` before any cache write.

`batch_attention_join(a, heads=H)` takes interleaved BF16 `[1, B, H, D]` in L1 with standard 32×32 tiles. It returns interleaved L1 `[1, 1, B, H*D]` and zeros the physical rows above the batch size. It supports 2 to 32 users, 1 to 64 query heads, and head dimensions 64, 128, 192, and 256.

## Test

```sh
python -s attention/tests/test_attention.py          # or: pytest -s attention/tests
python -s examples/attention_example.py
```

`pytest -s attention/tests/test_batch_prep.py` compares the batched kernel with TT-NN's separate ops, including fast-dispatch trace replay.
`pytest -s attention/tests/test_batch_join.py` checks the BF16 words and padding of the projection input before and after trace replay.
