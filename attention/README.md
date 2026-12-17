<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# attention

Single-dispatch decode attention-prep and output-gate kernels in `prep.py` (`kernels/`), launched via `ttnn.generic_op`:

- `attention_prep`: transforms 1-to-4 token `q/k/v` (and optional gate) projections into TT-NN decode SDPA / KV-cache layout, fusing per-head RMSNorm (`q`, `k`, optional `v`), rotate-half RoPE (full or partial), gate splitting, and optional inline bf16 KV-cache update.
- `gated_join`: packs decode SDPA per-head outputs back into one row per token and applies an optional vector or per-head sigmoid output gate.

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

## Test

```sh
python -s attention/tests/test_attention.py          # or: pytest -s attention/tests
python -s examples/attention_example.py
```

Trace capture requires fast dispatch (not supported on `ttsim`).
