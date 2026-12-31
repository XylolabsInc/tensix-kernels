---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# attention-prep-grouped-Tenstorrent-Tensix

Decode attention head preparation, RoPE, paged KV cache update, gated output join, and paged GQA decode SDPA with
optional attention sinks for Tenstorrent Tensix devices, from the `attention` package of
[tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- `head_dim` a multiple of 32.

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
from kernels import get_kernel

attn = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = attn.open_device(0)
q_list = attn.attention_prep_grouped(
    qkv, cos, sin, heads=64, kv_heads=8, head_dim=64, caches=kv_caches, pos=pos, page_table=page_table
)
y = attn.gated_join_grouped(o_list, heads=64, head_dim=64)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `attention_prep(src, cos=None, sin=None, q_weight=None, k_weight=None, *, heads, kv_heads, head_dim, ...)` | ttnn bf16 TILE tensors | `(q, k, v[, gate])` | Single-dispatch head split, optional Q/K RMSNorm, RoPE and KV cache write |
| `gated_join(o, gate=None, *, heads, head_dim, ...)` | ttnn bf16 TILE tensors | `y [1, 1, T, H * D]` | Join head outputs with optional sigmoid gate |
| `attention_prep_grouped(src, cos=None, sin=None, *, heads, kv_heads, head_dim, caches, pos, page_table, ...)` | ttnn bf16 TILE tensors and per-group paged caches | list of per-group `q` tensors | Single-launch multi-group Q/K/V prep and paged KV update |
| `gated_join_grouped(o_list, *, heads, head_dim, ...)` | list of G per-group SDPA outputs | `y [1, 1, 1, H * D]` | Join G per-group decode SDPA outputs in one launch |
| `attn_prep_kv(q_src, qw, kw, cos, sin, cache_k, cache_v, pos, page_table, ...)` | ttnn bf16 TILE tensors and BFP8 paged KV caches | `(q[, gate])` | Fused Q/K prep with direct DRAM Q output and BFP8 paged KV write |
| `pack_sinks(device, sinks_1d, kv_heads)` | 1-D float tensor of attention sinks | `[1, G, 32, 32]` fp32 TILE | Pack per-head attention sinks for `paged_sdpa_sink_decode` |
| `paged_sdpa_sink_decode(q, k_cache, v_cache, cur_pos, page_table, *, heads, kv_heads, head_dim, scale, sinks=None, sliding_window=0, splits=1, ...)` | `q`, paged KV caches, position, page table, optional sinks | `o [1, 1, 1, H * D]` bf16 TILE | Single-dispatch paged GQA decode SDPA with optional sinks and sliding window |

## Supported dtypes

- Q/K/V projections, RMSNorm weights, RoPE tables and outputs: bf16 TILE.
- Paged KV caches: bf16 or bfloat8_b TILE.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
