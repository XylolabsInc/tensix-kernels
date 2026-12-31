---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# ple-Tenstorrent-Tensix

Per-Layer Embedding (PLE) decode kernels for Tenstorrent Tensix devices: symmetric INT2-b32 packing and gather with
n-gram hashing (`PleTable`, `ple_gather_int2`), fused PLE gate and dilated-conv ring decode (`ple_gate_fused`,
`ple_conv_ring_add_fused`), and device-side token-ring advance (`history`, `advance`), from the `ple` package of
[tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
import torch
from kernels import get_kernel

ple = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
packed, scales = ple.pack_ple_int2_b32_sym(torch.randn(128, 256, dtype=torch.bfloat16))
pages = ple.pack_ple_int2_pages(packed, scales)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `pack_ple_int2_b32_sym(w_bf16)` | bf16 `[rows, dim]` | `(packed_i32, scales_bf16)` | Quantize PLE table rows to symmetric INT2-b32 |
| `dequant_ple_int2_b32_sym(packed_i32, scales_bf16)` | packed words, scales | bf16 `[rows, dim]` | Host reference dequantization of INT2-b32 PLE rows |
| `pack_ple_int2_pages(packed_i32, scales_bf16)` | packed words, scales | uint8 pages | Arrange INT2-b32 words and scales into DRAM pages |
| `ngram_row_ids(token_ids, multipliers, vocab_sizes, offsets, *, eos_token_id, ...)` | token ids and hash params | int64 row ids | Compute hashed n-gram row ids |
| `PleTable(device, dram_pages, total_rows, ...)` | device, DRAM pages | `PleTable` | Device-backed INT2-b32 embedding table |
| `ple_gather_int2(table, ids_or_tok, *, seq_len=1, hash_mode=False, to_tile=True, out_buf=None)` | `PleTable`, ids/tokens | ttnn bf16 tensor | Gather and dequantize INT2-b32 rows on the device |
| `ple_gate_fused(key_flat, hyper, gamma_key, gamma_query, *, eps=1e-6, out_mem=None)` | ttnn bf16 TILE tensors | sigmoid gate tensor | Fused PLE key/query RMSNorm and sigmoid gate |
| `ple_conv_ring_add_fused(hyper, val_row, sig_g, gamma_conv, conv_taps, conv_ring, *, eps=1e-6, out_mem=None)` | ttnn bf16 TILE tensors | updated stream tensor | Fused PLE dilated-conv ring update and residual add |
| `history(device, rows)`, `advance(pos, pos_u, tok, hist, limit, *, pick=None)` | device, ring buffers | token ring / None | Device-side token history ring allocation and advance |

## Supported dtypes

- Stored PLE table: symmetric 2-bit integers per 32-element block with bf16 scales.
- Gathered embeddings, activations and gates: bf16.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
