---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# lm-head-topk-Tenstorrent-Tensix

An LM head for Tenstorrent Tensix devices that returns token ids instead of logits, from the `lm_head_topk` and
`dense_reader` packages of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels). Includes both chunked
vocabulary-block search (`prepare_head`) and single-dispatch subblock-major TRID-ring search (`prepare_fast_head`) for
`bfloat4_b`, `bfloat8_b` and `bfloat16` weights.

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- 1 to 16 rows a call; dim a multiple of 32.

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
from kernels import get_kernel

lm_head_topk = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = lm_head_topk.open_device(0)
head = lm_head_topk.prepare_fast_head(device, lm_head_weight, fmt="bfloat8_b", device_pick=True)  # [vocab, dim]
tokens = lm_head_topk.lm_head(hidden, head)                                                      # [rows] int64
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `prepare_head(device, weight, *, fmt="bfloat4_b", chunks=16, k=8, rescore=True, top=16, logits="bf16", device_pick=False, valid=None, token_map=None)` | weight: float [vocab, dim], vocab / chunks a multiple of 32; fmt `bfloat4_b`, `bfloat8_b` or `bfloat16` | `LMHead` | Put the head on the device in vocabulary blocks |
| `prepare_fast_head(device, weight, *, fmt="bfloat4_b", k=8, top=16, logits="bf16", device_pick=True, rescore=True, fidelity=None, sbw=4, cpb=2, kw=8, ring=3, cache_path=None)` | weight: float [vocab, dim]; fmt `bfloat4_b`, `bfloat8_b` or `bfloat16`; fidelity `lofi`, `hifi2`, `hifi3` or `hifi4` | `FastLMHead` | Pack the head in subblock-major DRAM layout for single-dispatch top-k |
| `lm_head(x, head, *, rows=None)` | x: float [rows, dim] or [dim], or ttnn bf16 TILE [1, 1, >= rows, dim] | int64 [rows] | Each row's token id |
| `candidates(x, head, *, rows=None)` | as `lm_head` | float32 values and int64 ids [rows, c] | The device's candidates before the rescore |
| `pick_token(exact, ids, vocab)` | exact: float [rows, c]; ids: int64 [rows, c]; vocab: int | int64 [rows] | Lowest token id among the largest logits |
| `reference(x, weight, *, logits="bf16")` | x: float [rows, dim]; weight: float [vocab, dim] | int64 [rows] | The tokens of a bf16 head on the host |
| `LMHead.deallocate()` | none | None | Free the head's device tensors |

## Supported dtypes

- Head: `bfloat4_b`, `bfloat8_b` or `bfloat16`, rescored in bf16 or float32.
- Hidden states: bf16.
- Token ids: int64.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
