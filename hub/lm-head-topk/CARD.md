---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# lm-head-topk

An LM head for Tenstorrent Tensix devices that returns token ids instead of logits, from the `lm_head_topk` and
`dense_reader` packages of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 7.89.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- 1 to 16 rows a call; dim a multiple of 32.

## Usage

```
pip install kernels ttnn==0.81.1
```

```python
from kernels import get_kernel

lm_head_topk = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu")
device = lm_head_topk.open_device(0)
head = lm_head_topk.prepare_head(device, lm_head_weight, fmt="bfloat4_b", device_pick=True)  # [vocab, dim]
tokens = lm_head_topk.lm_head(hidden, head)                                                 # [rows] int64
```

## Supported dtypes

- Head: `bfloat4_b`, `bfloat8_b` or `bfloat16`, rescored in bf16 or float32.
- Hidden states: bf16.
- Token ids: int64.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.
