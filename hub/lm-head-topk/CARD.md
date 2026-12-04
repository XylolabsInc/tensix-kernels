---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# lm-head-topk

An LM head on Tenstorrent Tensix devices that returns token ids instead of logits. The head [vocab, dim] is cut into
vocabulary blocks, each a dense-reader matmul with `bfloat4_b`, `bfloat8_b` or `bfloat16` weights in DRAM that keeps
a top-k of every row and writes no logits. The candidates are rescored exactly from the bf16 head rows and the best is
picked, on the host or on the device: the largest logit, the lowest token id on ties, a NaN counting as the largest.
It is the `lm_head_topk` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels), with the
`dense_reader` package it runs on.

Its Python code runs on the host and launches the device kernels through `ttnn.generic_op`; tt-metal's JIT compiles
them at their first call. The Kernel Hub has no Tensix backend, so the kernel is built as the `torch-cpu` variant.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, torch, and `pip install ttnn==0.81.1`.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0, Tenstorrent's simulator.
- SFPI 7.89.0 in ttnn's `runtime` directory, which the wheel does not include; the repository's
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) gives the steps.

## Use

```python
from kernels import get_kernel

lm_head_topk = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu")
device = lm_head_topk.open_device(0)
head = lm_head_topk.prepare_head(device, lm_head_weight, fmt="bfloat4_b", device_pick=True)  # [vocab, dim]
tokens = lm_head_topk.lm_head(hidden, head)                                                 # [rows] int64
```

`backend="cpu"` selects the `torch-cpu` variant when torch is a CUDA or ROCm build.

## API

| Function | What |
|---|---|
| `open_device(device_id=0)`, `close_device(device)` | a Tensix device through ttnn |
| `prepare_head(device, weight, *, fmt="bfloat4_b", chunks=16, k=8, rescore=True, top=16, logits="bf16", device_pick=False, valid=None, token_map=None)` | the head [vocab, dim] as an `LMHead` on the device. `chunks`: vocabulary blocks, vocab / chunks a multiple of 32. `k`: candidates per core and block. `top`: candidates rescored, at most 32 with `device_pick`. `logits`: the rescore's logits, "bf16" (rounded) or "float32". `valid`: a padded head's real vocabulary; pad rows are never candidates. `rescore=False, device_pick=True`: each row's best candidate by the device's own logit, mapped through `token_map` (row i of the head is token `token_map[i]`), for a draft head |
| `lm_head(x, head, *, rows=None)` | token ids [rows] for x [rows, dim], 1 to 16 rows |
| `candidates(x, head, *, rows=None)` | the device's candidates before the rescore: values and token ids [rows, c] |
| `pick_token(exact, ids, vocab)` | the pick rule on the host |
| `reference(x, weight, *, logits="bf16")` | the tokens of a bf16 head on the host |
| `LMHead.deallocate()` | frees the head's device tensors |

x is a torch tensor, or a ttnn bf16 TILE tensor [1, 1, >= rows, dim] used as it is.

## Limits

- Up to 16 rows a call; dim a multiple of 32.
- The device sums in another order than torch, so a near tie in the last bits of the float32 sums can give another
  token than a host rescore.
- The kernels use tt-metal v0.81's compute API and a few tt-metal internals listed in the repository's AGENTS.md.

## Tests

`tests/test_lm_head_topk.py` loads the kernel with `get_kernel` on a random bf16 head [8192, 1024] in four `bfloat4_b`
blocks. Every check is exact: the host rescore and the device pick against a bf16 host head and against each other,
also on a head whose rows repeat in pairs, and the records-only pick with a token map against the host's argmax over
the same candidates.

```
LOCAL_KERNELS=Xylolabs/lm-head-topk=build pytest -s tests
```

## License

Apache License 2.0. Some files follow the structure of tt-metal files; `NOTICE.txt` in the kernel's directory names
them and keeps tt-metal's attribution, and the repository's ORIGINS.md lists where every file comes from.
