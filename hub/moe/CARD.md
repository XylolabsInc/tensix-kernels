---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# moe

A mixture-of-experts layer on Tenstorrent Tensix devices that reads only the chosen experts' weights from DRAM. The
experts are packed once per layer as BFP4_b tiles. Each call routes the rows on the device and runs the chosen
experts' gate, up and down projections for one row, for up to 32 rows, or for a longer chunk in which each chosen
expert is read once; the expert ids are never read back to the host. It is the `moe` package of
[tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

Its Python code runs on the host and launches the device kernels through `ttnn.generic_op`; tt-metal's JIT compiles
them at their first call. The Kernel Hub has no Tensix backend, so the kernel is built as the `torch-cpu` variant.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, torch, and `pip install ttnn==0.81.1` (which brings numpy).
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0, Tenstorrent's simulator.
- SFPI 7.89.0 in ttnn's `runtime` directory, which the wheel does not include; the repository's
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) gives the steps.

## Use

```python
from kernels import get_kernel

moe = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu")
device = moe.open_device(0)
experts = moe.pack(device, gate_up, down)      # gate_up [E, H, 2I] as [up | gate], down [E, I, H]
y = moe.moe(x, experts, router_logits, k=4)    # x [R, H], router_logits [R, E] -> y [R, H] bf16
```

`backend="cpu"` selects the `torch-cpu` variant when torch is a CUDA or ROCm build.

## API

| Function | What |
|---|---|
| `open_device(device_id=0)`, `close_device(device)` | a Tensix device through ttnn |
| `pack(device, gate_up, down, *, gu_bias=None)` | one layer's experts on the device; values already on the BFP4_b grid are held exactly |
| `moe(x, experts, logits, k, *, act="silu", fidelity="hifi2", kind="softmax", bias=None, scale=1.0, norm=True, groups=None)` | y [R, H] for x [R, H] and the router's logits [R, E], routed as `route` routes; `act` "silu" (SwiGLU), "gelu_tanh" (GeGLU) or "swiglu_oai" (gpt-oss's clamped SwiGLU) |
| `route(logits, k, *, device=None, kind="softmax", bias=None, scale=1.0, norm=True, groups=None)` | the device's routing, ids [R, k] and weights [R, k]. `kind` "softmax": the top k by logit, the weights the softmax over the k. "sigmoid": the top k by sigmoid(logit) + `bias` [E], the weights the picks' sigmoids over their sum (not divided with `norm=False`). `groups=(n_group, topk_group)`: DeepSeek-V3's group-limited routing. `scale` multiplies every weight. The lower id first among equal keys |
| `reference(x, gate_up, down, ids, weights, *, act="silu", gu_bias=None)` | the float64 reference of `moe` for given routing |
| `route_reference(logits, k, *, kind="softmax", bias=None, scale=1.0, norm=True, groups=None)` | the float64 reference of `route` |
| `bfp4_round(w)` | w's values on the BFP4_b grid, as the packed weights hold them |
| `deallocate(experts)` | frees the packed experts' device tensors |

x and logits are torch tensors, or ttnn tensors (x bf16 TILE [1, 1, R, H], logits float32 TILE [1, 1, R, E]) used as
they are, which give a ttnn result.

## Limits

- k at most 16; E (the router's logit columns) a multiple of 32; H and I multiples of 32; at most 16 DRAM banks hold
  the experts.
- Weights in BFP4_b only; bf16 activations and outputs, fp32 accumulation.
- The kernels use tt-metal v0.81's compute API and a few tt-metal internals listed in the repository's AGENTS.md.

## Tests

`tests/test_moe.py` loads the kernel with `get_kernel` on 32 experts (H 1024, I 512, top 4) on the BFP4_b grid and
compares y with the float64 reference of the device's own routing: relative Frobenius error below 1 % and PCC above
0.9999 at HiFi4, below 1.6 % at HiFi2, for 1, 5, 32 and 64 rows; the grouped ops against the rows ops within 0.1 %;
and the routing against its float64 reference.

```
LOCAL_KERNELS=Xylolabs/moe=build pytest -s tests
```

## License

Apache License 2.0. Some files follow the structure of tt-metal files; `NOTICE.txt` in the kernel's directory names
them and keeps tt-metal's attribution, and the repository's ORIGINS.md lists where every file comes from.
