---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# gated-delta-Tenstorrent-Tensix

Linear-attention and SSM kernels for Tenstorrent Tensix devices: chunked prefill (`gated_delta_rule`), multi-row
recurrent verify (`gated_delta_verify`), single-row decode (`gated_delta_decode`), causal depthwise convolution
(`gated_conv_step`, `prefill_conv`, `prefill_gates`), speculative state slot commit (`commit`), `mamba2_scan`, and `Mamba2Mixer`,
from the `gated_delta` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

These files are tensix-kernels 0.6.0 (commit c0f16939), for TT-NN 0.85.0.

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 8.6.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- Head dims and channel counts multiples of 32; value heads a multiple of key heads.

## Usage

```
pip install kernels ttnn==0.85.0
```

```python
from kernels import get_kernel

gdn = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = gdn.open_device(0)
out, final_state = gdn.gated_delta_rule(q, k, v, g, beta, num_heads=4, num_v_heads=8)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `gated_delta_rule(q, k, v, g, beta, initial_state=None, *, num_heads, num_v_heads, ...)` | ttnn TILE tensors | `(out, final_state)` | Chunked prefill for gated delta rule |
| `gated_delta_verify(x, a, b, state, slots, *, num_heads, num_v_heads, ...)` | ttnn TILE tensors | `out` (updates `state` and `slots` in place) | Multi-row recurrent step (1 to 32 rows) for GDN, KDA or Mamba-2 |
| `gated_delta_decode(x, a, b, state, *, num_heads, num_v_heads, ...)` | ttnn TILE tensors | `out` (updates `state` in place) | Single-row recurrent decode step |
| `gated_conv_step(x, state, taps, bias=None, *, channels, ...)` | ttnn TILE tensors | `out` (updates `state` in place) | Causal kernel-size-4 conv1d step |
| `prefill_conv(x, state, taps, *, channels, q_dim, k_dim, ...)` | ttnn TILE tensors | `out` | Prompt causal conv1d |
| `prefill_gates(x, *, a_col, b_col, HV, dt_bias, A_neg)` | ttnn TILE tensors | `(g, beta)` | Prompt gate preparation |
| `commit(pairs, ncores=None)` | list of `(src, dst)` ttnn tensors | None | Copy accepted state slots into live states |
| `Mamba2Mixer(device, w, ...)` | device, weight dict | `Mamba2Mixer` | Full Mamba-2 mixer module |
| `mamba2_scan(x, B, C, dt, initial_state=None, ...)` | Interleaved TILE tensors | `(out, final_state)` | Chunked Mamba-2 prefill scan |
| `reference(q, k, v, g, beta, ...)` | torch tensors | `(out, final_state)` float64 | Float64 host recurrent reference |

## Supported dtypes

- Activations and convolution state: bf16.
- Recurrent state: float32 (bf16 also accepted for gated delta rule and Mamba-2).

## License

Apache License 2.0, with tt-metal and flash-linear-attention attributions in `NOTICE.txt`.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.
