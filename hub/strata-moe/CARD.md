---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# strata-moe

Zero-semaphore mixed-precision Strata MoE decode and batched prefill kernels for Tenstorrent Tensix devices:
FWHT-128 transforms (`fwht128`, `fwht128_sxd`), Strata v1.2 format packing (`BFP4_R`, `S1.5`, `S2_K`, `S3_K`),
EP1/EP2/EP4 decode with optional fused shared-expert paths (`gate_up`, `down`, `moe_layer`, `moe_layer_ep`),
batched prefill (`bucket_local_experts`, `moe_prefill_bfp4_ep`, `moe_prefill_mckp_ep`), mesh reduction and
RMSNorm helpers (`reduce_add_mesh`, `reduce_add_rmsnorm_mesh`, `reduce4`, `reduce_add_rmsnorm_v2`),
clamped SwiGLU and gated residual add (`clamped_swiglu`, `gated_add`), and group-limited routing
(`sigmoid_group_router_fused`, `sigmoid_group_router_batched`, `sigmoid_group_router_from_logits`), from the
`strata` package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 7.96.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.
- Hidden dimension `H` and intermediate dimension `I` multiples of 128.

## Usage

```
pip install kernels ttnn==0.83.0
```

```python
from kernels import get_kernel

strata_moe = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = strata_moe.open_device(0)
y = strata_moe.moe_layer_ep(x, ids_u16, w_bf16, packed_layer, k=8)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `fwht128_cpu(x)`, `quantize_to_strata_codes(...)`, `dequantize_strata_codes(...)`, `strata_moe_layer_ref(...)` | host torch tensors | host torch tensors | CPU Strata v1.2 transform, quantization, and reference MoE |
| `pack_layer(...)`, `pack_layer_from_bfp4_store(...)`, `pack_layer_from_mixed_store(...)` | device and expert weights/stores | packed layer dict | Pack Strata mixed-precision or BFP4_R weights into DRAM banks |
| `fwht128(x, ...)`, `fwht128_sxd(x, ...)`, `fwht128_matrix(device)` | ttnn TILE tensors | ttnn TILE tensors | On-device 128-point Walsh-Hadamard transform |
| `gate_up(...)`, `down(...)`, `moe_layer(...)`, `moe_layer_ep(...)`, `moe_layer_ep2(...)` | activation, router ids/weights, packed layer | ttnn bf16 TILE | Zero-semaphore mixed-precision MoE decode (EP1/EP2/EP4) |
| `bucket_local_experts(...)`, `moe_prefill_bfp4_ep(...)`, `moe_prefill_mckp_ep(...)` | batched prefill activations and packed layer | ttnn bf16 TILE | Batched expert-grouped MoE prefill reusing decode DRAM weights |
| `sigmoid_group_router_fused(...)`, `sigmoid_group_router_batched(...)`, `sigmoid_group_router_from_logits(...)` | FP32 logits and choice bias | `(ids_u16, w_bf16)` | Group-limited top-k sigmoid router on device |
| `reduce_add_mesh(...)`, `reduce_add_rmsnorm_mesh(...)`, `reduce4(...)`, `reduce_add_rmsnorm_v2(...)` | mesh tensors, optional residual and norm weight | ttnn bf16 TILE | Fused multi-chip reduction, residual add, and dual-NOC RMSNorm |
| `clamped_swiglu(...)`, `gated_add(...)` | gate/up or routed/shared tensors | ttnn bf16 TILE | Fused SFPU clamped SwiGLU and gated shared-expert residual add |

## Supported dtypes

- Expert weights: `BFP4_R`, `S1.5` (ternary), `S2_K`, and `S3_K` mixed per expert/projection with compact `G=64` scales.
- Activations and output: bf16; internal accumulations in fp32.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.
