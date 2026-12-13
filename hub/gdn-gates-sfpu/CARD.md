---
library_name: kernels
license: apache-2.0
tags:
- kernels
- tenstorrent
- tensix
---

# gdn-gates-sfpu

Zero-semaphore auxiliary fused kernels for linear-attention, KDA, MLA, MoE routing, multi-chip reduction, and
160-dim per-layer embeddings on Tenstorrent Tensix devices: SFPU and BRISC GDN gates (`gdn_gates_fused_sfpu`,
`gdn_gates_fused`), hardware-FPU 1-pass and 2-pass KDA recurrence (`kda_step_1pass`, `kda_step_fused`,
`kda_fscale_concat`), MLA Q/KV prep and packing (`mla_prep_pack`, `glm53_mla_norms`, `pack_rows_mla`), dual-NOC
reduce-add-RMSNorm (`reduce4`, `reduce_add_rmsnorm`, `reduce_add_rmsnorm_v2`), clamped SwiGLU, gated residual
add, per-chip vocabulary argmax (`local_max16`), softmax top-k routing (`softmax_topk_router`), and 160-dim
INT4/INT2 PLE table packing and gather (`pack_ple_pages_160`, `pack_meta_host`, `PleTable160`), from the `strata`
package of [tensix-kernels](https://github.com/XylolabsInc/tensix-kernels).

## Requirements

- Linux x86_64, Python 3.10 or 3.12, and torch.
- A Tenstorrent Blackhole card, or the Blackhole library (`libttsim_bh.so`) of
  [ttsim](https://github.com/tenstorrent/ttsim) v1.16.0.
- SFPI 7.96.0 in ttnn's `runtime` directory, installed as
  [RUNNING.md](https://github.com/XylolabsInc/tensix-kernels/blob/main/RUNNING.md) describes.

## Usage

```
pip install kernels ttnn==0.83.0
```

```python
from kernels import get_kernel

gdn_aux = get_kernel("{{ repo_id }}", version={{ version }}, backend="cpu", trust_remote_code=["{{ repo_id }}"])
device = gdn_aux.open_device(0)
g_dec, beta = gdn_aux.gdn_gates_fused_sfpu(ab_bf16, dt_bias_rm, a_neg_rm)
```

The Hub does not mark Xylolabs as a trusted kernel publisher, so kernels 0.19 and later load this kernel only
when `trust_remote_code` names it, as above.

## API

| Function | Inputs | Output | Purpose |
|---|---|---|---|
| `open_device(device_id=0)` | int | ttnn device | Open a Tensix device or ttsim |
| `close_device(device)` | ttnn device | None | Close a device from `open_device` |
| `gdn_gates_fused_sfpu(ab_bf16, dt_bias_rm, a_neg_rm, ...)` | BF16 gate logits, dt bias, negative A | `(gdec_f32, beta_f32)` | SFPU-accelerated fused GDN decay and beta gates |
| `gdn_gates_fused(ab_bf16, dt_bias_rm, a_neg_rm, ...)` | BF16 gate logits, dt bias, negative A | `(gdec_f32, beta_f32)` | BRISC fused GDN decay and beta gates |
| `kda_fscale_concat(conv_3d, f_raw, dt_rm, ea_rm, ...)` | conv output, raw f, dt bias, negative A | `x_kda` BF16 TILE | Fused KDA f-scale and 4-way concatenation |
| `kda_step_1pass(...)`, `kda_step_fused(...)`, `pack_conv_taps_tiles(...)`, `pack_dt_ea_tiles(...)` | KDA inputs, conv/recurrent states, packed taps/params | `y` BF16 TILE | Hardware-FPU 1-pass and 2-pass KDA conv, recurrence, and gated RMSNorm |
| `mla_prep_pack(...)`, `glm53_mla_norms(...)`, `pack_rows_mla(...)` | MLA Q/KV projections, RoPE cos/sin, paged cache | BF16 TILE | Fused MLA Q/KV RMSNorm, RoPE, and paged KV scatter |
| `reduce4(...)`, `reduce_add_rmsnorm(...)`, `reduce_add_rmsnorm_v2(...)`, `gated_add(...)`, `clamped_swiglu(...)`, `local_max16(...)` | activation shards, residuals, logits | BF16 TILE / local max | Dual-NOC reduce-add-RMSNorm, gated add, clamped SwiGLU, and shard argmax |
| `softmax_topk_router(logits_f32, *, E, k, ...)` | `[1,1,R,E]` FP32 logits | `(ids_u16, w_bf16)` | Zero-semaphore softmax top-k MoE router |
| `pack_ple_pages_160(codes_u8, scales_u16, is_int4)` | host uint8 codes and uint16 BF16 scales | uint32 SOA pages | Pack INT4/INT2 160-dim PLE rows into DRAM pages |
| `pack_meta_host(multipliers, vocab_sizes, offsets)` | n-gram hash table metadata | `[1, 80]` int32 tensor | Pack 320 B host metadata for PLE-160 hashing |
| `PleTable160` | device and packed PLE store | `PleTable160` | Single-chip or multi-chip PLE-160 gather table |

## Supported dtypes

- Gate inputs: bf16 / fp32; gate outputs: fp32 (GDN) or bf16 (KDA).
- PLE-160 tables: INT4-b32 or INT2-b32 packed into uint32 pages, unpacked to bf16.

## License

Apache License 2.0, with tt-metal's attribution in `NOTICE.txt`.
