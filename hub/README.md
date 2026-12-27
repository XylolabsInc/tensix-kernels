# hub

Projects for the Hugging Face [Kernel Hub](https://huggingface.co/docs/kernels), built with
[kernel-builder](https://huggingface.co/docs/kernels/builder/writing-kernels):

| Project | Hub repository | Package |
|---|---|---|
| [`dense-reader/`](dense-reader/CARD.md) | `Xylolabs/dense-reader-Tenstorrent-Tensix` | `dense_reader` (`linear`) |
| [`fast-linear/`](fast-linear/CARD.md) | `Xylolabs/fast-linear-Tenstorrent-Tensix` | `dense_reader` (`fast_linear`) |
| [`fast-rmsnorm/`](fast-rmsnorm/CARD.md) | `Xylolabs/fast-rmsnorm-Tenstorrent-Tensix` | `dense_reader` (`fast_rmsnorm.rms_norm`) |
| [`gated-group-rmsnorm/`](gated-group-rmsnorm/CARD.md) | `Xylolabs/gated-group-rmsnorm-Tenstorrent-Tensix` | `dense_reader` (`fast_rmsnorm.gated_group_rmsnorm`) |
| [`lm-head-topk/`](lm-head-topk/CARD.md) | `Xylolabs/lm-head-topk-Tenstorrent-Tensix` | `lm_head_topk` (`lmhead`, `fast_head`, `head_pick`) |
| [`moe/`](moe/CARD.md) | `Xylolabs/moe-Tenstorrent-Tensix` | `moe` (`moe8`, `moe_fast`, `moe_grouped`, `moe_relu2`, `router_fused`) |
| [`gated-delta/`](gated-delta/CARD.md) | `Xylolabs/gated-delta-Tenstorrent-Tensix` | `gated_delta` (`gdn_scan`, `gdn_verify`, `gdn_decode`, `gdn_conv`, `gdn_pconv`, `gdn_commit`, `mamba2`, `mamba2_scan`) |
| [`attention-prep-grouped/`](attention-prep-grouped/CARD.md) | `Xylolabs/attention-prep-grouped-Tenstorrent-Tensix` | `attention` (`prep`, `prep_kv`, `sdpa_sink`) |
| [`mhc/`](mhc/CARD.md) | `Xylolabs/mhc-Tenstorrent-Tensix` | `mhc` (`mhc4`, `mega`) |
| [`ple/`](ple/CARD.md) | `Xylolabs/ple-Tenstorrent-Tensix` | `ple` (`gather`, `fused`, `tok_ring`) |
| [`strata-moe/`](strata-moe/CARD.md) | `Xylolabs/strata-moe-Tenstorrent-Tensix` | `strata` (`strata_format`, `strata_moe`, `strata_moe_prefill`, `bh_group_router`, `bh_fast_aux`) |
| [`sinkhorn-mhc/`](sinkhorn-mhc/CARD.md) | `Xylolabs/sinkhorn-mhc-Tenstorrent-Tensix` | `strata` (`bh_sinkhorn_mhc`, `bh_fast_aux`) |
| [`gdn-gates-sfpu/`](gdn-gates-sfpu/CARD.md) | `Xylolabs/gdn-gates-sfpu-Tenstorrent-Tensix` | `strata` (`bh_fast_aux`, `bh_kda_fast`, `ple_gather_160`) |

## Copies

`hub/sync.py` writes each project's copy of the packages it runs (`torch-ext/<module>/_tensix_kernels/`), with
`LICENSE.txt` and `NOTICE.txt`. After a change to a copied package:

```
python hub/sync.py            # write the copies
python hub/sync.py --check    # exit 1 if a copy differs
```

## Build

With Nix and kernel-builder installed as the [kernel-builder docs](https://huggingface.co/docs/kernels/builder/build)
describe, in a project directory:

```
kernel-builder check-config .
kernel-builder build-and-copy -L .      # build/torch-cpu/ and build/CARD.md
```

## Tests

On a Tenstorrent card or on ttsim set up as [RUNNING.md](../RUNNING.md) describes, with `kernels` and `pytest`
installed. `LOCAL_KERNELS` points the Hub repository at the local build:

```
. DIR/env.sh
LOCAL_KERNELS=Xylolabs/dense-reader-Tenstorrent-Tensix=hub/dense-reader/build \
  pytest -s -p no:cacheprovider --confcutdir=hub/dense-reader hub/dense-reader/tests
```
