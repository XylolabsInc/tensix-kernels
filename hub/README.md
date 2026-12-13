# hub

Projects for the Hugging Face [Kernel Hub](https://huggingface.co/docs/kernels), built with
[kernel-builder](https://huggingface.co/docs/kernels/builder/writing-kernels):

| Project | Hub repository | Package |
|---|---|---|
| [`dense-reader/`](dense-reader/CARD.md) | `Xylolabs/dense-reader` | `dense_reader` (`linear`) |
| [`fast-linear/`](fast-linear/CARD.md) | `Xylolabs/fast-linear` | `dense_reader` (`fast_linear`) |
| [`fast-rmsnorm/`](fast-rmsnorm/CARD.md) | `Xylolabs/fast-rmsnorm` | `dense_reader` (`fast_rmsnorm.rms_norm`) |
| [`gated-group-rmsnorm/`](gated-group-rmsnorm/CARD.md) | `Xylolabs/gated-group-rmsnorm` | `dense_reader` (`fast_rmsnorm.gated_group_rmsnorm`) |
| [`lm-head-topk/`](lm-head-topk/CARD.md) | `Xylolabs/lm-head-topk` | `lm_head_topk` (`lmhead`, `fast_head`, `head_pick`) |
| [`moe/`](moe/CARD.md) | `Xylolabs/moe` | `moe` (`moe8`, `moe_fast`, `moe_grouped`, `moe_relu2`, `router_fused`) |
| [`gated-delta/`](gated-delta/CARD.md) | `Xylolabs/gated-delta` | `gated_delta` (`gdn_scan`, `gdn_verify`, `gdn_decode`, `gdn_conv`, `gdn_pconv`, `gdn_commit`, `mamba2`) |
| [`attention-prep-grouped/`](attention-prep-grouped/CARD.md) | `Xylolabs/attention-prep-grouped` | `attention` (`prep`, `prep_kv`, `sdpa_sink`) |
| [`mhc/`](mhc/CARD.md) | `Xylolabs/mhc` | `mhc` (`mhc4`, `mega`) |
| [`ple/`](ple/CARD.md) | `Xylolabs/ple` | `ple` (`gather`, `fused`, `tok_ring`) |
| [`strata-moe/`](strata-moe/CARD.md) | `Xylolabs/strata-moe` | `strata` (`strata_format`, `strata_moe`, `strata_moe_prefill`, `bh_group_router`, `bh_fast_aux`) |
| [`sinkhorn-mhc/`](sinkhorn-mhc/CARD.md) | `Xylolabs/sinkhorn-mhc` | `strata` (`bh_sinkhorn_mhc`, `bh_fast_aux`) |
| [`gdn-gates-sfpu/`](gdn-gates-sfpu/CARD.md) | `Xylolabs/gdn-gates-sfpu` | `strata` (`bh_fast_aux`, `bh_kda_fast`, `ple_gather_160`) |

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
LOCAL_KERNELS=Xylolabs/dense-reader=hub/dense-reader/build \
  pytest -s -p no:cacheprovider --confcutdir=hub/dense-reader hub/dense-reader/tests
```
