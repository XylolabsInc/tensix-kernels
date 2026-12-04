# hub

Projects for the Hugging Face [Kernel Hub](https://huggingface.co/docs/kernels), built with
[kernel-builder](https://huggingface.co/docs/kernels/builder/writing-kernels):

| Project | Hub repository | Package |
|---|---|---|
| [`dense-reader/`](dense-reader/CARD.md) | `Xylolabs/dense-reader` | `dense_reader` |
| [`lm-head-topk/`](lm-head-topk/CARD.md) | `Xylolabs/lm-head-topk` | `lm_head_topk` with `dense_reader` |
| [`moe/`](moe/CARD.md) | `Xylolabs/moe` | `moe` (`moe8` and `moe_grouped`) |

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
