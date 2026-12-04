# hub

Projects for the Hugging Face [Kernel Hub](https://huggingface.co/docs/kernels), built with
[kernel-builder](https://huggingface.co/docs/kernels/builder/writing-kernels):

| Project | Hub repository | Package |
|---|---|---|
| [`dense-reader/`](dense-reader/CARD.md) | `Xylolabs/dense-reader` | `dense_reader` |
| [`lm-head-topk/`](lm-head-topk/CARD.md) | `Xylolabs/lm-head-topk` | `lm_head_topk` with `dense_reader` |
| [`moe/`](moe/CARD.md) | `Xylolabs/moe` | `moe` (`moe8` and `moe_grouped`) |

Each project is a `torch-noarch` kernel with the `cpu` backend: its Python package (`torch-ext/<module>/`) runs on the
host and launches the device kernels through `ttnn.generic_op`, and tt-metal compiles them at their first call. The
package's `__init__.py` takes and returns torch tensors and imports ttnn at the first call. `_tensix_kernels/` holds a
copy of the repository packages it runs, with their kernel sources and headers shipped as data files (`pyext`);
`LICENSE.txt` and `NOTICE.txt` beside it are copies of `LICENSE` and `NOTICE`.

## Copies

`hub/sync.py` writes the copies from the repository's packages: the Python files with the sys.path line dropped and
the imports of the repository's packages made relative, everything else as it is. After a change to a copied package:

```
python hub/sync.py            # write the copies
python hub/sync.py --check    # exit 1 if a copy differs
```

## Build

With Nix and kernel-builder installed as the [kernel-builder docs](https://huggingface.co/docs/kernels/builder/build)
describe, in a project directory:

```
kernel-builder check-config .
kernel-builder build-and-copy -L .      # build/torch-cpu/ (the variant, with metadata.json) and build/CARD.md
```

## Tests

Each project's `tests/` loads its kernel with `kernels.get_kernel` (backend `cpu`), on a Tenstorrent card or on
ttsim's Blackhole library set up as [RUNNING.md](../RUNNING.md) describes, with `kernels` and `pytest` installed in the
same environment. `LOCAL_KERNELS` points the Hub repository at the local build:

```
. DIR/env.sh
LOCAL_KERNELS=Xylolabs/dense-reader=hub/dense-reader/build \
  pytest -s -p no:cacheprovider --confcutdir=hub/dense-reader hub/dense-reader/tests
```
