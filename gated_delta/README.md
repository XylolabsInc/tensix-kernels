<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# gated_delta

Linear-attention kernels for hybrid language models on Tenstorrent Tensix cores via `ttnn.generic_op`:

- Gated DeltaNet (Qwen3.5, Qwen3.6, and 35B-A3B DeltaNet layers)
- Kimi Delta Attention (KDA, per-channel decay)
- Mamba-2 selective state-space mixer (Nemotron-H)

## Modules

| Module | Role |
| --- | --- |
| `gdn_scan.py` | Chunked prefill scan (`gated_delta_rule`) with q/k L2 norm and optional gated RMSNorm |
| `gdn_verify.py`, `gdn_decode.py` | 1-to-32 row recurrent decode/verify (`gated_delta_verify`, `gated_delta_decode`) with rollback slots, KDA, Mamba-2, folded conv, and 1-to-4 row fast path |
| `gdn_conv.py` | In-place 4-tap causal depthwise conv (`gated_conv_step`, 1 to 29 tokens) with rollback slots |
| `gdn_pconv.py` | Single-launch prompt conv (`prefill_conv`) and gate projection (`prefill_gates`) |
| `gdn_commit.py` | Batched page-for-page tensor commit (`commit`) after speculative verify |
| `mamba2.py` | Full Nemotron-H `Mamba2Mixer` with per-layer conv/SSM cache |
| `mamba2_scan.py` | Chunked Mamba-2 prefill with tile and half-tile head widths |

Full module details, per-test options, and shape/L1 limits live in [docs/gated-delta.md](../docs/gated-delta.md).

## Requirements

Requires `ttnn==0.83.0`, PyTorch, SFPI 7.96.0, and either Tenstorrent hardware or `ttsim` v1.16.0; see [RUNNING.md](../RUNNING.md) for setup (`scripts/setup_ttsim.sh`). `check_pconv.py`, `check_pgates.py`, and `check.py --native` additionally need a `tt-metal` checkout via `TT_METAL_MODELS` or `PYTHONPATH`.

## Tests and examples

```sh
cd gated_delta
./run_tests.sh                                  # all checks + four examples (logs in logs/)
TT_METAL_MODELS=/path/to/tt-metal ./run_tests.sh  # adds stock-path prefill conv/gate checks

# Individual examples (compared against float64)
python examples/gated_deltanet.py               # 64-token prefill + decode steps
python examples/verify.py                       # 4-row verify + 2-row slot rollback
python examples/conv.py                         # 8-token conv chunk + 1-token steps
python examples/mamba2_mixer.py                 # 16-token prompt + 2 decode steps
```

## License

Apache-2.0 ([LICENSE](../LICENSE), [NOTICE](../NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
