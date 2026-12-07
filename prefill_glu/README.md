# prefill_glu

`glu_matmul.py` computes the gate and up projections of a gated-linear-unit MLP for prompt rows, with the activation
and the product fused: `h = act(x Wg) * (x Wu)` for `x [M, K]` (M above 32; decode rows have the fused GLU stages of
`dense_reader`). One call is one 2-D multicast matmul program over a block of columns that writes h into its columns
of a preallocated `[M, N]` output; one call per column block fills the joined product the down projection reads. It
runs through `ttnn.generic_op` with kernels of its own (`kernels/`).

## API

```python
glu_matmul(x, gate, up, out, col0=0, *, act="silu", mode="exact", wcol0=0, nb=None,
           program_config, compute_kernel_config) -> out
stock(x, gate, up, *, act, program_config, compute_kernel_config) -> (g, u, h)   # the stock chain, for checks
reference(x, gate, up, act) -> float64 [M, Nb]
plan(x, gate, up, out, col0=0, *, ...) -> dict                                    # the program's sizes
```

| Argument | Shape and format |
|---|---|
| `x` | `[1, 1, M, K]` or `[M, K]` bf16 TILE, DRAM interleaved; K a multiple of 32, any M >= 1 |
| `gate`, `up` | `[K, Nw]` or `[1, 1, K, Nw]`, both `bfloat4_b`, both `bfloat8_b` or both `bfloat16`, TILE, both DRAM interleaved or both DRAM width-sharded (as `dense_reader.linear.native_weight` places them) |
| `out` | `[1, 1, M, Nout]` bf16 TILE, DRAM interleaved, `Nout >= col0 + Nb` (`raw`: `col0 + 2 Nb`); only those columns are written |
| `col0`, `wcol0`, `nb` | multiples of 32; the block is weight columns `[wcol0, wcol0 + Nb)` (`nb` defaults to `Nw - wcol0`), written at out column `col0` |
| `program_config` | the `ttnn.MatmulMultiCoreReuseMultiCastProgramConfig` stock `ttnn.linear` would use for one `[M, K] x [K, Nb]` matmul; no `transpose_mcast`, no fused activation, `out_block_w == per_core_N`, `out_subblock_h x out_subblock_w <= 4` |
| `compute_kernel_config` | `fp32_dest_acc_en=True` and `packer_l1_acc=True`, `math_approx_mode=False`, any math fidelity |

- `act`: `"silu"` (SwiGLU), `"gelu"` (the erf form) or `"gelu_tanh"` (the tanh approximation, Hugging Face's
  `gelu_pytorch_tanh`).
- `mode`: `"exact"` (default): h bit for bit equal to the stock chain on the same configs (`ttnn.linear` twice, then
  `ttnn.mul` with a SILU pre-activation on g, or `ttnn.gelu(fast_and_approximate_mode=False)` then `ttnn.mul`); for
  `gelu_tanh`, which no stock op computes, the activation of the bf16 g rounded to bf16, times the bf16 u, rounded to
  bf16. `"fp32"`: g and u kept in float32, act and the product at float32, h rounded to bf16 once. `"raw"`: g into
  `out[:, col0 : col0 + Nb]` and u into `out[:, col0 + Nb : col0 + 2 Nb]`, each bit for bit `ttnn.linear`.
- The program takes the config's grid, blocks and subblocks. If the circular buffers do not fit the free L1 at the
  call, a smaller row block (a multiple of `out_subblock_h` dividing `per_core_M`) is used, with the same result.
- Programs are cached by shapes, formats, placement, configs, `act` and `mode`, and the op can be captured in a trace.

## Limits

- One matrix per call (leading dimensions 1); K, Nb, col0 and wcol0 multiples of 32.
- A pass of width-sharded weights may span at most `SEG_MAX` (4) shard segments.
- Exact mode is bit for bit only against the stock chain of the pinned tt-metal / TT-NN version (0.83.0).
- Every refusal is a ValueError before any device work.

## Test

```
python -s prefill_glu/tests/test_glu_matmul.py        # or: pytest -s prefill_glu/tests
```
