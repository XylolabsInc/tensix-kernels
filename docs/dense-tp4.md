# Dense TP4 decode kernels

These launchers consume four partial projections for one hidden row. Create a scope with
`scope = fast_linear.tp4_decode_scope()` and use `fast_linear.matmul(..., dense_out=True,
memory_config=ttnn.L1_MEMORY_CONFIG)` inside `with scope():` for each partial. Gather the partials
with TT-NN's `all_gather` along dimension 3. Each packed tile stores up to 32 adjacent 32-value
segments of the row. The scoped producer writes +0 into the unused rows of its last tile.

Let K be the hidden width, a positive multiple of 32, and let NP be ceil(K/1024).
The dense BF16 TILE input has shape `[1, 1, 32, 4 * NP * 32]`. A dense residual has shape
`[1, 1, 32, NP * 32]`, and a sparse residual has shape `[1, 1, 1, K]`.
Pass interleaved tensors on the same device. Gathered data, dense residuals, and fused
outputs use interleaved L1. An ordinary BF16 ROW_MAJOR weight has shape `[1, 1, K/32, 32]`.

- `reduce4_add_rmsnorm` adds the rank partials and an optional residual in FP32 and rounds once
  to BF16. It returns the residual and its RMSNorm. `dense_in=False` takes
  `[1, 1, 1, 4 * K]`, and `dense_x_out=True` packs the returned residual.
- `reduce4_post_pre_rmsnorm` reduces the partials, applies post-RMSNorm, adds the residual,
  and applies the next RMSNorm. Use `pack_dense_norm_weight` to make the post-RMSNorm weight.
  The post-RMSNorm contribution rounds to BF16 before the residual add.

Use `tp4_dense_decode_l1_bytes` for the fused norm's per-worker footprint and allocator margin
when planning a launch. Every dense tile group needs a worker.

With TT-NN 0.83.0 and the Blackhole simulator environment from [RUNNING.md](../RUNNING.md),
run `pytest -s dense_reader/tests/test_tp4_dense_norm.py`. The test compares complete BF16
words to constant-vector references and checks the padded rows against +0.
