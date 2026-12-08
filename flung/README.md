# flung

Device kernels for semi-autoregressive FLUX-style Text-DiT blocks (FLUNG-8B) via `ttnn.generic_op`.

## API

```python
from flung import flung_kv_write, flung_swiglu_split, flung_mod_split6
```

- `flung_kv_write(kr, v, k_work, v_work, *, past_len)`: copies active-block `[B, H, sq, D]` `bfloat16` `TILE_LAYOUT` K and V tensors into rows `[past_len : past_len + sq]` of pre-allocated persistent `[B, H, sk, D]` buffers in place, leaving prefix rows `[0 : past_len]` untouched. `sq`, `sk`, `D`, and `past_len` must be multiples of 32 with `past_len + sq <= sk`.
- `flung_swiglu_split(m_gu, *, out=None)`: computes `silu(m_gu[..., :H]) * m_gu[..., H:]` in FP32 destination registers for `[B, C, sq, 2 * H]` `bfloat16` `TILE_LAYOUT` inputs, returning `[B, C, sq, H]`. `sq` must be a multiple of 32 and the input width a multiple of 64.
- `flung_mod_split6(step_idx, mod_lut_rm, outs)`: reads a device-resident `uint32` `ROW_MAJOR_LAYOUT` step index, fetches the 6 modulation vectors of row group `step_idx * 6 + j` from `mod_lut_rm` (`[S * 6, D]` `bfloat16` `ROW_MAJOR_LAYOUT`, `D % 32 == 0`), and unpacks them directly into 6 pre-allocated `[1, 1, 1, D]` `bfloat16` `TILE_LAYOUT` tensors in place.

All three kernels read the compute grid from `device.compute_with_storage_grid_size()` and require interleaved tensors.

## Test

```bash
python -s flung/tests/test_flung.py
```

The test checks `flung_kv_write` bit for bit against sliced writes and verifies prefix invariance, checks `flung_swiglu_split` against the float64 reference (`rel < 0.5%`, `PCC > 0.9999`), and checks `flung_mod_split6` bit for bit against `torch` row slicing across multiple dimensions and step indices.
