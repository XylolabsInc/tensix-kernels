# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""fast-linear: subblock-major TRID-ring linear op for Tenstorrent Tensix devices.

Supports decode (`M == 1`) and K-chunked M-blocked prefill (`M >= 2`) over one packed DRAM layout (`bfloat4_b`,
`bfloat8_b` or `bfloat16` weights), with optional fused SwiGLU, GeGLU, or ReLU-squared activation, overlapped residual
addition, per-column scalar scaling, and multi-chip tensor-parallel mesh packing.

The functions take and return torch tensors and convert to and from ttnn tensors on the device inside; a ttnn tensor
given as x is used as it is and a ttnn tensor is returned. ttnn (0.83.0) is imported at the first call. The device
kernels (`_tensix_kernels/dense_reader/kernels/`) are compiled by tt-metal's JIT at their first call.
"""

from typing import Optional

import torch

__all__ = [
    "FastWeight",
    "close_device",
    "matmul",
    "open_device",
    "pack_weight",
    "reference",
    "weight_values",
]

_DTYPES = ("bfloat4_b", "bfloat8_b", "bfloat16")
_GLU_ACTS = {None: 0, "swiglu": 0, "geglu": 1, "relu2": 2, 0: 0, 1: 1, 2: 2}


def _ttnn():
    import ttnn

    return ttnn


def _impl():
    from ._tensix_kernels.dense_reader import fast_linear as impl

    return impl


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


class FastWeight:
    """A subblock-major DRAM weight on the device, made by pack_weight."""

    def __init__(self, device, packed: dict, dtype: str):
        self.device = device
        self.packed = packed
        self.dtype = dtype
        self.in_features = packed["k"]
        self.out_features = packed["n_out"]

    @property
    def glu(self) -> bool:
        return bool(self.packed["glu"])

    def deallocate(self) -> None:
        """Free the weight's device tensor."""
        if self.packed is not None and self.packed.get("w") is not None:
            _ttnn().deallocate(self.packed["w"])
            self.packed["w"] = None


def pack_weight(
    device,
    weight: torch.Tensor,
    dtype: str = "bfloat4_b",
    *,
    glu_up: Optional[torch.Tensor] = None,
    sbw: Optional[int] = None,
    banks: Optional[int] = None,
    max_banks: Optional[int] = None,
    mesh_chips: int = 1,
    mesh_axis: str = "col",
) -> FastWeight:
    """Pack weight [out, in] (and optional glu_up [out, in]) into subblock-major DRAM layout.
    dtype: "bfloat4_b", "bfloat8_b" or "bfloat16". in must be a multiple of 32. mesh_chips > 1 shards along
    mesh_axis ("col" or "row") across a 1-D mesh device."""
    if dtype not in _DTYPES:
        raise ValueError(f"fast-linear: dtype {dtype!r}, not one of {_DTYPES}")
    ttnn, impl = _ttnn(), _impl()
    dt = getattr(ttnn, dtype)
    packed = impl.pack_weight(
        device,
        weight,
        dt,
        sbw=sbw,
        banks=banks,
        max_banks=max_banks,
        glu_up=glu_up,
        mesh_chips=mesh_chips,
        mesh_axis=mesh_axis,
    )
    return FastWeight(device, packed, dtype)


def weight_values(weight: FastWeight):
    """Unpack the device weight back to float32 [out, in], or (gate, up) for a GLU weight."""
    return _impl().unpack_weight(weight.packed)


def matmul(
    x,
    weight: FastWeight,
    *,
    residual=None,
    glu_act=None,
    fidelity: str = "hifi4",
    out_dtype: torch.dtype = torch.bfloat16,
    scale_tensor=None,
    scale_col: int = 0,
):
    """Run y = x @ W^T (+ residual) or fused GLU/ReLU-squared on the device.
    x: [..., in] torch tensor or bf16 TILE ttnn tensor. glu_act: None, "swiglu" (0), "geglu" (1), or "relu2" (2).
    fidelity: "lofi", "hifi2", "hifi3" or "hifi4". out_dtype: torch.bfloat16 or torch.float32."""
    if glu_act not in _GLU_ACTS:
        raise ValueError(f"fast-linear: glu_act {glu_act!r}, not one of {tuple(_GLU_ACTS)}")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"fast-linear: out_dtype {out_dtype}")
    ttnn, impl = _ttnn(), _impl()
    to_torch = isinstance(x, torch.Tensor)
    res_made = False
    if to_torch:
        lead = tuple(x.shape[:-1])
        rows = 1
        for d in lead:
            rows *= d
        if x.shape[-1] != weight.in_features:
            raise ValueError(f"fast-linear: x [..., {x.shape[-1]}] against a weight of {weight.in_features} inputs")
        tx = ttnn.from_torch(
            x.reshape(1, 1, rows, weight.in_features).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=weight.device,
        )
    else:
        tx = x
    tres = residual
    if isinstance(residual, torch.Tensor):
        r2 = residual.reshape(-1, residual.shape[-1])
        tres = ttnn.from_torch(
            r2.reshape(1, 1, r2.shape[0], r2.shape[1]).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=weight.device,
        )
        res_made = True
    y = impl.matmul(
        tx,
        weight.packed,
        fidelity=fidelity,
        glu_act=_GLU_ACTS[glu_act],
        residual=tres,
        out32=(out_dtype == torch.float32),
        scale_tensor=scale_tensor,
        scale_col=scale_col,
    )
    if res_made:
        ttnn.deallocate(tres)
    if not to_torch:
        return y
    ttnn.deallocate(tx)
    out = ttnn.to_torch(y).to(out_dtype)
    ttnn.deallocate(y)
    n = weight.out_features
    return out.reshape(-1, out.shape[-1])[:rows, :n].reshape(*lead, n)


def reference(
    x: torch.Tensor,
    weight: FastWeight,
    *,
    residual: Optional[torch.Tensor] = None,
    glu_act=None,
) -> torch.Tensor:
    """Float64 host reference for matmul using the unpacked device weight values."""
    xb = x.to(torch.bfloat16).double()
    v = weight_values(weight)
    act = _GLU_ACTS[glu_act]
    if weight.glu:
        g = xb @ v[0].double().T
        u = xb @ v[1].double().T
        if act == 1:
            return torch.nn.functional.gelu(g, approximate="tanh") * u
        return torch.nn.functional.silu(g) * u
    y = xb @ v.double().T
    if act == 2:
        return torch.relu(y).square()
    if residual is not None:
        y = y + residual.to(torch.bfloat16).double()
    return y
