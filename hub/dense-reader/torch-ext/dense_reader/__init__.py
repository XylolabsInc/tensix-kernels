# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""dense-reader: a matmul for decode on Tenstorrent Tensix devices, y = x @ W^T, with bfloat8_b, bfloat4_b or bfloat16
weights in DRAM, bf16 activations, fp32 accumulation and a bf16 or float32 output, optionally fused with SwiGLU or
GeGLU.

The functions take and return torch tensors and convert to and from ttnn tensors on the device inside; a ttnn tensor
given as x is used as it is and a ttnn tensor is returned. ttnn (0.83.0) is imported at the first call. The device
kernels (`_tensix_kernels/dense_reader/kernels/`) are compiled by tt-metal's JIT at their first call.
"""

from typing import Optional

import torch

__all__ = [
    "DenseWeight",
    "close_device",
    "linear",
    "open_device",
    "prepare_weight",
    "reference",
    "weight_values",
]

_DTYPES = ("bfloat8_b", "bfloat4_b", "bfloat16")
_ACTIVATIONS = (None, "silu", "swiglu", "geglu")


def _ttnn():
    import ttnn

    return ttnn


def _impl():
    from ._tensix_kernels.dense_reader import linear as impl

    return impl


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


class DenseWeight:
    """A weight on the device, made by prepare_weight: [in, out] DRAM width-sharded (or interleaved), with its
    per-column scales when made with col_scale, or a gate and an up weight for the GLU."""

    def __init__(self, device, w, scale, up, dtype, in_features, out_features):
        self.device = device
        self.w = w
        self.scale = scale
        self.up = up
        self.dtype = dtype
        self.in_features = in_features
        self.out_features = out_features

    @property
    def glu(self) -> bool:
        return self.up is not None

    def deallocate(self) -> None:
        """Free the device tensors."""
        ttnn = _ttnn()
        for t in (self.w, self.scale, self.up):
            if t is not None:
                ttnn.deallocate(t)
        self.w = self.scale = self.up = None


def prepare_weight(
    device,
    weight: torch.Tensor,
    dtype: str = "bfloat8_b",
    *,
    up: Optional[torch.Tensor] = None,
    col_scale: bool = False,
    sharded: bool = True,
) -> DenseWeight:
    """weight [out, in] (torch.nn.Linear's layout) as a device weight. dtype: "bfloat8_b", "bfloat4_b" or "bfloat16".
    up: a second [out, in] matrix; weight is then the gate, and linear with activation "swiglu" or "geglu" returns
    act(x gate^T) * (x up^T). col_scale: each output column divided by its largest magnitude (rounded up to bf16)
    before the block-float rounding and multiplied back after the matmul (not with up). sharded: DRAM width-sharded
    over the device's banks (the default), else DRAM interleaved. in and out must be multiples of 32."""
    if dtype not in _DTYPES:
        raise ValueError(f"dense-reader: dtype {dtype!r}, not one of {_DTYPES}")
    out_features, in_features = weight.shape
    if in_features % 32 or out_features % 32:
        raise ValueError(f"dense-reader: weight [out, in] = {list(weight.shape)}, not multiples of 32")
    if up is not None:
        if col_scale:
            raise ValueError("dense-reader: col_scale is not taken with up")
        if tuple(up.shape) != tuple(weight.shape):
            raise ValueError(f"dense-reader: up {list(up.shape)} and weight {list(weight.shape)} differ")
    ttnn, impl = _ttnn(), _impl()
    dt = getattr(ttnn, dtype)
    w, s = impl.native_weight(device, weight.float(), dt, col_scale=col_scale, sharded=sharded)
    if not col_scale:
        ttnn.deallocate(s)
        s = None
    u = None
    if up is not None:
        u, su = impl.native_weight(device, up.float(), dt, sharded=sharded)
        ttnn.deallocate(su)
    return DenseWeight(device, w, s, u, dtype, in_features, out_features)


def _held(t, n):
    """The [in, n] values a device weight holds (its first n columns)."""
    return _ttnn().to_torch(t).float().reshape(t.shape[-2], -1)[:, :n]


def weight_values(weight: DenseWeight):
    """The values the device weight holds, as float32 [in, out] (the matrix on its block-float or bf16 grid, times the
    column scales): a tensor, or (gate, up) for a GLU weight."""
    n = weight.out_features
    if weight.glu:
        return _held(weight.w, n), _held(weight.up, n)
    w = _held(weight.w, n)
    if weight.scale is not None:
        w = w * _ttnn().to_torch(weight.scale).float().reshape(-1)[:n][None, :]
    return w


def linear(
    x,
    weight: DenseWeight,
    *,
    activation: Optional[str] = None,
    fidelity: str = "hifi2",
    out_dtype: torch.dtype = torch.bfloat16,
):
    """y = x @ W^T on the device. x: [..., in] torch (any float dtype; rounded to bf16) or a bf16 TILE ttnn tensor.
    activation: None, "silu" (ttnn.silu after the matmul), or "swiglu" / "geglu" with a GLU weight (prepare_weight's
    up). fidelity: "lofi", "hifi2", "hifi3" or "hifi4". out_dtype: torch.bfloat16, or torch.float32 for the fp32
    accumulator as it is (no activation, no column scales). Returns [..., out] (torch for torch x, else ttnn)."""
    if activation not in _ACTIVATIONS:
        raise ValueError(f"dense-reader: activation {activation!r}, not one of {_ACTIVATIONS}")
    if (activation in ("swiglu", "geglu")) != weight.glu:
        raise ValueError("dense-reader: swiglu and geglu take a GLU weight (prepare_weight's up), and only they do")
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"dense-reader: out_dtype {out_dtype}")
    ttnn, impl = _ttnn(), _impl()
    to_torch = isinstance(x, torch.Tensor)
    if to_torch:
        lead = tuple(x.shape[:-1])
        rows = 1
        for d in lead:
            rows *= d
        if x.shape[-1] != weight.in_features:
            raise ValueError(f"dense-reader: x [..., {x.shape[-1]}] against a weight of {weight.in_features} inputs")
        tx = ttnn.from_torch(
            x.reshape(1, 1, rows, x.shape[-1]).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=weight.device,
        )
    else:
        tx = x
    w = (weight.w, weight.up) if weight.glu else weight.w
    y = impl.linear(
        tx,
        w,
        weight.scale,
        activation=activation,
        out_dtype=ttnn.float32 if out_dtype == torch.float32 else None,
        fidelity=fidelity,
    )
    if not to_torch:
        return y
    ttnn.deallocate(tx)
    out = ttnn.to_torch(y).to(out_dtype)
    ttnn.deallocate(y)
    n = weight.out_features
    return out.reshape(-1, out.shape[-1])[:rows, :n].reshape(*lead, n)


def reference(x: torch.Tensor, weight: DenseWeight, *, activation: Optional[str] = None) -> torch.Tensor:
    """The float64 reference of linear: x rounded to bf16 times the values the device weight holds
    (weight_values), then the activation."""
    xb = x.to(torch.bfloat16).double()
    v = weight_values(weight)
    if weight.glu:
        g, u = xb @ v[0].double(), xb @ v[1].double()
        if activation == "geglu":
            return torch.nn.functional.gelu(g, approximate="tanh") * u
        return torch.nn.functional.silu(g) * u
    y = xb @ v.double()
    return torch.nn.functional.silu(y) if activation == "silu" else y
