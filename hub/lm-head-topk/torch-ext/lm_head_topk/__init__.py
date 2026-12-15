# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""lm-head-topk: an LM head on Tenstorrent Tensix devices that returns token ids, not logits.

Supports both chunked dense-reader top-k (`prepare_head` / `LMHead`) and single-dispatch subblock-major TRID-ring
top-k (`prepare_fast_head` / `FastLMHead`) for `bfloat4_b`, `bfloat8_b` and `bfloat16` weights in DRAM, followed by
an exact bf16 or float32 rescore and deterministic tie-breaking pick (lowest token id on ties, NaN largest).

The functions take and return torch tensors and convert to and from ttnn tensors on the device inside; a ttnn tensor
given as x is used as it is. ttnn (0.83.0) is imported at the first call. The device kernels
(`_tensix_kernels/*/kernels/`) are compiled by tt-metal's JIT at their first call.
"""

from typing import Optional

import torch

__all__ = [
    "FastLMHead",
    "LMHead",
    "candidates",
    "close_device",
    "lm_head",
    "open_device",
    "pick_token",
    "prepare_fast_head",
    "prepare_head",
    "reference",
]

_FORMATS = {"bfloat4_b": "bfp4", "bfloat8_b": "bfp8", "bfloat16": "bf16"}


def _ttnn():
    import ttnn

    return ttnn


def _impl():
    from ._tensix_kernels.lm_head_topk import lmhead as impl

    return impl


def _fast_impl():
    from ._tensix_kernels.lm_head_topk import fast_head as impl

    return impl


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


class LMHead:
    """An LM head on the device, made by prepare_head."""

    def __init__(self, device, head, vocab, dim):
        self.device = device
        self.head = head
        self.vocab = vocab
        self.dim = dim

    def deallocate(self) -> None:
        """Free the device tensors."""
        if self.head is not None:
            self.head.deallocate()
            self.head = None


class FastLMHead(LMHead):
    """A single-dispatch subblock-major LM head on the device, made by prepare_fast_head."""


def prepare_head(
    device,
    weight: torch.Tensor,
    *,
    fmt: str = "bfloat4_b",
    chunks: int = 16,
    k: int = 8,
    rescore: bool = True,
    top: int = 16,
    logits: str = "bf16",
    device_pick: bool = False,
    valid: Optional[int] = None,
    token_map=None,
) -> LMHead:
    """weight: the head [vocab, dim] (torch; held in bf16 for the rescore). fmt: the blocks' weight format, "bfloat4_b",
    "bfloat8_b" or "bfloat16". chunks: vocabulary blocks (vocab / chunks a multiple of 32; raise it for a large
    vocabulary if a block does not fit a core's L1). k: candidates per core and block. top: the best `top` candidates
    by device logit are rescored (at most 32 with device_pick). logits: the rescore's logits, "bf16" (rounded) or
    "float32". device_pick: the rescore and the pick on the device, with a bf16 copy of the head in DRAM. valid: a
    padded head's real vocabulary for the device pick (pad rows are never candidates). rescore=False with
    device_pick=True: each row's best candidate by the device's own logit, mapped through token_map (a list or
    tensor of token ids, row i of weight being token token_map[i]), for a draft head of frequent tokens."""
    if fmt not in _FORMATS:
        raise ValueError(f"lm-head-topk: fmt {fmt!r}, not one of {tuple(_FORMATS)}")
    vocab, dim = weight.shape
    if vocab % (32 * chunks) or dim % 32:
        raise ValueError(
            f"lm-head-topk: head [{vocab}, {dim}] with {chunks} chunks: vocab / chunks and dim must be multiples of 32"
        )
    if token_map is not None and not isinstance(token_map, (list, tuple)):
        token_map = torch.as_tensor(token_map).tolist()
    h = _impl().DeviceHead(
        device,
        weight.to(torch.bfloat16),
        fmt=_FORMATS[fmt],
        chunks=chunks,
        k=k,
        rescore=rescore,
        top=top,
        logits=logits,
        device_pick=device_pick,
        valid=valid,
        token_map=token_map,
    )
    return LMHead(device, h, vocab, dim)


def prepare_fast_head(
    device,
    weight: torch.Tensor,
    *,
    fmt: str = "bfloat4_b",
    k: int = 8,
    top: int = 16,
    logits: str = "bf16",
    device_pick: bool = True,
    rescore: bool = True,
    fidelity: Optional[str] = None,
    sbw: int = 4,
    cpb: int = 2,
    kw: int = 8,
    ring: int = 3,
    cache_path: Optional[str] = None,
) -> FastLMHead:
    """Single-dispatch subblock-major TRID-ring LM head (`FastDeviceHead`). weight: [vocab, dim] torch tensor.
    fmt: "bfloat4_b", "bfloat8_b" or "bfloat16". fidelity: None (default for fmt), "lofi", "hifi2", "hifi3" or
    "hifi4"."""
    if fmt not in _FORMATS:
        raise ValueError(f"lm-head-topk: fmt {fmt!r}, not one of {tuple(_FORMATS)}")
    vocab, dim = weight.shape
    if dim % 32:
        raise ValueError(f"lm-head-topk: head [{vocab}, {dim}]: dim must be a multiple of 32")
    ttnn = _ttnn()
    dt = getattr(ttnn, fmt)
    h = _fast_impl().FastDeviceHead(
        device,
        weight.to(torch.bfloat16),
        sbw=sbw,
        k=k,
        top=top,
        logits=logits,
        device_pick=device_pick,
        rescore=rescore,
        cpb=cpb,
        kw=kw,
        ring=ring,
        cache_path=cache_path,
        dtype=dt,
        fidelity=fidelity,
    )
    return FastLMHead(device, h, vocab, dim)


def _rows_in(x, head, rows):
    """(the ttnn x [1, 1, rows, dim], rows, whether it was made here)."""
    if isinstance(x, torch.Tensor):
        x2 = x.reshape(-1, x.shape[-1])
        if x2.shape[-1] != head.dim:
            raise ValueError(f"lm-head-topk: x [..., {x2.shape[-1]}] against a head of dim {head.dim}")
        n = x2.shape[0] if rows is None else rows
        ttnn = _ttnn()
        tx = ttnn.from_torch(
            x2.reshape(1, 1, -1, head.dim).to(torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=head.device,
        )
        made = True
    else:
        tx, n, made = x, (1 if rows is None else rows), False
    if not 1 <= n <= 16:
        raise ValueError(f"lm-head-topk: 1 to 16 rows a call, not {n}")
    return tx, n, made


def lm_head(x, head: LMHead, *, rows: Optional[int] = None) -> torch.Tensor:
    """Token ids [rows] (int64) for the rows of x: [rows, dim] or [dim] torch, or a bf16 TILE ttnn tensor [1, 1, >=
    rows, dim] (rows then says how many, default 1). At most 16 rows a call."""
    tx, n, made = _rows_in(x, head, rows)
    tok = head.head(tx, n)
    if made:
        _ttnn().deallocate(tx)
    return tok


def candidates(x, head: LMHead, *, rows: Optional[int] = None):
    """The device's candidates for the rows of x (as lm_head takes them): (values [rows, c] float32, token ids [rows,
    c] int64; -1 for an empty slot), before any rescore."""
    tx, n, made = _rows_in(x, head, rows)
    if isinstance(head, FastLMHead):
        out = head.head.collect(tx, n)
    else:
        out = head.head.candidates(tx, n)
    if made:
        _ttnn().deallocate(tx)
    return out


def pick_token(exact: torch.Tensor, ids: torch.Tensor, vocab: int) -> torch.Tensor:
    """The pick rule: per row the lowest token id among the largest logits, a NaN counting as the largest
    (torch.argmax's rule). exact: [rows, c] float, -inf for empty slots; ids: [rows, c] token ids."""
    top = exact.max(dim=1, keepdim=True).values
    hit = (exact == top) | (exact.isnan() & top.isnan())
    return torch.where(hit, ids, torch.full_like(ids, vocab)).min(dim=1).values


def reference(x: torch.Tensor, weight: torch.Tensor, *, logits: str = "bf16") -> torch.Tensor:
    """The tokens of a bf16 head on the host: x and the head rounded to bf16, float32 sums, the logits rounded to bf16
    (unless logits="float32"), then pick_token."""
    x2 = x.reshape(-1, x.shape[-1])
    z = x2.to(torch.bfloat16).float() @ weight.to(torch.bfloat16).float().T
    if logits == "bf16":
        z = z.to(torch.bfloat16).float()
    vocab = weight.shape[0]
    return pick_token(z, torch.arange(vocab).expand(x2.shape[0], -1), vocab)
