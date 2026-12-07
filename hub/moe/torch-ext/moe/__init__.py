# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""moe: a mixture-of-experts layer on Tenstorrent Tensix devices that reads only the chosen experts' weights.

The experts are packed once per layer as BFP4_b tiles in DRAM (pack). A call routes each row on the device (the top k
by softmax, or by sigmoid with an optional score bias and group-limited routing) and runs the chosen experts' gate,
up and down projections with SwiGLU, GeGLU or gpt-oss's clamped SwiGLU: for one row, for up to 32 rows (each
distinct expert read once for the rows), or for a longer chunk (each chosen expert read once for all the rows routed
to it). The expert ids are never read back to the host.

The functions take and return torch tensors and convert to and from ttnn tensors on the device inside; ttnn tensors
given as x and logits are used as they are, and a ttnn tensor is returned. ttnn (0.83.0) is imported at the first call.
The device kernels (`_tensix_kernels/moe/kernels/`) are compiled by tt-metal's JIT at their first call.
"""

from typing import Optional, Tuple

import torch

__all__ = [
    "bfp4_round",
    "close_device",
    "deallocate",
    "moe",
    "open_device",
    "pack",
    "reference",
    "route",
    "route_reference",
]

_ACTS = ("silu", "gelu_tanh", "swiglu_oai")
TILE = 32


def _ttnn():
    import ttnn

    return ttnn


def _moe8():
    from ._tensix_kernels.moe import moe8

    return moe8


def _grouped():
    from ._tensix_kernels.moe import moe_grouped

    return moe_grouped


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def bfp4_round(w: torch.Tensor) -> torch.Tensor:
    """w's values on the BFP4_b grid, as the packed weights hold them (tt-metal's host conversion: a shared exponent
    per 16 values of a tile's face row, 3-bit magnitudes, round to nearest even), as float32. w [..., K, N], K and N
    multiples of 32."""
    m8 = _moe8()
    lead, (k, n) = tuple(w.shape[:-2]), tuple(w.shape[-2:])
    out = []
    for m in w.reshape(-1, k, n):
        v = m8.bfp4_values(m8.bfp4_tiles(m))  # [KT, NT, 32, 32]
        out.append(torch.from_numpy(v.transpose(0, 2, 1, 3).reshape(k, n).copy()))
    return torch.stack(out).reshape(*lead, k, n)


def pack(device, gate_up: torch.Tensor, down: torch.Tensor, *, gu_bias: Optional[torch.Tensor] = None) -> dict:
    """One layer's experts packed on the device as BFP4_b tiles. gate_up [E, H, 2I] float with up in columns 0..I-1
    and gate in I..2I-1 ([up | gate]); down [E, I, H]; gu_bias [E, 2I] as [up | gate] (held in bf16) or None. H and I
    multiples of 32. Values already on the BFP4_b grid (bfp4_round) are held exactly. Returns the packed layer (a dict
    of device tensors and sizes) the other functions take."""
    E, H, I2 = gate_up.shape
    if tuple(down.shape) != (E, I2 // 2, H) or H % TILE or (I2 // 2) % TILE:
        raise ValueError(f"moe: gate_up {list(gate_up.shape)} and down {list(down.shape)}: [E, H, 2I] and [E, I, H], "
                         "H and I multiples of 32")
    return _moe8().pack(device, gate_up, down, gu_bias=gu_bias)


def deallocate(experts: dict) -> None:
    """Free the device tensors of pack's result."""
    ttnn = _ttnn()
    for key, t in list(experts.items()):
        if isinstance(t, ttnn.Tensor):
            ttnn.deallocate(t)
            experts[key] = None


def _device_of(P):
    return P["gu"].device()


def _route_kw(kind, bias, scale, norm, groups, device, E):
    if kind not in ("softmax", "sigmoid"):
        raise ValueError(f"moe: kind {kind!r}")
    kw = {"kind": kind, "scale": scale, "norm": norm, "groups": groups}
    if bias is not None:
        if isinstance(bias, torch.Tensor):
            ttnn = _ttnn()
            bias = ttnn.from_torch(bias.reshape(1, 1, 1, E).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                   device=device)
        kw["bias"] = bias
    return kw


def _logits_in(logits, device):
    if isinstance(logits, torch.Tensor):
        ttnn = _ttnn()
        R, E = logits.reshape(-1, logits.shape[-1]).shape
        return ttnn.from_torch(logits.reshape(1, 1, R, E).float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                               device=device), True
    return logits, False


def _buffers(device, R, k):
    ttnn = _ttnn()
    tid = ttnn.from_torch(torch.zeros(1, 1, R, k, dtype=torch.int16), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT,
                          device=device)
    twt = ttnn.from_torch(torch.zeros(1, 1, R, k, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                          layout=ttnn.TILE_LAYOUT, device=device)
    return tid, twt


def _read_routing(tid, twt, R, k):
    ttnn = _ttnn()
    ids = ttnn.to_torch(tid).reshape(-1, k)[:R].to(torch.int64) & 0xFFFF
    w = ttnn.to_torch(twt).reshape(-1, k)[:R].to(torch.bfloat16)
    return ids, w


def route(
    logits,
    k: int,
    *,
    device=None,
    kind: str = "softmax",
    bias=None,
    scale: float = 1.0,
    norm: bool = True,
    groups: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The router's top k for each row of logits [R, E] (float32; E a multiple of 32) on the device, 32 rows a call:
    (ids [R, k] int64, weights [R, k] bf16). kind "softmax": the top k by logit, the weights the softmax over the k;
    "sigmoid": the top k by sigmoid(logit) + bias (bias [E] float32, or None: by logit), the weights the picks'
    sigmoids over their sum (norm=False: not divided). The lower id first among equal keys. groups=(n_group,
    topk_group): DeepSeek-V3's group-limited routing (sigmoid with a bias). scale: every weight times it (0 to 4).
    device: where to run, for torch logits (default: a ttnn logits tensor's)."""
    ttnn, m8 = _ttnn(), _moe8()
    if isinstance(logits, torch.Tensor):
        if device is None:
            raise ValueError("moe.route: torch logits need device=")
        lg = logits.reshape(-1, logits.shape[-1]).float()
    else:
        device = logits.device()
        lg = ttnn.to_torch(logits).float().reshape(-1, logits.shape[-1])[: logits.shape[-2]]
    R, E = lg.shape
    kw = _route_kw(kind, bias, scale, norm, groups, device, E)
    ids, ws = [], []
    for r0 in range(0, R, TILE):
        n = min(TILE, R - r0)
        tl, _ = _logits_in(lg[r0 : r0 + n], device)
        tid, twt = _buffers(device, n, k)
        m8.route(tl, tid, twt, k, **kw)
        i, w = _read_routing(tid, twt, n, k)
        ids.append(i)
        ws.append(w)
        for t in (tl, tid, twt):
            ttnn.deallocate(t)
    if isinstance(bias, torch.Tensor):
        ttnn.deallocate(kw["bias"])
    return torch.cat(ids), torch.cat(ws)


def moe(
    x,
    experts: dict,
    logits,
    k: int,
    *,
    act: str = "silu",
    fidelity: str = "hifi2",
    kind: str = "softmax",
    bias=None,
    scale: float = 1.0,
    norm: bool = True,
    groups: Optional[Tuple[int, int]] = None,
):
    """The MoE layer's routed experts for the rows of x: y [R, H] = sum over each row's top k experts e of w_e *
    (act(x G_e) * (x U_e)) @ D_e, routed on the device from logits [R, E] as route routes them. x [R, H] or [H]
    torch (rounded to bf16), or a bf16 TILE ttnn tensor [1, 1, R, H] with ttnn logits [1, 1, R, E] float32 TILE.
    experts: pack's result. act: "silu" (SwiGLU), "gelu_tanh" (GeGLU) or "swiglu_oai" (gpt-oss's clamped SwiGLU).
    fidelity: "lofi", "hifi2", "hifi3" or "hifi4". One row runs the decode ops, 2 to 32 rows the rows ops, more rows
    the grouped ops (each chosen expert read once for the chunk). k at most 16. Returns y bf16 (torch for torch x,
    else ttnn)."""
    if act not in _ACTS:
        raise ValueError(f"moe: act {act!r}, not one of {_ACTS}")
    if not 1 <= k <= 16:
        raise ValueError(f"moe: k {k}, not 1 to 16")
    ttnn, m8 = _ttnn(), _moe8()
    device = _device_of(experts)
    H = experts["H"]
    to_torch = isinstance(x, torch.Tensor)
    if to_torch:
        x2 = x.reshape(-1, x.shape[-1])
        R = x2.shape[0]
        if x2.shape[-1] != H:
            raise ValueError(f"moe: x [..., {x2.shape[-1]}] against experts of H {H}")
        tx = ttnn.from_torch(x2.reshape(1, 1, R, H).to(torch.bfloat16), dtype=ttnn.bfloat16,
                             layout=ttnn.TILE_LAYOUT, device=device,
                             memory_config=ttnn.L1_MEMORY_CONFIG if R == 1 else ttnn.DRAM_MEMORY_CONFIG)
    else:
        tx, R = x, x.shape[-2]
    tl, made_l = _logits_in(logits, device)
    if tl.shape[-2] != R:
        raise ValueError(f"moe: {R} rows of x and {tl.shape[-2]} rows of logits")
    E = tl.shape[-1]
    kw = _route_kw(kind, bias, scale, norm, groups, device, E)
    tmp = []
    if R <= TILE:
        tid, twt = _buffers(device, R, k)
        m8.route(tl, tid, twt, k, **kw)
        if R == 1:
            th = m8.gate_up(tx, experts, tid, twt, k, act=act, fidelity=fidelity)
            ty = m8.down(th, experts, tid, k, fidelity=fidelity)
        else:
            th = m8.gate_up_rows(tx, experts, tid, twt, k, R, act=act, fidelity=fidelity)
            ty = m8.down_rows(th, experts, tid, k, R, fidelity=fidelity)
        tmp += [tid, twt, th]
    else:
        ty, _ = _grouped().moe(tx, experts, tl, k, act=act, fidelity=fidelity, route_kw=kw)
    if "bias" in kw and isinstance(bias, torch.Tensor):
        tmp.append(kw["bias"])
    if made_l:
        tmp.append(tl)
    for t in tmp:
        ttnn.deallocate(t)
    if not to_torch:
        if ty.shape[-2] != R:  # the rows ops' y has 32 rows
            ys = ttnn.slice(ty, [0, 0, 0, 0], [1, 1, R, H])
            ttnn.deallocate(ty)
            ty = ys
        return ty
    ttnn.deallocate(tx)
    y = ttnn.to_torch(ty).to(torch.bfloat16).reshape(-1, H)[:R]
    ttnn.deallocate(ty)
    return y.reshape(*x.shape[:-1], H)


def reference(
    x: torch.Tensor,
    gate_up: torch.Tensor,
    down: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    act: str = "silu",
    gu_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The float64 reference of moe for given routing: y [R, H], row r the sum over s of weights[r, s] * (act(x_r G)
    * (x_r U)) @ D of expert ids[r, s], with x rounded to bf16 and the experts as given (pack's [up | gate] gate_up,
    and down; on the BFP4_b grid for an exact comparison)."""
    x2 = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).float()
    return _moe8().reference_rows(x2, gate_up, down, ids.tolist(), weights.float(), act, gu_bias)


def route_reference(
    logits: torch.Tensor,
    k: int,
    *,
    kind: str = "softmax",
    bias: Optional[torch.Tensor] = None,
    scale: float = 1.0,
    norm: bool = True,
    groups: Optional[Tuple[int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """route on the host in float64: (ids [R, k] int64, weights [R, k] float64)."""
    return _moe8().route_reference(logits.reshape(-1, logits.shape[-1]), k, kind, bias, scale, norm, groups)
