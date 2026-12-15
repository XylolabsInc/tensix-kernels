# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""attention-prep-grouped: decode attention head preparation, KV cache write and gated join for Tenstorrent Tensix.

Wraps the `attention` package of tensix-kernels:
- `attention_prep` and `gated_join`: single-dispatch Q/K RMSNorm, RoPE, head split, KV cache write and gated output
  join for 1 to 4 decode rows.
- `attention_prep_grouped` and `gated_join_grouped`: single-launch multi-group preparation and join over per-group
  1-head paged caches.
- `attn_prep_kv`: fused Q/K prep with direct DRAM Q output and direct BFP8 paged KV cache update.
- `pack_sinks` and `paged_sdpa_sink_decode`: single-dispatch paged GQA decode SDPA with optional per-head sinks and
  sliding-window masking.

ttnn (0.83.0) is imported at the first call. The device kernels (`_tensix_kernels/attention/kernels/`) are compiled
by tt-metal's JIT at their first call.
"""

__all__ = [
    "attention_prep",
    "attention_prep_grouped",
    "attn_prep_kv",
    "close_device",
    "gated_join",
    "gated_join_grouped",
    "open_device",
    "pack_sinks",
    "paged_sdpa_sink_decode",
]


def _ttnn():
    import ttnn

    return ttnn


def _prep():
    from ._tensix_kernels.attention import prep

    return prep


def _prep_kv():
    from ._tensix_kernels.attention import prep_kv

    return prep_kv


def _sdpa_sink():
    from ._tensix_kernels.attention import sdpa_sink

    return sdpa_sink


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def attention_prep(*args, **kwargs):
    """Decode-step head split, optional Q/K RMSNorm, RoPE, gate split and KV cache write (attention.prep.attention_prep)."""
    return _prep().attention_prep(*args, **kwargs)


def gated_join(*args, **kwargs):
    """Join attention head outputs into [1, 1, T, H * D] with optional sigmoid gate (attention.prep.gated_join)."""
    return _prep().gated_join(*args, **kwargs)


def attention_prep_grouped(*args, **kwargs):
    """Single-launch multi-group Q/K/V prep and paged KV cache update across G groups (attention.prep.attention_prep_grouped)."""
    return _prep().attention_prep_grouped(*args, **kwargs)


def gated_join_grouped(*args, **kwargs):
    """Join G per-group decode SDPA outputs into [1, 1, 1, H * D] in one launch (attention.prep.gated_join_grouped)."""
    return _prep().gated_join_grouped(*args, **kwargs)


def attn_prep_kv(*args, **kwargs):
    """Fused Q/K prep with direct DRAM Q output and direct BFP8 paged KV cache write (attention.prep_kv.attn_prep_kv)."""
    return _prep_kv().attn_prep_kv(*args, **kwargs)


def pack_sinks(*args, **kwargs):
    """Pack per-head attention sinks into float32 TILE layout for paged_sdpa_sink_decode (attention.sdpa_sink.pack_sinks)."""
    return _sdpa_sink().pack_sinks(*args, **kwargs)


def paged_sdpa_sink_decode(*args, **kwargs):
    """Single-dispatch paged GQA decode SDPA with optional per-head sinks and sliding window (attention.sdpa_sink.paged_sdpa_sink_decode)."""
    return _sdpa_sink().paged_sdpa_sink_decode(*args, **kwargs)
