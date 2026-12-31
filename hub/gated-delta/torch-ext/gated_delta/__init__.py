# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""gated-delta: linear-attention, KDA, causal conv1d and Mamba-2 kernels for Tenstorrent Tensix devices.

Wraps the `gated_delta` package of tensix-kernels: chunked prefill (`gated_delta_rule`), multi-row speculative verify
(`gated_delta_verify`), single-row decode (`gated_delta_decode`), causal conv1d (`gated_conv_step`, `prefill_conv`,
`prefill_gates`), speculative slot commit (`commit`), chunked Mamba-2 scan (`mamba2_scan`), and
`Mamba2Mixer`.

ttnn (0.85.0) is imported at the first call. The device kernels (`_tensix_kernels/gated_delta/kernels/`) are compiled
by tt-metal's JIT at their first call.
"""

__all__ = [
    "Mamba2Mixer",
    "close_device",
    "commit",
    "gated_conv_step",
    "gated_delta_decode",
    "gated_delta_rule",
    "gated_delta_verify",
    "mamba2_scan",
    "open_device",
    "prefill_conv",
    "prefill_gates",
    "reference",
]


def _ttnn():
    import ttnn

    return ttnn


def _scan():
    from ._tensix_kernels.gated_delta import gdn_scan

    return gdn_scan


def _verify():
    from ._tensix_kernels.gated_delta import gdn_verify

    return gdn_verify


def _decode():
    from ._tensix_kernels.gated_delta import gdn_decode

    return gdn_decode


def _conv():
    from ._tensix_kernels.gated_delta import gdn_conv

    return gdn_conv


def _pconv():
    from ._tensix_kernels.gated_delta import gdn_pconv

    return gdn_pconv


def _commit():
    from ._tensix_kernels.gated_delta import gdn_commit

    return gdn_commit


def _mamba2():
    from ._tensix_kernels.gated_delta import mamba2

    return mamba2


def mamba2_scan(*args, **kwargs):
    """Chunked Mamba-2 scan returning prompt outputs and the final recurrent state."""
    from ._tensix_kernels.gated_delta.mamba2_scan import mamba2_scan as scan

    return scan(*args, **kwargs)


def open_device(device_id: int = 0):
    """A Tensix device (ttnn.open_device), a card or ttsim."""
    return _ttnn().open_device(device_id=device_id)


def close_device(device) -> None:
    """Close a device opened with open_device."""
    _ttnn().close_device(device)


def gated_delta_rule(*args, **kwargs):
    """Chunked prefill gated delta rule (gdn_scan.gated_delta_rule)."""
    return _scan().gated_delta_rule(*args, **kwargs)


def gated_delta_verify(*args, **kwargs):
    """Recurrent verify step for 1 to 32 rows with optional state slots and folded conv (gdn_verify.gated_delta_verify)."""
    return _verify().gated_delta_verify(*args, **kwargs)


def gated_delta_decode(*args, **kwargs):
    """Single-row recurrent decode step (gdn_decode.gated_delta_decode)."""
    return _decode().gated_delta_decode(*args, **kwargs)


def gated_conv_step(*args, **kwargs):
    """Causal 1-D depthwise convolution step with in-place rolling state (gdn_conv.gated_conv_step)."""
    return _conv().gated_conv_step(*args, **kwargs)


def prefill_conv(*args, **kwargs):
    """Prompt causal 1-D depthwise convolution with rolling state update (gdn_pconv.prefill_conv)."""
    return _pconv().prefill_conv(*args, **kwargs)


def prefill_gates(*args, **kwargs):
    """Prompt gate preparation for gated delta layers (gdn_pconv.prefill_gates)."""
    return _pconv().prefill_gates(*args, **kwargs)


def commit(*args, **kwargs):
    """Commit accepted speculative state slots into recurrent states (gdn_commit.commit)."""
    return _commit().commit(*args, **kwargs)


def Mamba2Mixer(*args, **kwargs):
    """Construct a full Mamba-2 mixer on the device (mamba2.Mamba2Mixer)."""
    return _mamba2().Mamba2Mixer(*args, **kwargs)


def reference(*args, **kwargs):
    """Float64 PyTorch recurrent reference (gdn_scan.torch_recurrent)."""
    return _scan().torch_recurrent(*args, **kwargs)
