# SPDX-FileCopyrightText: Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# SPDX-License-Identifier: Apache-2.0

"""Exercise chunk boundaries, validity, and descriptor reuse against the sequential recurrence."""

import argparse
import os
from pathlib import Path
import sys

import torch
import ttnn

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gdn_conv
import gdn_pconv as conv
import gdn_verify
import mamba2_scan as scan


LENGTHS = (1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 127, 128, 129, 511, 512, 513)


def host(x):
    dtype = ttnn.float32 if x.dtype == torch.float32 else ttnn.bfloat16
    return ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT)


def put(device, x, poisoned=False):
    if poisoned and x.shape[-2] % 32:
        rows = x.shape[-2]
        padded = torch.nn.functional.pad(x, (0, 0, 0, 32 - rows % 32), value=float("nan"))
        t = ttnn.to_device(host(padded), device, ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.reshape(t, ttnn.Shape(x.shape), ttnn.Shape(t.padded_shape))
    return ttnn.to_device(host(x), device, ttnn.DRAM_MEMORY_CONFIG)


def close(label, actual, expected, tolerance):
    a, b = actual.double().flatten(), expected.double().flatten()
    assert torch.isfinite(a).all(), label
    error = (a - b).norm() / b.norm().clamp_min(1e-30)
    pcc = torch.nn.functional.cosine_similarity(a - a.mean(), b - b.mean(), dim=0)
    assert error <= tolerance and pcc >= 0.9999, (label, error.item(), pcc.item())


def check_destinations(device):
    generator = torch.Generator().manual_seed(329)

    def random(shape):
        return (torch.randn(shape, generator=generator) * 0.1).bfloat16()

    def alias(tensor):
        view = ttnn.reshape(tensor, tensor.shape)
        assert view is not tensor and view.buffer_address() == tensor.buffer_address()
        return view

    def refused(call, *args, **kwargs):
        try:
            call(*args, **kwargs)
        except ValueError as error:
            assert "aliases" in str(error), error
        else:
            raise AssertionError("accepted an output alias")

    x, b, c = [put(device, random((1, 128, 128))) for _ in range(3)]
    dt = put(device, random((1, 128, 2)))
    opts = dict(
        num_heads=1, num_v_heads=2, head_k_dim=128, head_v_dim=64,
        raw_gates=([-0.2, -0.5], [-2.0, -2.5]), ssm_d=[0.3, 0.4],
    )
    refused(scan.mamba2_scan, x, b, c, dt, out=alias(b), **opts)
    state = put(device, random((1, 2, 128, 64)).float())
    y, expected = scan.mamba2_scan(x, b, c, dt, state, **opts)
    actual, final = scan.mamba2_scan(x, b, c, dt, state, out_state=alias(state), **opts)
    for a, ref in ((actual, y), (final, expected)):
        torch.testing.assert_close(ttnn.to_torch(a), ttnn.to_torch(ref), atol=0, rtol=0)

    channels = 192
    taps = [host(random((1, 1, channels))) for _ in range(4)]
    raw = random((1, 65, channels))
    padded = put(device, torch.nn.functional.pad(raw, (0, 32)))
    pitched = ttnn.reshape(padded, ttnn.Shape(raw.shape), padded.padded_shape)
    history = put(device, random((1, 3, channels)))
    legacy = dict(channels=channels, q_dim=64, k_dim=64)
    expect = conv.prefill_conv(put(device, raw), history, taps, **legacy)
    result = conv.prefill_conv(pitched, history, taps, **legacy)
    for a, ref in zip(result, expect, strict=True):
        assert torch.equal(ttnn.to_torch(a).view(torch.int16), ttnn.to_torch(ref).view(torch.int16))

    xd = put(device, raw)
    opts = dict(channels=channels, fp32_acc=True, split_state=False)
    refused(conv.prefill_conv, xd, history, taps, out=alias(xd), **opts)
    y, expected = conv.prefill_conv(xd, history, taps, **opts)
    actual, final = conv.prefill_conv(xd, history, taps, out_state=alias(history), **opts)
    for a, ref in ((actual, y), (final, expected)):
        assert torch.equal(ttnn.to_torch(a).view(torch.int16), ttnn.to_torch(ref).view(torch.int16))
    print("Aliased outputs refused, in-place state and pitched legacy host taps checked", flush=True)


def run(device, width, *, quick=False, trace=False):
    heads, n = 2, 32
    inner, channels = heads * width, heads * width + 2 * n
    generator = torch.Generator().manual_seed(242513 + width)

    def random(shape):
        return (torch.randn(shape, generator=generator) * 0.2).bfloat16()

    filters = [random((1, 1, channels)) for _ in range(4)]
    bias = random((1, 1, channels))
    taps = [put(device, w) for w in filters]
    bias_d = put(device, bias)
    convolution_constants = ttnn.to_device(conv.convolution_constants(), device)
    replica = ttnn.to_device(conv.convolution_weights(filters, bias), device)
    chunk = 64
    masks = ttnn.to_device(scan.scan_constants(chunk), device)
    a = torch.tensor([-0.08, -0.25])
    skip = torch.tensor([0.25, 0.5])
    normal_bias = torch.tensor([-2.5, -2.0])

    def recurrent_pair(history, state, tokens):
        raw = put(device, tokens[0])
        h = put(device, history)
        s = put(device, state)
        raw_host = [host(x) for x in tokens]
        h_host, s_host = host(history), host(state)

        def decode():
            co = gdn_conv.gated_conv_step(raw, h, taps, bias_d, channels=channels, x_col=0)
            return gdn_verify.gated_delta_verify(
                co, raw, raw, s, None, num_heads=1, num_v_heads=heads,
                head_k_dim=n, head_v_dim=width, cols=((inner + n) // 32, inner // 32, 0),
                a_col=channels, b_col=channels, raw_gates=(a.tolist(), normal_bias.tolist()),
                ssm_d=skip.tolist(), out_dtype=ttnn.float32,
            )

        expected = []
        for value in raw_host:
            ttnn.copy_host_to_device_tensor(value, raw)
            y = decode()
            expected.append(tuple(ttnn.to_torch(t) for t in (y, h, s)))
            ttnn.deallocate(y)
        if trace:
            tid = ttnn.begin_trace_capture(device, cq_id=0)
            try:
                captured = decode()
            finally:
                ttnn.end_trace_capture(device, tid, cq_id=0)
            try:
                ttnn.copy_host_to_device_tensor(h_host, h)
                ttnn.copy_host_to_device_tensor(s_host, s)
                for value, reference in zip(raw_host, expected, strict=True):
                    ttnn.copy_host_to_device_tensor(value, raw)
                    ttnn.execute_trace(device, tid, cq_id=0, blocking=True)
                    for t, want in zip((captured, h, s), reference, strict=True):
                        torch.testing.assert_close(ttnn.to_torch(t), want, rtol=0, atol=0)
            finally:
                ttnn.release_trace(device, tid)

    def apply(raw, history, state, *, floor, dt_bias, new_a=a, depth=0):
        xd = put(device, raw, poisoned=True)
        sh = put(device, history, poisoned=True) if history is not None else None
        ss = put(device, state) if state is not None else None
        before_conv = device.num_program_cache_entries()
        convolved, sh_out = conv.prefill_conv(
            xd, sh, taps, channels=channels, bias=bias_d, fp32_acc=True, split_state=False,
            replica=replica, kernel_constants=convolution_constants,
        )
        kw = dict(
            num_heads=1, num_v_heads=heads, head_k_dim=n, head_v_dim=width,
            b_col=inner // 32, c_col=(inner + n) // 32, dt_col=channels,
            raw_gates=(new_a, dt_bias), ssm_d=skip, ssm_floor=floor,
            chunk=chunk, out_dtype=ttnn.float32, constants=masks,
        )
        old_entries = device.num_program_cache_entries()
        out, ss_out = scan.mamba2_scan(convolved, convolved, convolved, xd, ss, **kw)
        cache_growth = old_entries - before_conv, device.num_program_cache_entries() - old_entries
        observed = ttnn.to_torch(convolved)
        initial = torch.zeros(1, 3, channels, dtype=torch.bfloat16) if history is None else history
        wind = torch.cat((initial, raw[..., :channels]), dim=-2)
        rows = raw.shape[-2]
        conv32 = bias.float()
        for i, w in enumerate(filters):
            conv32 = conv32 + wind[:, i : i + rows].float() * w.float()
        close(("convolution", rows, depth), observed, torch.nn.functional.silu(conv32), 0.005)
        sh_next = ttnn.to_torch(sh_out)
        assert torch.equal(sh_next.view(torch.int16), wind[:, -3:].view(torch.int16)), rows
        x, b, c = observed.split([inner, n, n], -1)
        y, ref_state = scan.torch_recurrent(
            x.reshape(1, rows, heads, width), b.unsqueeze(-2), c.unsqueeze(-2),
            raw[..., channels:], new_a, dt_bias, skip, state, dt_floor=floor or 0.0,
        )
        got_state = ttnn.to_torch(ss_out)
        close(("scan output", rows, depth), ttnn.to_torch(out), y, 0.006)
        close(("scan state", rows, depth), got_state, ref_state, 0.005)
        return sh_next, got_state, cache_growth

    lengths = (1, 2, 65, 66) if quick else LENGTHS
    for rows in lengths:
        prompt = random((1, rows, channels + heads))
        fresh = apply(prompt, None, None, floor=0.0, dt_bias=normal_bias)
        next_prompt = random((1, rows, channels + heads))
        second = apply(next_prompt, None, None, floor=0.0, dt_bias=normal_bias)
        carried = apply(next_prompt, *fresh[:2], floor=0.0, dt_bias=normal_bias)
        for h, s, _ in (fresh, second, carried):
            raw_decode = [random((1, 1, channels + heads)) for _ in range(2)]
            if width == 64:
                recurrent_pair(h, s, raw_decode)
            else:
                for depth, rd in enumerate(raw_decode, 1):
                    h, s, _ = apply(rd, h, s, floor=0.0, dt_bias=normal_bias, depth=depth)
        mode = "eager and traced recurrent" if trace and width == 64 else "two single rows"
        print(f"width={width} rows={rows} zero, carried, second prompt, {mode}", flush=True)

    if not quick:
        # Use the runner's prompt block sizes so the long half-tile case fits worker L1.
        block_rows = 256 if width == 80 else 128
        for rows in (4095, 4096, 4097):
            projection = random((1, rows, channels + heads))
            h = s = None
            for block in projection.split(block_rows, dim=-2):
                h, s, _ = apply(block, h, s, floor=0.0, dt_bias=normal_bias)
            if width == 64:
                recurrent_pair(h, s, [random((1, 1, channels + heads)) for _ in range(2)])
            print(f"width={width} rows={rows} carried through prompt blocks", flush=True)

    # A positive host floor that encodes to zero still consumes the validity pages.
    h, s, _ = apply(random((1, 65, channels + heads)), None, None, floor=1e-50, dt_bias=normal_bias)
    large_bias = torch.tensor([10001.0, 10001.0])
    apply(random((1, 65, channels + heads)), h, s, floor=0.0, dt_bias=large_bias)
    apply(random((1, 65, channels + heads)), h, s, floor=0.001, dt_bias=normal_bias)
    _, _, growth = apply(random((1, 66, channels + heads)), h, s, floor=0.001, dt_bias=normal_bias + 1)
    assert growth == (0, 0), "The convolution and scan must reuse programs at the same physical pitch"

    # The first log decay is -1e8 and must not erase the two later local sums.
    raw = random((1, 3, channels + heads))
    raw[..., channels:] = torch.tensor([1e8, 1.0, 1.0]).reshape(1, 3, 1).bfloat16()
    apply(raw, h, s, floor=0.0, dt_bias=torch.zeros_like(normal_bias), new_a=-torch.ones_like(a))
    print(f"width={width} floor encoding, large bias, local log sums and cache rebinding", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--trace", action="store_true", help="Check recurrent decode replay in fast dispatch")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.trace and os.environ.get("TT_METAL_SLOW_DISPATCH_MODE") is not None:
        raise ValueError("trace testing requires fast dispatch")
    device = ttnn.open_device(device_id=0, trace_region_size=(4 << 20) if args.trace else 0)
    try:
        device.enable_program_cache()
        check_destinations(device)
        for width in (64, 80):
            run(device, width, quick=args.quick, trace=args.trace)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
