# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Device tests for the ple/ package: INT2-b32 and BFP4 gather (hash_mode=False/True, single/two-tensor, OOB zeroing),
fused PLE gate + 12-step dilated-conv ring decode against float64 reference, and tok_advance_ring wraparound."""

import math
import sys
from pathlib import Path

import pytest
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import device as dev
from ple import (
    PleTable,
    advance,
    dequant_ple_int2_b32_sym,
    history,
    ngram_row_ids,
    pack_ple_bfp4_pages,
    pack_ple_int2_b32_sym,
    pack_ple_int2_pages,
    ple_conv_ring_add_fused,
    ple_gate_fused,
    ple_gather_int2,
    unpack_ple_bfp4_pages,
)


def pcc(a, b):
    a = a.to(torch.float64).reshape(-1)
    b = b.to(torch.float64).reshape(-1)
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-30))


def rel_l2(a, b):
    a = a.to(torch.float64).reshape(-1)
    b = b.to(torch.float64).reshape(-1)
    return float((a - b).norm() / (b.norm() + 1e-30))


def check_finite(t, label):
    f = t.to(torch.float32)
    assert torch.isfinite(f).all(), f"{label}: NaN/Inf detected"


def to_tile_dev(device, x, mem=None):
    return ttnn.from_torch(
        x.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if mem is None else mem,
    )


def ref_rms_norm(x, gamma, eps):
    x64 = x.to(torch.float64)
    g64 = gamma.to(torch.float64)
    inv = torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + eps)
    return x64 * inv * g64


def ref_ple_gate(key_flat, hyper, gamma_key, gamma_query, eps=1e-6):
    h = hyper.shape[-1]
    k = key_flat.reshape(4, h)
    q = hyper.reshape(4, h)
    gk = gamma_key.reshape(-1, h)
    gq = gamma_query.reshape(-1, h)
    kn = ref_rms_norm(k, gk, eps)
    qn = ref_rms_norm(q, gq, eps)
    g = (kn * qn).sum(dim=-1) / math.sqrt(h)
    signed_sqrt = torch.sign(g) * torch.sqrt(torch.clamp(g.abs(), min=1e-6))
    return torch.sigmoid(signed_sqrt).reshape(4, 1)


def ref_ple_conv_ring_step(hyper, val_row, sig_g, gamma_conv, conv_taps, ring_list, eps=1e-6):
    h = hyper.shape[-1]
    gated = sig_g.to(torch.float64).reshape(4, 1) @ val_row.to(torch.float64).reshape(1, h)
    gn = ref_rms_norm(gated, gamma_conv.reshape(-1, h), eps)
    conv = (
        conv_taps[0].to(torch.float64).reshape(4, h) * ring_list[0]
        + conv_taps[1].to(torch.float64).reshape(4, h) * ring_list[3]
        + conv_taps[2].to(torch.float64).reshape(4, h) * ring_list[6]
        + conv_taps[3].to(torch.float64).reshape(4, h) * gn
    )
    hyper_out = hyper.to(torch.float64).reshape(4, h) + gated + torch.nn.functional.silu(conv)
    next_ring = ring_list[1:] + [gn]
    return hyper_out, next_ring


def make_single_bank_sharded(device, pages_i32, bank_id):
    n_pages = pages_i32.shape[0]
    dg = device.dram_grid_size()
    coord = ttnn.CoreCoord(bank_id % dg.x, bank_id // dg.x)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(coord, coord)})
    spec = ttnn.ShardSpec(grid, (n_pages, pages_i32.shape[1]), ttnn.ShardOrientation.ROW_MAJOR)
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.DRAM, spec)
    return ttnn.from_torch(
        pages_i32, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc
    )


def int2_table(w):
    """(the table as the device should return it, a function that packs rows [start, stop) into pages)"""
    packed, scales = pack_ple_int2_b32_sym(w)
    return dequant_ple_int2_b32_sym(packed, scales), lambda a, b: pack_ple_int2_pages(
        packed[a:b], scales[a:b]
    )


def bfp4_table(w):
    w = w.clone()
    w[3] = 0
    w[5, :16] = torch.tensor([2.0**-126 * (1 + i % 2) for i in range(16)]).to(torch.bfloat16)
    pages = pack_ple_bfp4_pages(w)
    ref = unpack_ple_bfp4_pages(pages, w.shape[0])
    assert torch.equal(pack_ple_bfp4_pages(ref), pages) and not ref[3].any()
    big = w.float().reshape(-1, 16).abs().amax(1, keepdim=True)
    assert ((ref.float() - w.float()).reshape(-1, 16).abs() <= big / 4).all()
    return ref, lambda a, b: pack_ple_bfp4_pages(w[a:b])


@pytest.mark.parametrize("bits", [2, 4])
def test_ple_gather(device, bits):
    torch.manual_seed(11)
    total_rows = 200  # non-multiple of 16 to test partial final page
    w = (torch.randn(total_rows, 128) * 0.75).to(torch.bfloat16)
    ref_table, pack = {2: int2_table, 4: bfp4_table}[bits](w)
    pages_all = pack(0, total_rows)

    # 1. Single-tensor interleaved DRAM, hash_mode=False, multi-token S=5 + OOB IDs.
    dram_all = ttnn.from_torch(
        pages_all,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    table_single = PleTable(device, dram_all, total_rows, bits=bits)

    seq_len = 5
    ids_host = torch.randint(0, total_rows, (seq_len, 16), dtype=torch.int64)
    # Inject out-of-range IDs (exact boundary total_rows and large IDs).
    ids_host[0, 3] = total_rows
    ids_host[2, 0] = total_rows + 17
    ids_host[4, 15] = 0x7FFFFFFF

    ids_dev = ttnn.from_torch(
        ids_host.to(torch.int32).reshape(1, 1, seq_len, 16),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    emb_tile = ple_gather_int2(
        table_single, ids_dev, seq_len=seq_len, hash_mode=False, to_tile=True
    )
    emb_rm = ple_gather_int2(table_single, ids_dev, seq_len=seq_len, hash_mode=False, to_tile=False)
    got_tile = ttnn.to_torch(emb_tile).reshape(seq_len, 2048)
    got_rm = ttnn.to_torch(emb_rm).reshape(seq_len, 2048)

    expected = torch.zeros((seq_len, 16, 128), dtype=torch.bfloat16)
    for t in range(seq_len):
        for h in range(16):
            rid = int(ids_host[t, h])
            if rid < total_rows:
                expected[t, h] = ref_table[rid]
    expected = expected.reshape(seq_len, 2048)

    assert torch.equal(got_rm.view(torch.uint16), expected.view(torch.uint16)), (
        "single-tensor RM bit mismatch"
    )
    assert torch.equal(got_tile.view(torch.uint16), expected.view(torch.uint16)), (
        "single-tensor TILE bit mismatch"
    )
    print("  [PASS] ple_gather_int2 single-tensor hash_mode=False (S=5 + OOB zeroing): BIT-EXACT")

    # 2. Two-tensor bank-separated split (sharded_pages on bank_id + dram_pages) + hash_mode=True.
    sharded_rows = (
        80  # 5 pages in single-bank HEIGHT_SHARDED, remaining 120 rows in interleaved DRAM
    )
    bank_id = min(1, dev.dram_banks(device) - 1)
    pages_sharded = pack(0, sharded_rows)
    pages_dram = pack(sharded_rows, total_rows)
    sharded_dev = make_single_bank_sharded(device, pages_sharded, bank_id)
    dram_rest = ttnn.from_torch(
        pages_dram,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    mults = [2654435761, -7046029254386353131, 6364136223846793005]
    vocabs = [11, 13, 17, 19, 23, 29, 31, 37, 13, 17, 19, 23, 29, 31, 37, 41]
    offsets = [0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132, 144, 156, 168, 170]
    eos = 2
    table_split = PleTable(
        device,
        dram_rest,
        total_rows,
        sharded_pages=sharded_dev,
        sharded_rows=sharded_rows,
        sharded_bank_id=bank_id,
        meta=(mults, vocabs, offsets),
        eos_token_id=eos,
        bits=bits,
    )

    # First verify hash_mode=False on the split table with the same mixed IDs.
    got_split = ttnn.to_torch(
        ple_gather_int2(table_split, ids_dev, seq_len=seq_len, hash_mode=False, to_tile=False)
    ).reshape(seq_len, 2048)
    assert torch.equal(got_split.view(torch.uint16), expected.view(torch.uint16)), (
        "two-tensor hash_mode=False mismatch"
    )
    print("  [PASS] ple_gather_int2 two-tensor sharded+dram hash_mode=False: BIT-EXACT")

    # Verify hash_mode=True across 8 sequential tokens including EOS reset and persistent out_buf reuse.
    seq_tokens = [42, 17, 99, eos, 5, 1001, eos, eos, 77]
    ref_ids, _ = ngram_row_ids(seq_tokens, mults, vocabs, offsets, eos_token_id=eos)
    out_buf = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, 2048]),
        ttnn.bfloat16,
        ttnn.ROW_MAJOR_LAYOUT,
        device,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    for step, tok in enumerate(seq_tokens):
        tok_dev = ttnn.from_torch(
            torch.tensor([[tok]], dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        emb = ple_gather_int2(
            table_split, tok_dev, seq_len=1, hash_mode=True, to_tile=True, out_buf=out_buf
        )
        got = ttnn.to_torch(emb).reshape(2048)
        exp_row = torch.zeros((16, 128), dtype=torch.bfloat16)
        for h in range(16):
            rid = int(ref_ids[step, h])
            if rid < total_rows:
                exp_row[h] = ref_table[rid]
        exp_row = exp_row.reshape(2048)
        assert torch.equal(got.view(torch.uint16), exp_row.view(torch.uint16)), (
            f"hash_mode=True mismatch at step {step} (tok={tok})"
        )
    print(
        f"  [PASS] ple_gather_int2 two-tensor hash_mode=True ({len(seq_tokens)} steps incl. EOS): BIT-EXACT"
    )


def test_ple_fused_12_steps(device):
    torch.manual_seed(23)
    eps = 1e-6

    for dim in (512, 2048):
        gk = (0.8 + 0.4 * torch.rand(1, 1, 4, dim)).to(torch.bfloat16)
        gq = (0.8 + 0.4 * torch.rand(1, 1, 4, dim)).to(torch.bfloat16)
        gc = (0.8 + 0.4 * torch.rand(1, 1, 4, dim)).to(torch.bfloat16)
        taps_h = [(torch.randn(1, 1, 4, dim) * 0.3).to(torch.bfloat16) for _ in range(4)]

        gk_d = to_tile_dev(device, gk)
        gq_d = to_tile_dev(device, gq)
        gc_d = to_tile_dev(device, gc)
        taps_d = [to_tile_dev(device, t) for t in taps_h]

        ring_ref = [torch.zeros(4, dim, dtype=torch.float64) for _ in range(9)]
        ring_d = [to_tile_dev(device, torch.zeros(1, 1, 4, dim)) for _ in range(9)]

        hyper_h = (torch.randn(1, 1, 4, dim) * 0.5).to(torch.bfloat16)
        hyper_ref = hyper_h.to(torch.float64).reshape(4, dim)
        hyper_d = to_tile_dev(device, hyper_h, mem=ttnn.L1_MEMORY_CONFIG)

        sigs_got, sigs_ref = [], []
        worst_gate_rel = 0.0
        worst_out_pcc, worst_out_rel = 1.0, 0.0

        steps = 12
        for step in range(steps):
            key_flat_h = (torch.randn(1, 1, 1, 4 * dim) * 0.6).to(torch.bfloat16)
            val_row_h = (torch.randn(1, 1, 1, dim) * 0.6).to(torch.bfloat16)
            key_flat_d = to_tile_dev(device, key_flat_h)
            val_row_d = to_tile_dev(device, val_row_h)

            sig_d = ple_gate_fused(key_flat_d, hyper_d, gk_d, gq_d, eps=eps)
            sig_got = ttnn.to_torch(sig_d).reshape(4, 1)
            sig_ref = ref_ple_gate(key_flat_h, hyper_ref.reshape(1, 1, 4, dim), gk, gq, eps=eps)
            check_finite(sig_got, f"sig_g H={dim} step={step}")

            sigs_got.append(sig_got)
            sigs_ref.append(sig_ref)
            worst_gate_rel = max(worst_gate_rel, rel_l2(sig_got, sig_ref))

            hyper_next_d = ple_conv_ring_add_fused(
                hyper_d, val_row_d, sig_d, gc_d, taps_d, ring_d, eps=eps
            )
            out_got = ttnn.to_torch(hyper_next_d).reshape(4, dim)
            out_ref, ring_ref = ref_ple_conv_ring_step(
                hyper_ref, val_row_h, sig_ref, gc, taps_h, ring_ref, eps=eps
            )
            check_finite(out_got, f"hyper_out H={dim} step={step}")

            op, orel = pcc(out_got, out_ref), rel_l2(out_got, out_ref)
            worst_out_pcc = min(worst_out_pcc, op)
            worst_out_rel = max(worst_out_rel, orel)

            ttnn.deallocate(key_flat_d)
            ttnn.deallocate(val_row_d)
            ttnn.deallocate(sig_d)
            ttnn.deallocate(hyper_d)
            hyper_d = hyper_next_d
            hyper_ref = out_ref

        gate_pcc = pcc(torch.cat(sigs_got), torch.cat(sigs_ref))
        # Also verify the final ring state matches the float64 ring reference across all 9 slots.
        worst_ring_pcc = 1.0
        for slot in range(9):
            r_got = ttnn.to_torch(ring_d[slot]).reshape(4, dim)
            check_finite(r_got, f"ring[{slot}] H={dim}")
            worst_ring_pcc = min(worst_ring_pcc, pcc(r_got, ring_ref[slot]))

        print(
            f"  [PASS] ple_gate_fused + ple_conv_ring_add_fused H={dim} ({steps} steps): "
            f"gate PCC={gate_pcc:.6f} rel<={worst_gate_rel:.4%}, "
            f"out PCC>={worst_out_pcc:.6f} rel<={worst_out_rel:.4%}, ring PCC>={worst_ring_pcc:.6f}"
        )
        assert gate_pcc >= 0.9999 and worst_gate_rel <= 0.01, (
            dim,
            gate_pcc,
            worst_gate_rel,
        )
        assert worst_out_pcc >= 0.9999 and worst_out_rel <= 0.01, (
            dim,
            worst_out_pcc,
            worst_out_rel,
        )
        assert worst_ring_pcc >= 0.9999, (dim, worst_ring_pcc)


def test_tok_advance_ring(device):
    rows = 32
    limit = 210
    hist = history(device, rows)

    def mk_u32(val, shape=(1, 1)):
        t = torch.zeros(shape, dtype=torch.int32)
        t.reshape(-1)[0] = val
        return ttnn.from_torch(
            t,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def mk_i32(val, shape=(1, 1)):
        t = torch.zeros(shape, dtype=torch.int32)
        t.reshape(-1)[0] = val
        return ttnn.from_torch(
            t,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    pos = mk_i32(0)
    pos_u = mk_u32(0)
    tok = mk_u32(0)
    pick_buf = mk_u32(0, shape=(1, 1, 32, 32))

    ref_hist = [0] * rows
    # Run 210 steps: first 105 with pick=None (reading tok), next 105 with pick tensor (updating tok + hist).
    for step in range(limit):
        token_val = 1000 + step * 7
        if step < 105:
            old_tok = tok
            tok = mk_u32(token_val)
            ttnn.deallocate(old_tok)
            advance(pos, pos_u, tok, hist, limit)
        else:
            old_pick = pick_buf
            pick_buf = mk_u32(token_val, shape=(1, 1, 32, 32))
            ttnn.deallocate(old_pick)
            advance(pos, pos_u, tok, hist, limit, pick=pick_buf)
        ref_hist[(step + 1) % rows] = token_val

    got_p = int(ttnn.to_torch(pos).reshape(-1)[0].item())
    got_pu = int(ttnn.to_torch(pos_u).reshape(-1)[0].item()) & 0xFFFFFFFF
    got_tok = int(ttnn.to_torch(tok).reshape(-1)[0].item()) & 0xFFFFFFFF
    got_hist = (ttnn.to_torch(hist).reshape(rows, 8)[:, 0].to(torch.int64) & 0xFFFFFFFF).tolist()

    assert got_p == limit and got_pu == limit, (got_p, got_pu, limit)
    assert got_tok == 1000 + (limit - 1) * 7, got_tok
    assert got_hist == ref_hist, "ring history mismatch after 210 steps"

    # Guard 1: pos >= limit must be a complete no-op.
    sentinel_pick = mk_u32(999999, shape=(1, 1, 32, 32))
    advance(pos, pos_u, tok, hist, limit, pick=sentinel_pick)
    assert int(ttnn.to_torch(pos).reshape(-1)[0].item()) == limit
    assert (int(ttnn.to_torch(pos_u).reshape(-1)[0].item()) & 0xFFFFFFFF) == limit
    assert (int(ttnn.to_torch(tok).reshape(-1)[0].item()) & 0xFFFFFFFF) == got_tok
    assert (
        ttnn.to_torch(hist).reshape(rows, 8)[:, 0].to(torch.int64) & 0xFFFFFFFF
    ).tolist() == ref_hist

    # Guard 2: pos < 0 (bit 31 set, e.g. -1) must be a complete no-op.
    neg_pos = mk_i32(-1)
    neg_pos_u = mk_u32(123)
    neg_tok = mk_u32(456)
    advance(neg_pos, neg_pos_u, neg_tok, hist, limit, pick=sentinel_pick)
    assert int(ttnn.to_torch(neg_pos).reshape(-1)[0].item()) == -1
    assert (int(ttnn.to_torch(neg_pos_u).reshape(-1)[0].item()) & 0xFFFFFFFF) == 123
    assert (int(ttnn.to_torch(neg_tok).reshape(-1)[0].item()) & 0xFFFFFFFF) == 456
    assert (
        ttnn.to_torch(hist).reshape(rows, 8)[:, 0].to(torch.int64) & 0xFFFFFFFF
    ).tolist() == ref_hist

    print(
        f"  [PASS] tok_advance_ring ({limit} steps across {rows}-row wrap + pick + pos<0 / pos>=limit guards): BIT-EXACT"
    )


TESTS = {
    "test_ple_gather_2_bits": lambda device: test_ple_gather(device, 2),
    "test_ple_gather_4_bits": lambda device: test_ple_gather(device, 4),
    "test_ple_fused_12_steps": test_ple_fused_12_steps,
    "test_tok_advance_ring": test_tok_advance_ring,
}


def main():
    names = sys.argv[1:] or list(TESTS)
    device = ttnn.open_device(device_id=0)
    try:
        for name in names:
            print(f"=== {name} ===")
            TESTS[name](device)
    finally:
        ttnn.close_device(device)


if __name__ == "__main__":
    main()
