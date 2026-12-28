# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""INT2-b32 symmetric per-layer embedding (PLE) packing, n-gram row-ID hashing, and device gather.

Each 128-element embedding row splits into four 32-element blocks quantized to symmetric 2-bit codepoints
``{-1.5, -0.5, +0.5, +1.5} * scale`` (16 little-endian 2-bit codes per ``uint32`` word = 32 B, plus 4 BF16 scales =
8 B, 40 B/row). Sixteen rows pack into one 640 B page (``[ceil(total_rows / 16), 160]`` ``uint32`` ``ROW_MAJOR``).

``PleTable(bits=4)`` holds the table in BFP4 instead: 128 codes of 4 bits (sign and 3-bit mantissa, little-endian) and 8
shared exponents, one per 16 values, 72 B a row and 8 rows a 576 B page. It gives back the exact values of a table that is
already on that grid, such as the one in a BFP4 export.

Storage uses standard TT-NN tensors only (zero raw device addresses):
  - Single-tensor mode (``sharded_rows == 0``): all pages in interleaved DRAM ``dram_pages``.
  - Two-tensor mode (``sharded_rows > 0``): rows ``[0, sharded_rows)`` in a single-bank ``HEIGHT_SHARDED`` DRAM
    tensor ``sharded_pages`` on logical bank ``sharded_bank_id``; rows ``[sharded_rows, total_rows)`` in interleaved
    ``dram_pages``.
"""

import struct
import sys
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev
from common import source as src

KERNELS = Path(__file__).resolve().parent / "kernels"
HEADS = 16
ROW_DIM = 128
BLOCK = 32
BLOCKS_PER_ROW = ROW_DIM // BLOCK
WORDS_PER_ROW = 8
ROWS_PER_PAGE = 16
PAGE_WORDS = ROWS_PER_PAGE * (WORDS_PER_ROW + 2)  # 160 int32 = 640 B
PAGE_BYTES = PAGE_WORDS * 4
ROWS_PER_PAGE_BFP4 = 8
PAGE_WORDS_BFP4 = ROWS_PER_PAGE_BFP4 * (16 + 2)  # 144 int32 = 576 B
# bits -> rows, words of a page
GEOMETRY = {2: (ROWS_PER_PAGE, PAGE_WORDS), 4: (ROWS_PER_PAGE_BFP4, PAGE_WORDS_BFP4)}
OUT_DIM = HEADS * ROW_DIM  # 2048
OUT_ROW_BYTES = OUT_DIM * 2  # 4096 B

_PROGRAMS = {}


def _source(name, defines=()):
    return src.load(KERNELS, name, defines=defines)


def _signed64(u):
    u &= 0xFFFFFFFFFFFFFFFF
    return u - (1 << 64) if u >= (1 << 63) else u


def pack_ple_int2_b32_sym(w_bf16):
    """Quantize a ``[N, 128]`` embedding table to symmetric INT2-b32 with 3 ALS iterations per 32-element block.

    Returns ``(packed_i32 [N, 8], scales_bf16 [N, 4])`` where each ``int32`` word holds 16 little-endian 2-bit codes
    mapping ``{0, 1, 2, 3} -> {-1.5, -0.5, +0.5, +1.5} * scale``.
    """
    if w_bf16.ndim != 2 or w_bf16.shape[1] != ROW_DIM:
        raise ValueError(f"w_bf16 must have shape [N, {ROW_DIM}], got {tuple(w_bf16.shape)}")
    n = w_bf16.shape[0]
    x = w_bf16.to(torch.float32).reshape(n, BLOCKS_PER_ROW, BLOCK)
    amax = x.abs().amax(dim=-1, keepdim=True)
    s = torch.clamp(amax / 1.85, min=1e-8)

    for _ in range(3):
        q = torch.clamp(torch.floor(x / s + 2.0), 0.0, 3.0)
        c = q - 1.5
        denom = (c * c).sum(dim=-1, keepdim=True)
        s = torch.clamp((x * c).sum(dim=-1, keepdim=True) / denom, min=1e-8)

    scales_bf16 = s.squeeze(-1).to(torch.bfloat16).contiguous()
    s_quant = scales_bf16.to(torch.float32).unsqueeze(-1)
    s_safe = torch.where(s_quant > 0.0, s_quant, torch.ones_like(s_quant))
    q_final = torch.clamp(torch.floor(x / s_safe + 2.0), 0.0, 3.0).to(torch.int64)

    shifts = torch.arange(0, 32, 2, dtype=torch.int64, device=q_final.device)
    packed_i64 = (q_final.reshape(n, WORDS_PER_ROW, 16) << shifts).sum(dim=-1)
    packed_i32 = packed_i64.to(torch.int32).contiguous()
    return packed_i32, scales_bf16


def dequant_ple_int2_b32_sym(packed_i32, scales_bf16):
    """Dequantize ``(packed_i32 [N, 8], scales_bf16 [N, 4])`` back to ``[N, 128]`` ``bfloat16``."""
    if packed_i32.ndim != 2 or packed_i32.shape[1] != WORDS_PER_ROW:
        raise ValueError(
            f"packed_i32 must have shape [N, {WORDS_PER_ROW}], got {tuple(packed_i32.shape)}"
        )
    if scales_bf16.ndim != 2 or scales_bf16.shape != (packed_i32.shape[0], BLOCKS_PER_ROW):
        raise ValueError(
            f"scales_bf16 must have shape {(packed_i32.shape[0], BLOCKS_PER_ROW)}, got {tuple(scales_bf16.shape)}"
        )
    n = packed_i32.shape[0]
    shifts = torch.arange(0, 32, 2, dtype=torch.int64, device=packed_i32.device)
    words = packed_i32.to(torch.int64).unsqueeze(-1) & 0xFFFFFFFF
    codes = ((words >> shifts) & 3).reshape(n, BLOCKS_PER_ROW, BLOCK)
    lut_c = torch.tensor([-1.5, -0.5, 0.5, 1.5], dtype=torch.float32, device=scales_bf16.device)
    lut = (scales_bf16.to(torch.float32).unsqueeze(-1) * lut_c).to(torch.bfloat16)
    out = torch.gather(lut, dim=-1, index=codes)
    return out.reshape(n, ROW_DIM).contiguous()


def pack_ple_int2_pages(packed_i32, scales_bf16):
    """Pack ``(packed_i32 [N, 8], scales_bf16 [N, 4])`` into 640 B pages ``[ceil(N / 16), 160]`` ``int32``."""
    if packed_i32.ndim != 2 or packed_i32.shape[1] != WORDS_PER_ROW:
        raise ValueError(
            f"packed_i32 must have shape [N, {WORDS_PER_ROW}], got {tuple(packed_i32.shape)}"
        )
    if scales_bf16.ndim != 2 or scales_bf16.shape != (packed_i32.shape[0], BLOCKS_PER_ROW):
        raise ValueError(
            f"scales_bf16 must have shape {(packed_i32.shape[0], BLOCKS_PER_ROW)}, got {tuple(scales_bf16.shape)}"
        )
    if scales_bf16.dtype != torch.bfloat16:
        raise ValueError(f"scales_bf16 must be bfloat16, got {scales_bf16.dtype}")

    n = packed_i32.shape[0]
    num_pages = (n + ROWS_PER_PAGE - 1) // ROWS_PER_PAGE
    padded = num_pages * ROWS_PER_PAGE
    scale_words = scales_bf16.contiguous().view(torch.int32)  # [N, 2]
    rows = torch.cat([packed_i32.to(torch.int32).contiguous(), scale_words], dim=1)  # [N, 10]
    if padded > n:
        pad = torch.zeros((padded - n, 10), dtype=torch.int32, device=rows.device)
        rows = torch.cat([rows, pad], dim=0)
    return rows.reshape(num_pages, PAGE_WORDS).contiguous()


def pack_ple_bfp4_pages(w_bf16):
    """Round a ``[N, 128]`` table to BFP4 (blocks of 16 values along a row, as TT-NN's packer does) and pack it into 576 B
    pages ``[ceil(N / 8), 144]`` ``int32``. A table already on that grid is stored exactly."""
    if w_bf16.ndim != 2 or w_bf16.shape[1] != ROW_DIM:
        raise ValueError(f"w_bf16 must have shape [N, {ROW_DIM}], got {tuple(w_bf16.shape)}")
    n = w_bf16.shape[0]
    pages = -(-n // ROWS_PER_PAGE_BFP4)
    bits = (
        w_bf16.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int32).reshape(n, 8, 16)
        & 0xFFFF
    )
    exp = (bits >> 7) & 0xFF
    shared = exp.amax(dim=-1, keepdim=True)
    # An 8-bit significand to 3 bits after alignment: round to nearest, ties to even, clamp at 7
    shift = (5 + shared - exp).clamp(max=20)
    mant = torch.where(exp > 0, (bits & 0x7F) | 0x80, 0)
    m = mant >> shift
    rest, tie = mant - (m << shift), torch.ones_like(shift) << (shift - 1)
    m = (m + ((rest > tie) | ((rest == tie) & (m % 2 == 1))).to(torch.int32)).clamp(max=7)
    code = torch.where(m > 0, m | ((bits >> 12) & 8), 0).to(torch.uint8).reshape(n, 64, 2)
    row = torch.cat(
        (code[..., 0] | (code[..., 1] << 4), shared.to(torch.uint8).reshape(n, 8)),
        dim=1,
    )
    out = torch.zeros(pages * ROWS_PER_PAGE_BFP4, 72, dtype=torch.uint8)
    out[:n] = row
    return out.view(torch.int32).reshape(pages, PAGE_WORDS_BFP4)


def unpack_ple_bfp4_pages(pages_i32, total_rows):
    """Inverse of ``pack_ple_bfp4_pages``: the first ``total_rows`` rows as ``[total_rows, 128]`` ``bfloat16``."""
    row = pages_i32.contiguous().view(torch.uint8).reshape(-1, 72)[:total_rows]
    code = (
        torch.stack((row[:, :64] & 15, row[:, :64] >> 4), dim=-1)
        .reshape(-1, 8, 16)
        .to(torch.float32)
    )
    sign, m = 1 - 2 * (code >= 8).to(torch.float32), code % 8
    exp = row[:, 64:].to(torch.int32).unsqueeze(-1)
    v = torch.ldexp(m, exp - 129)
    return torch.where(v.abs() < 2.0**-126, 0.0, sign * v).reshape(-1, ROW_DIM).to(torch.bfloat16)


def ngram_row_ids(
    token_ids,
    multipliers,
    vocab_sizes,
    offsets,
    *,
    eos_token_id,
    ngram_size=3,
    heads_per_ngram=8,
    prev_context=None,
):
    """Compute n-gram PLE table row IDs with EOS-boundary reset continuity.

    Uses 64-bit two's-complement wraparound multiplication/XOR and non-negative Euclidean modulo
    ``((mix % v) + v) % v + offset`` matching the device ``hash_mode=True`` kernel bit-for-bit.

    Returns ``(row_ids_i64 [S, (ngram_size - 1) * heads_per_ngram], next_prev)`` where ``next_prev`` is a tuple of
    ``ngram_size - 1`` previous tokens ordered oldest-to-newest ``(prev_p{K-1}, ..., prev_p1)``.
    """
    if ngram_size < 2:
        raise ValueError(f"ngram_size must be >= 2, got {ngram_size}")
    if heads_per_ngram < 1:
        raise ValueError(f"heads_per_ngram must be >= 1, got {heads_per_ngram}")

    n_heads = (ngram_size - 1) * heads_per_ngram
    mults = [
        int(m) & 0xFFFFFFFFFFFFFFFF
        for m in (multipliers.tolist() if torch.is_tensor(multipliers) else multipliers)
    ]
    vocabs = [
        int(v) for v in (vocab_sizes.tolist() if torch.is_tensor(vocab_sizes) else vocab_sizes)
    ]
    offs = [int(o) for o in (offsets.tolist() if torch.is_tensor(offsets) else offsets)]
    if len(mults) != ngram_size:
        raise ValueError(f"multipliers must have length {ngram_size}, got {len(mults)}")
    if len(vocabs) != n_heads or any(v <= 0 for v in vocabs):
        raise ValueError(f"vocab_sizes must have {n_heads} positive entries")
    if len(offs) != n_heads:
        raise ValueError(f"offsets must have length {n_heads}, got {len(offs)}")

    eos = int(eos_token_id)
    ctx_len = ngram_size - 1
    if prev_context is None:
        ctx = [eos] * ctx_len
    else:
        ctx = [
            int(x)
            for x in (prev_context.tolist() if torch.is_tensor(prev_context) else prev_context)
        ]
        if len(ctx) != ctx_len:
            raise ValueError(f"prev_context must have length {ctx_len}, got {len(ctx)}")

    toks = [
        int(t)
        for t in (token_ids.reshape(-1).tolist() if torch.is_tensor(token_ids) else token_ids)
    ]
    rows = []
    for tok in toks:
        # s[0] = tok; for j >= 1, once any prior context token equals eos, all older slots reset to eos.
        slots = [tok]
        saw_eos = False
        for j in range(1, ngram_size):
            val = ctx[ctx_len - j]
            if saw_eos:
                slots.append(eos)
            else:
                slots.append(val)
                if val == eos:
                    saw_eos = True

        acc = (slots[0] & 0xFFFFFFFFFFFFFFFF) * mults[0] & 0xFFFFFFFFFFFFFFFF
        row = []
        for g in range(1, ngram_size):
            acc ^= ((slots[g] & 0xFFFFFFFFFFFFFFFF) * mults[g]) & 0xFFFFFFFFFFFFFFFF
            mix = _signed64(acc)
            base_h = (g - 1) * heads_per_ngram
            for h in range(base_h, base_h + heads_per_ngram):
                row.append((mix % vocabs[h]) + offs[h])
        rows.append(row)
        ctx = ctx[1:] + [tok]

    out = torch.tensor(rows, dtype=torch.int64).reshape(len(toks), n_heads)
    return out, tuple(ctx)


def _pack_meta_host(multipliers, vocab_sizes, offsets):
    """Pack 320 B meta tensor ``[1, 80]`` int32: multipliers[3], 1 pad int64, vocab_sizes[16], offsets[16], 32 B pad."""
    mults = [
        int(m) for m in (multipliers.tolist() if torch.is_tensor(multipliers) else multipliers)
    ]
    vocabs = [
        int(v) for v in (vocab_sizes.tolist() if torch.is_tensor(vocab_sizes) else vocab_sizes)
    ]
    offs = [int(o) for o in (offsets.tolist() if torch.is_tensor(offsets) else offsets)]
    if len(mults) != 3:
        raise ValueError(f"hash_mode meta requires 3 multipliers, got {len(mults)}")
    if len(vocabs) != HEADS or any(v <= 0 for v in vocabs):
        raise ValueError(f"hash_mode meta requires {HEADS} positive vocab_sizes")
    if len(offs) != HEADS:
        raise ValueError(f"hash_mode meta requires {HEADS} offsets, got {len(offs)}")
    i64s = mults + [0] + vocabs + offs + [0, 0, 0, 0]  # 40 int64 = 320 B
    raw = struct.pack("<40q", *i64s)
    words = struct.unpack("<80i", raw)
    return torch.tensor(words, dtype=torch.int32).reshape(1, 80)


def _is_interleaved_dram(t):
    mc = t.memory_config()
    return (
        mc.buffer_type == ttnn.BufferType.DRAM
        and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def _is_single_bank_height_sharded_dram(t):
    mc = t.memory_config()
    return (
        mc.buffer_type == ttnn.BufferType.DRAM
        and mc.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        and mc.shard_spec.num_cores() == 1
    )


class PleTable:
    """Generic TT-NN holder for a PLE embedding table (single-tensor or two-tensor bank-separated): INT2-b32 pages, or
    with ``bits=4`` the pages of ``pack_ple_bfp4_pages``."""

    def __init__(
        self,
        device,
        dram_pages,
        total_rows,
        *,
        sharded_pages=None,
        sharded_rows=0,
        sharded_bank_id=0,
        meta=None,
        eos_token_id=0,
        bits=2,
    ):
        if bits not in GEOMETRY:
            raise ValueError(f"bits must be 2 or 4, got {bits}")
        rows_per_page, page_words = GEOMETRY[bits]
        if total_rows <= 0:
            raise ValueError(f"total_rows must be > 0, got {total_rows}")
        if sharded_rows < 0 or sharded_rows % rows_per_page != 0 or sharded_rows > total_rows:
            raise ValueError(
                f"sharded_rows must be in [0, {total_rows}] and divisible by {rows_per_page}, got {sharded_rows}"
            )

        nbanks = dev.dram_banks(device)
        if sharded_rows > 0:
            if sharded_pages is None:
                raise ValueError("sharded_pages must be provided when sharded_rows > 0")
            if not 0 <= sharded_bank_id < nbanks:
                raise ValueError(f"sharded_bank_id {sharded_bank_id} out of range [0, {nbanks})")
            if sharded_pages.dtype != ttnn.uint32 or sharded_pages.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise ValueError("sharded_pages must be uint32 ROW_MAJOR_LAYOUT")
            if not _is_single_bank_height_sharded_dram(sharded_pages):
                raise ValueError("sharded_pages must be a single-bank HEIGHT_SHARDED DRAM tensor")
            expected_sp = sharded_rows // rows_per_page
            if tuple(sharded_pages.shape)[-2:] != (expected_sp, page_words):
                raise ValueError(
                    f"sharded_pages shape must end in {(expected_sp, page_words)}, got {tuple(sharded_pages.shape)}"
                )
        elif sharded_pages is not None:
            raise ValueError("sharded_pages requires sharded_rows > 0")

        dram_rows = total_rows - sharded_rows
        if dram_rows > 0:
            if dram_pages is None:
                raise ValueError("dram_pages must be provided when sharded_rows < total_rows")
            if dram_pages.dtype != ttnn.uint32 or dram_pages.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise ValueError("dram_pages must be uint32 ROW_MAJOR_LAYOUT")
            if not _is_interleaved_dram(dram_pages):
                raise ValueError("dram_pages must be interleaved DRAM")
            min_dp = (dram_rows + rows_per_page - 1) // rows_per_page
            if tuple(dram_pages.shape)[-1] != page_words or tuple(dram_pages.shape)[-2] < min_dp:
                raise ValueError(
                    f"dram_pages must have shape [>={min_dp}, {page_words}], got {tuple(dram_pages.shape)}"
                )

        self.device = device
        self.bits = bits
        self.dram_pages = dram_pages
        self.total_rows = int(total_rows)
        self.sharded_pages = sharded_pages
        self.sharded_rows = int(sharded_rows)
        self.sharded_bank_id = int(sharded_bank_id)
        self.eos_token_id = int(eos_token_id)

        if meta is None:
            self.meta = None
        elif isinstance(meta, dict):
            meta_host = _pack_meta_host(meta["multipliers"], meta["vocab_sizes"], meta["offsets"])
            self.meta = ttnn.from_torch(
                meta_host,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        elif isinstance(meta, (tuple, list)) and len(meta) == 3:
            meta_host = _pack_meta_host(meta[0], meta[1], meta[2])
            self.meta = ttnn.from_torch(
                meta_host,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        else:
            if meta.dtype != ttnn.uint32 or meta.layout != ttnn.ROW_MAJOR_LAYOUT:
                raise ValueError("meta tensor must be uint32 ROW_MAJOR_LAYOUT [1, 80]")
            if tuple(meta.shape)[-1] != 80:
                raise ValueError(
                    f"meta tensor must end in 80 uint32 words (320 B), got {tuple(meta.shape)}"
                )
            self.meta = meta

        self.history = None
        if self.meta is not None:
            self.reset_history()

    def reset_history(self, prev_context=None):
        """Initialize or reset the 64 B persistent n-gram history tensor ``[prev_p2, prev_p1, eos_token_id, 0...]``."""
        if prev_context is None:
            p2, p1 = self.eos_token_id, self.eos_token_id
        else:
            ctx = [int(x) for x in prev_context]
            if len(ctx) != 2:
                raise ValueError(f"prev_context must have length 2, got {len(ctx)}")
            p2, p1 = ctx[0], ctx[1]
        words = [p2 & 0xFFFFFFFF, p1 & 0xFFFFFFFF, self.eos_token_id & 0xFFFFFFFF] + [0] * 13
        host = torch.tensor(words, dtype=torch.int64).to(torch.int32).reshape(1, 16)
        self.history = ttnn.from_torch(
            host,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        return self.history


def ple_gather_int2(table, ids_or_tok, *, seq_len=1, hash_mode=False, to_tile=True, out_buf=None):
    """Gather and dequantize 16 rows of the table (INT2-b32, or BFP4 with ``PleTable(bits=4)``) per token into
    ``[1, 1, S, 2048]`` BF16 (TILE if ``to_tile=True``)."""
    if not isinstance(table, PleTable):
        raise TypeError("table must be a PleTable instance")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if ids_or_tok.dtype != ttnn.uint32 or ids_or_tok.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError("ids_or_tok must be uint32 ROW_MAJOR_LAYOUT")

    device = table.device
    if hash_mode:
        if seq_len != 1:
            raise ValueError(f"hash_mode=True requires seq_len=1, got {seq_len}")
        if table.meta is None or table.history is None:
            raise ValueError("hash_mode=True requires PleTable initialized with meta")
    else:
        shape = tuple(ids_or_tok.shape)
        if shape[-1] != HEADS or shape[-2] < seq_len:
            raise ValueError(f"ids_or_tok must have shape [..., >={seq_len}, {HEADS}], got {shape}")

    if out_buf is None:
        out_rm = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, seq_len, OUT_DIM]),
            ttnn.bfloat16,
            ttnn.ROW_MAJOR_LAYOUT,
            device,
            ttnn.DRAM_MEMORY_CONFIG,
        )
    else:
        if out_buf.dtype != ttnn.bfloat16 or out_buf.layout != ttnn.ROW_MAJOR_LAYOUT:
            raise ValueError("out_buf must be bfloat16 ROW_MAJOR_LAYOUT")
        if tuple(out_buf.shape) != (1, 1, seq_len, OUT_DIM):
            raise ValueError(
                f"out_buf must have shape {(1, 1, seq_len, OUT_DIM)}, got {tuple(out_buf.shape)}"
            )
        out_rm = out_buf

    grid = dev.worker_grid(device)
    if hash_mode:
        cores = [ttnn.CoreCoord(0, 0)]
        counts = [(0, 1)]
    else:
        ncores = min(seq_len, grid.x * grid.y)
        cores = [ttnn.CoreCoord(i % grid.x, i // grid.x) for i in range(ncores)]
        base, rem = divmod(seq_len, ncores)
        counts = []
        pos = 0
        for i in range(ncores):
            c = base + (1 if i < rem else 0)
            counts.append((pos, c))
            pos += c

    dram_t = table.dram_pages if table.dram_pages is not None else table.sharded_pages
    hist_t = table.history if hash_mode else out_rm
    meta_t = table.meta if hash_mode else out_rm
    sharded_addr = table.sharded_pages.buffer_address() if table.sharded_rows > 0 else 0

    key = (
        dev.cache_device_id(device),
        bool(hash_mode),
        table.bits,
        seq_len,
        table.total_rows,
        table.sharded_rows,
        table.sharded_bank_id,
        str(dram_t.memory_config()),
        str(ids_or_tok.memory_config()),
        str(out_rm.memory_config()),
        str(hist_t.memory_config()),
        str(meta_t.memory_config()),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        crs = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])

        def cb(idx, fmt, page_size, pages):
            return ttnn.CBDescriptor(
                total_size=page_size * pages,
                core_ranges=crs,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_size)
                ],
            )

        cbs = [
            cb(0, ttnn.uint32, GEOMETRY[table.bits][1] * 4, HEADS),
            cb(1, ttnn.bfloat16, OUT_ROW_BYTES, 2),
            cb(2, ttnn.uint32, 64, 1),
        ]
        if hash_mode:
            cbs.extend([cb(3, ttnn.uint32, 64, 1), cb(4, ttnn.uint32, 320, 1)])

        ct = [int(hash_mode), table.total_rows, table.sharded_rows, table.sharded_bank_id]
        for t in (dram_t, ids_or_tok, out_rm, hist_t, meta_t):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        rta = ttnn.RuntimeArgs()
        for c, (t0, tc) in zip(cores, counts):
            rta[c.x][c.y] = [
                dram_t.buffer_address(),
                sharded_addr,
                ids_or_tok.buffer_address(),
                out_rm.buffer_address(),
                hist_t.buffer_address(),
                meta_t.buffer_address(),
                t0,
                tc,
            ]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source(
                        "ple_gather_int2.cpp",
                        defines=("PLE_BFP4",) if table.bits == 4 else (),
                    ),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=rta,
                    config=ttnn.ReaderConfigDescriptor(),
                )
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rta = prog.kernels[0].runtime_args
        da, ia, oa = dram_t.buffer_address(), ids_or_tok.buffer_address(), out_rm.buffer_address()
        ha, ma = hist_t.buffer_address(), meta_t.buffer_address()
        for c in cores:
            a = rta[c.x][c.y]
            a[0], a[1], a[2], a[3], a[4], a[5] = da, sharded_addr, ia, oa, ha, ma

    io = [dram_t, ids_or_tok, out_rm]
    if table.sharded_rows > 0 and table.sharded_pages is not dram_t:
        io.append(table.sharded_pages)
    if hash_mode:
        io.extend([table.history, table.meta])
    ttnn.generic_op(io, prog)
    if to_tile:
        return ttnn.to_layout(out_rm, ttnn.TILE_LAYOUT)
    return out_rm
