# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""moe_relu2.py: banked BFP4_b non-gated ReLU^2 MoE (up -> relu(x)^2 * w -> down) for Tenstorrent Tensix.

Shares the exact down-projection bank layout with moe8 / moe_fast (so moe_fast.down_fast and
moe8.down_rows consume P directly without changes) and packs non-gated up_proj [E, H, I] into
rotated bank column groups of at most 4 tiles (half-sync double-buffered Dst on decode, plus a
free Dst slot for per-row routing weights on prefill).
"""

import hashlib
import json
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import device as dev_mod  # noqa: E402
from common import source as src_mod  # noqa: E402
from moe import moe8, moe_fast  # noqa: E402

KERNELS = Path(__file__).parent / "kernels"
TILE = dev_mod.TILE
TB = 576
BF_TILE = 2048
PACK_VERSION = 1

_PROGRAMS = {}


def _source(name):
    return src_mod.load(KERNELS, name)


def _cb(cores, index, dtype, page_size, pages):
    return ttnn.CBDescriptor(
        total_size=page_size * pages,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page_size)
        ],
    )


def up_groups(it, banks, max_gw=4):
    """Column groups per expert in a bank (each at most max_gw <= 4 tiles) -> (G, group_width)."""
    max_nc = -(-it // banks)
    G = max(1, -(-max_nc // max_gw))
    gw = max(1, -(-max_nc // G))
    assert gw <= 4, (it, banks, G, gw)
    return G, gw


def _array_sums(arrays):
    return {
        n: hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()
        for n, a in zip(("up", "dn", "table"), arrays)
    }


def _host_layout(E, H, I, banks, cpb, dt):
    assert banks <= 16, "moe_relu2: a table row holds at most 16 banks"
    cols = moe8._split(H // TILE, banks)
    return {
        "version": PACK_VERSION,
        "kind": "relu2",
        "E": E,
        "H": H,
        "I": I,
        "banks": banks,
        "cpb": cpb,
        "dtype": dt,
        "tb": moe8.DTYPE_TB[dt],
        "dn_cols": cols,
        "dn_core": [moe8._split(c, cpb) for _, c in cols],
        "dn_width": max(c for _, c in cols),
        "kblock": False,
        "dn8": False,
    }


def _fill_relu2(hosts, experts):
    """Stripe one up/down pair per expert across the ranks' banks."""
    h = hosts[0]
    E, kt, it, banks, tb = h["E"], h["H"] // TILE, h["I"] // TILE, h["banks"], h["tb"]
    cols, per_core, width = h["dn_cols"], h["dn_core"], h["dn_width"]
    _, gw = up_groups(it, banks)
    up_cols = moe8._split(it, banks)
    per_tile = tb * kt
    sizes = [sum(up_cols[(b - e) % banks][1] * per_tile for e in range(E)) for b in range(banks)]
    size = max(64, -(-max(sizes) // 64) * 64)
    for host in hosts:
        host["up_data"] = np.zeros((banks, size), np.uint8)
        host["dn_data"] = np.zeros((banks, E * it * width * tb), np.uint8)
        host["table"] = np.zeros((E, 16), np.uint32)
    fill = [0] * banks
    for e, (up, down) in enumerate(experts):
        base = e * it * width * tb
        for r, host in enumerate(hosts):
            lo, hi = r * it, (r + 1) * it
            t, d = up[:, lo:hi], down[lo:hi]
            # Whole padding tiles stay zero in the bank buffers.
            valid = t.shape[1]
            for b, (c0, _) in enumerate(cols):
                u0, cnt = up_cols[(b - e) % banks]
                off = fill[b]
                host["table"][e, b] = off
                for col in range(u0, u0 + cnt, gw):
                    n = min(gw, u0 + cnt - col)
                    end = off + per_tile * n
                    take = max(0, min(n, valid - col))
                    host["up_data"][b, off:end].reshape(kt, n, tb)[:, :take] = t[:, col : col + take]
                    off = end
                for j0, jc in per_core[b]:
                    off = base + it * j0 * tb
                    end = off + it * jc * tb
                    host["dn_data"][b, off:end].reshape(it, jc, tb)[:valid] = d[:, c0 + j0 : c0 + j0 + jc]
        for b in range(banks):
            fill[b] += up_cols[(b - e) % banks][1] * per_tile


def _pack_relu2_host(up, down, banks, cpb, dtype=ttnn.bfloat4_b):
    """Pack up [E, H, I] and down [E, I, H] into DRAM bank arrays matching moe8's down layout."""
    E, H, I = up.shape
    assert down.shape == (E, I, H), (up.shape, down.shape)
    dt, _ = moe8._resolve_dtype(dtype)
    tile_fn = moe8.bfp8_tiles if dt == ttnn.bfloat8_b else moe8.bfp4_tiles
    host = _host_layout(E, H, I, banks, cpb, dt)
    _fill_relu2([host], ((tile_fn(u), tile_fn(d)) for u, d in zip(up, down)))
    return host


def pack_relu2_host_tiles(experts, shape, banks, cpb=3, dtype=ttnn.bfloat4_b, *, shards=1, cache=None):
    """Make one host pack per rank from E pairs of stored uint8 tile grids [KT, IT, tb] and
    [IT, KT, tb]. shape is (E, H, I) before padding. cache, when given, must identify the inputs."""
    E, H, I = shape
    if min(E, H, I, shards) <= 0 or H % TILE or I % TILE:
        raise ValueError(f"moe_relu2: expected whole tiles, got {shape} on {shards} shards")
    dt, tb = moe8._resolve_dtype(dtype)
    kt, it = H // TILE, I // TILE
    loc = -(-it // shards)
    hosts = [_host_layout(E, H, loc * TILE, banks, cpb, dt) for _ in range(shards)]

    def checked():
        count = 0
        for up, down in experts:
            count += 1
            if (
                count > E
                or up.shape != (kt, it, tb)
                or down.shape != (it, kt, tb)
                or up.dtype != np.uint8
                or down.dtype != np.uint8
            ):
                raise ValueError(f"moe_relu2: unexpected tile grids for expert {count - 1}")
            yield up, down
        if count != E:
            raise ValueError(f"moe_relu2: expected {E} experts, got {count}")

    if cache is None:
        _fill_relu2(hosts, checked())
        return hosts

    # Legacy caches fingerprint BF16 inputs. Stored tiles can encode the same values differently.
    meta = {
        "version": PACK_VERSION,
        "kind": "relu2",
        "source": "stored",
        "dtype": moe8.DTYPE_NAME[dt],
        "banks": banks,
        "cpb": cpb,
        "E": E,
        "H": H,
        "I": loc * TILE,
        "unpadded_I": I,
        "shards": shards,
    }
    paths = [Path(cache) / f"tp{shards}_s{r}" for r in range(shards)]
    keys = ("up_data", "dn_data", "table")
    for r, path in enumerate(paths):
        arrays = _read_relu2_cache(path, dict(meta, rank=r))
        if arrays is None:
            break
        hosts[r].update(up_data=arrays[0], dn_data=arrays[1], table=np.array(arrays[2]))
        del arrays
    else:
        return hosts
    for host in hosts:
        for key in keys:
            host.pop(key, None)
    _fill_relu2(hosts, checked())
    for r, (path, host) in enumerate(zip(paths, hosts)):
        _write_relu2_cache(path, dict(meta, rank=r), tuple(host[key] for key in keys))
    return hosts


def _read_relu2_cache(path, meta):
    try:
        if json.loads((path / "meta.json").read_text()) == meta:
            arrays = tuple(np.load(path / f"{n}.npy", mmap_mode="r") for n in ("up", "dn", "table"))
            if json.loads((path / "sums.json").read_text()) == _array_sums(arrays):
                return arrays
    except (OSError, ValueError):
        pass
    return None


def _write_relu2_cache(path, meta, arrays):
    path.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path) as tmp:
        tmp = Path(tmp)
        files = ["up.npy", "dn.npy", "table.npy"]
        for name, arr in zip(files, arrays):
            np.save(tmp / name, arr)
        (tmp / "sums.json").write_text(json.dumps(_array_sums(arrays)))
        (tmp / "meta.json").write_text(json.dumps(meta))
        for name in (*files, "sums.json", "meta.json"):
            (tmp / name).replace(path / name)


def pack_relu2_host(up, down, banks, cpb=3, cache=None, rebuild=False, dtype=ttnn.bfloat4_b):
    """Pack on host with optional verified disk cache."""
    dt = moe8.NAME_DTYPE[dtype] if isinstance(dtype, str) else dtype
    if dt not in moe8.DTYPE_TB:
        raise ValueError(f"moe_relu2: unsupported dtype {dtype!r}")
    if cache is not None:
        path = Path(cache)
        E, H, I = up.shape
        meta = {
            "version": PACK_VERSION,
            "kind": "relu2",
            "dtype": moe8.DTYPE_NAME[dt],
            "banks": banks,
            "cpb": cpb,
            "E": E,
            "H": H,
            "I": I,
            "up": moe8._fingerprint(up),
            "down": moe8._fingerprint(down),
        }
        arrays = None if rebuild else _read_relu2_cache(path, meta)
        if arrays is not None:
            host = _host_layout(E, H, I, banks, cpb, dt)
            host.update(up_data=arrays[0], dn_data=arrays[1], table=np.array(arrays[2]))
            return host
        host = _pack_relu2_host(up, down, banks, cpb, dtype=dt)
        _write_relu2_cache(path, meta, (host["up_data"], host["dn_data"], host["table"]))
        return host
    return _pack_relu2_host(up, down, banks, cpb, dtype=dt)


def pack_relu2_upload(device, host):
    """Upload host ReLU^2 pack arrays to DRAM width-sharded tensors."""
    banks = host["banks"]
    dt = host.get("dtype", ttnn.bfloat4_b)
    tb = int(host.get("tb", moe8.DTYPE_TB[dt]))
    return {
        "E": host["E"],
        "H": host["H"],
        "I": host["I"],
        "banks": banks,
        "cpb": host["cpb"],
        "dtype": dt,
        "tb": tb,
        "up": moe8._sharded(device, host["up_data"], banks),
        "dn": moe8._sharded(device, host["dn_data"], banks),
        "up_table": ttnn.from_torch(
            torch.from_numpy(np.ascontiguousarray(host["table"])),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
        "dn_cols": host["dn_cols"],
        "dn_core": host["dn_core"],
        "dn_width": host["dn_width"],
        "kblock": False,
        "dn8": False,
    }


def pack_relu2_upload_mesh(device, hosts):
    """Upload a per-chip list of ReLU^2 host packs (TP- or EP-sharded) onto a MeshDevice."""
    n = len(hosts)
    if n < 2:
        raise ValueError(f"pack_relu2_upload_mesh: expected >= 2 host shards, got {n}")
    h0 = hosts[0]
    banks, cpb = h0["banks"], h0["cpb"]
    dt = h0.get("dtype", ttnn.bfloat4_b)
    tb = int(h0.get("tb", moe8.DTYPE_TB[dt]))
    assert h0["version"] == PACK_VERSION, (h0["version"], PACK_VERSION)
    assert banks <= moe8.dram_banks(device), (banks, moe8.dram_banks(device))
    g = device.compute_with_storage_grid_size()
    assert cpb == max(1, min(cpb, (g.x * g.y) // banks)), (cpb, g)
    for r, h in enumerate(hosts[1:], 1):
        for k in ("version", "E", "H", "I", "banks", "cpb", "dn_cols", "dn_core", "dn_width"):
            assert h[k] == h0[k], f"shard {r} mismatch on {k}: {h[k]} vs {h0[k]}"
        assert h.get("dtype", ttnn.bfloat4_b) == dt, f"shard {r} dtype mismatch"
        assert h["up_data"].shape == h0["up_data"].shape, f"shard {r} up_data shape mismatch"
        assert h["dn_data"].shape == h0["dn_data"].shape, f"shard {r} dn_data shape mismatch"
    tables = torch.cat(
        [torch.from_numpy(np.array(h["table"], copy=True).view(np.int32)).contiguous() for h in hosts],
        dim=0,
    ).contiguous()
    tt = ttnn.from_torch(
        tables,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0),
    )
    out = {
        "E": h0["E"],
        "H": h0["H"],
        "I": h0["I"],
        "banks": banks,
        "cpb": cpb,
        "dtype": dt,
        "tb": tb,
        "up": moe8._sharded_mesh(device, [h["up_data"] for h in hosts], banks),
        "dn": moe8._sharded_mesh(device, [h["dn_data"] for h in hosts], banks),
        "up_table": tt,
        "dn_cols": h0["dn_cols"],
        "dn_core": h0["dn_core"],
        "dn_width": h0["dn_width"],
        "kblock": False,
        "dn8": False,
        "mesh_chips": n,
    }
    return out


def pack_relu2(device, up, down, cores_per_bank=3, banks=None, cache=None, rebuild=False, dtype=ttnn.bfloat4_b):
    """Pack and upload non-gated ReLU^2 MoE experts [E, H, I] and [E, I, H]."""
    banks = moe8.resolve_banks(device, banks)
    cpb = moe8._clamp_cpb(device, banks, cores_per_bank)
    return pack_relu2_upload(device, pack_relu2_host(up, down, banks, cpb, cache=cache, rebuild=rebuild, dtype=dtype))


def pack_relu2_cached(device, cache, cores_per_bank=3, banks=None, verify=True):
    """Upload a pre-packed ReLU^2 MoE cache directly from disk."""
    path = Path(cache)
    meta = json.loads((path / "meta.json").read_text())
    banks = moe8.resolve_banks(device, banks)
    cpb = moe8._clamp_cpb(device, banks, cores_per_bank)
    dt = moe8.NAME_DTYPE[meta.get("dtype", "bfp4")]
    tb = moe8.DTYPE_TB[dt]
    if (
        meta.get("version") != PACK_VERSION
        or meta.get("kind") != "relu2"
        or meta.get("banks") != banks
        or meta.get("cpb") != cpb
    ):
        raise ValueError(f"moe_relu2 cache {path}: meta mismatch {meta!r}")
    arrays = tuple(np.load(path / f"{n}.npy", mmap_mode="r") for n in ("up", "dn", "table"))
    if verify and json.loads((path / "sums.json").read_text()) != _array_sums(arrays):
        raise ValueError(f"moe_relu2 cache {path}: checksum mismatch")
    E, H, I = meta["E"], meta["H"], meta["I"]
    cols = moe8._split(H // TILE, banks)
    host = {
        "E": E,
        "H": H,
        "I": I,
        "banks": banks,
        "cpb": cpb,
        "dtype": dt,
        "tb": tb,
        "up_data": arrays[0],
        "dn_data": arrays[1],
        "table": np.array(arrays[2]),
        "dn_cols": cols,
        "dn_core": [moe8._split(c, cpb) for _, c in cols],
        "dn_width": max(c for _, c in cols),
    }
    return pack_relu2_upload(device, host)


def unpack_relu2_expert(P, e, direction):
    """Read back and decode expert e's up [H, I] or down [I, H] float32 values from DRAM."""
    banks, kt, it = P["banks"], P["H"] // TILE, P["I"] // TILE
    tb = int(P.get("tb", TB))
    val_fn = moe8.bfp8_values if P.get("dtype", ttnn.bfloat4_b) == ttnn.bfloat8_b else moe8.bfp4_values
    if direction == "up":
        _t_u = ttnn.to_torch(P["up"]); raw = _t_u.reshape(-1, banks, _t_u.shape[-1] // banks).permute(1, 0, 2).reshape(banks, -1).numpy()
        offsets = ttnn.to_torch(P["up_table"]).int().numpy()
        G, gw = up_groups(it, banks)
        tiles = np.empty((kt, it, tb), dtype=np.uint8)
        for b in range(banks):
            p0, cnt = moe8.gu_pairs(e, b, banks, it)
            off = int(offsets[e, b])
            for start in range(0, cnt, gw):
                n = min(gw, cnt - start)
                sz = kt * n * tb
                tiles[:, p0 + start : p0 + start + n] = raw[b, off : off + sz].reshape(kt, n, tb)
                off += sz
        vals = val_fn(tiles).swapaxes(1, 2).reshape(P["H"], P["I"])
        return torch.from_numpy(vals)
    _t_d = ttnn.to_torch(P["dn"]); raw = _t_d.reshape(-1, banks, _t_d.shape[-1] // banks).permute(1, 0, 2).reshape(banks, -1).numpy()
    tiles = np.empty((it, kt, tb), dtype=np.uint8)
    for b in range(banks):
        col, _ = P["dn_cols"][b]
        for fc, n in P["dn_core"][b]:
            off = (e * P["dn_width"] + fc) * it * tb
            tiles[:, col + fc : col + fc + n] = raw[b, off : off + it * n * tb].reshape(it, n, tb)
    vals = val_fn(tiles).swapaxes(1, 2).reshape(P["I"], P["H"])
    return torch.from_numpy(vals)


def reference(x, up, down, ids, w):
    """Float32 host reference: sum_s w_s * (relu(x @ up[e_s])^2 @ down[e_s])."""
    xf = x.float()
    out = torch.zeros_like(xf)
    for r in range(xf.shape[0]):
        for s in range(ids.shape[1]):
            e = int(ids[r, s])
            h = torch.relu(xf[r] @ up[e].float()).square() * float(w[r, s])
            out[r] += h @ down[e].float()
    return out


def up_relu2_fast(
    x,
    P,
    ids,
    w,
    k,
    *,
    cpb=None,
    kw=6,
    ring=1,
    share=0.5714285714285714,
    contig=True,
    max_req=16384,
    xrows=0,
    fidelity="hifi3",
    ids32=False,
    memory_config=None,
    swap_noc=False,
    clamp_limit=None,
):
    """Bit-exact TRID-ring decode up_proj + (Clamped)ReLU^2 + routing weight -> h [1, 1, 1, k * I]."""
    device = x.device()
    H, I, banks = P["H"], P["I"], P["banks"]
    kt, it = H // TILE, I // TILE
    G, ncmax = up_groups(it, banks)
    if not 1 <= k <= 16:
        raise ValueError(f"up_relu2_fast: k must be in 1..16, got {k!r}")
    if kw < 1 or kt % kw != 0:
        raise ValueError(f"up_relu2_fast: kw={kw} must divide H//32={kt}")
    if not 1 <= ring <= 4:
        raise ValueError(f"up_relu2_fast: ring must be in 1..4, got {ring!r}")
    if fidelity not in dev_mod.FIDELITY:
        raise ValueError(f"up_relu2_fast: unknown fidelity {fidelity!r}")
    w_dtype = P.get("dtype", ttnn.bfloat4_b)
    tb = int(P.get("tb", TB))
    if fidelity == "hifi4" and w_dtype == ttnn.bfloat4_b:
        fidelity = "hifi3"
    lim_bits = 0 if (clamp_limit is None or float(clamp_limit) <= 0.0) else struct.unpack("<I", struct.pack("<f", float(clamp_limit)))[0]
    two_inv_lim_bits = 0 if lim_bits == 0 else struct.unpack("<I", struct.pack("<f", 2.0 / float(clamp_limit)))[0]

    eff_cpb = P["cpb"] if cpb is None else int(cpb)
    group_split = G > 1 and eff_cpb > k
    if group_split:
        eff_cpb = min(eff_cpb, k * G)
        max_total = -(-(k * G) // eff_cpb)
    else:
        max_slots = -(-k // eff_cpb)
        max_total = max_slots * G
    if max_total > 64:
        raise ValueError(f"up_relu2_fast: max_total={max_total} > 64")
    sa = moe_fast.split_arg(share)
    wch = ring + 1
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    h = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1, k * I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
    )
    work = moe8._work(device, P, eff_cpb)

    key = (
        "up_relu2_fast",
        dev_mod.cache_device_id(device),
        H,
        I,
        banks,
        k,
        bool(ids32),
        kw,
        eff_cpb,
        ring,
        wch,
        sa,
        bool(contig),
        max_req,
        xrows,
        fidelity,
        bool(swap_noc),
        G,
        ncmax,
        bool(group_split),
        tb,
        lim_bits,
        str(x.memory_config()),
        str(ids.memory_config()),
        str(w.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        out_pages = max(ncmax, max_total * ncmax)
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, BF_TILE, kt),
            _cb(cores, 1, w_dtype, tb, wch * kw * ncmax),
            _cb(cores, 3, ttnn.bfloat16, BF_TILE, 1),
            _cb(cores, 9, ttnn.bfloat16, BF_TILE, 1),
            _cb(cores, 10, ttnn.bfloat16, BF_TILE, 1),
            _cb(cores, 16, ttnn.bfloat16, BF_TILE, out_pages),
        ]
        if sa != 0:
            cbs.append(_cb(cores, 4, w_dtype, tb, wch * kw * ncmax))

        x_mode = moe_fast._interleaved_mode(x)
        x_incr = 1
        ct_r = [
            kt, kw, ncmax, k, eff_cpb, banks, it, int(ids32), int(contig), sa, ring, wch, max_req, xrows, G, int(group_split), x_mode, x_incr, tb,
        ]
        for t in (x, ids, w, P["up_table"]):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [
            ncmax, k, eff_cpb, banks, it, int(ids32), sa, kt, kw, int(contig), ring, wch, max_req, G, int(group_split), tb,
        ]
        for t in (h, ids, P["up_table"]):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [kt, kw, ncmax, 2, sa, x_incr, lim_bits, two_inv_lim_bits]

        vcs = dev_mod.read_vcs([(c, (b,)) for c, b, _ in work])
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (c, b, j), vc in zip(work, vcs):
            units = len(range(j, k * G, eff_cpb)) if group_split else (len(range(j, k, eff_cpb)) * G)
            rd[c.x][c.y] = [
                x.buffer_address(),
                P["up"].buffer_address(),
                P["up_table"].buffer_address(),
                ids.buffer_address(),
                w.buffer_address(),
                b,
                j,
                vc,
            ]
            wr[c.x][c.y] = [
                h.buffer_address(),
                ids.buffer_address(),
                b,
                j,
                P["up"].buffer_address(),
                P["up_table"].buffer_address(),
                vc,
            ]
            cp[c.x][c.y] = [units]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("moe_fast_up_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.WriterConfigDescriptor() if swap_noc else ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("moe_fast_up_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.ReaderConfigDescriptor() if swap_noc else ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("moe_fast_up_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_c,
                    runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=dev_mod.FIDELITY[fidelity],
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=False,
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        x_addr = x.buffer_address()
        up_addr = P["up"].buffer_address()
        tbl_addr = P["up_table"].buffer_address()
        ids_addr = ids.buffer_address()
        w_addr = w.buffer_address()
        h_addr = h.buffer_address()
        for c, _, _ in work:
            r_args = rd[c.x][c.y]
            r_args[0] = x_addr
            r_args[1] = up_addr
            r_args[2] = tbl_addr
            r_args[3] = ids_addr
            r_args[4] = w_addr
            w_args = wr[c.x][c.y]
            w_args[0] = h_addr
            w_args[1] = ids_addr
            w_args[4] = up_addr
            w_args[5] = tbl_addr

    ttnn.generic_op([x, P["up"], P["up_table"], ids, w, h], prog)
    return h


def up_relu2_rows(
    x,
    P,
    ids,
    w,
    k,
    rows,
    *,
    ids32=False,
    kw=6,
    fidelity="hifi3",
    memory_config=None,
    cpb=None,
    share=0.5714285714285714,
    clamp_limit=None,
):
    """Prefill (1 <= rows <= 32): union-of-experts up_proj + (Clamped)ReLU^2 * w -> h [1, 1, 32, u_max * I]."""
    assert 1 <= rows <= TILE and 1 <= k <= 16, (rows, k)
    device = x.device()
    E, H, I, banks = P["E"], P["H"], P["I"], P["banks"]
    assert E <= 1024, "moe_relu2 rows: at most 1024 experts"
    kt, it = H // TILE, I // TILE
    kw = moe8._fit_kw(kt, kw)
    w_dtype = P.get("dtype", ttnn.bfloat4_b)
    tb = int(P.get("tb", TB))
    if fidelity == "hifi4" and w_dtype == ttnn.bfloat4_b:
        fidelity = "hifi3"
    lim_bits = 0 if (clamp_limit is None or float(clamp_limit) <= 0.0) else struct.unpack("<I", struct.pack("<f", float(clamp_limit)))[0]
    two_inv_lim_bits = 0 if lim_bits == 0 else struct.unpack("<I", struct.pack("<f", 2.0 / float(clamp_limit)))[0]
    G, ncmax = up_groups(it, banks)
    eff_cpb = P["cpb"] if cpb is None else int(cpb)
    sa = moe_fast.split_arg(share)
    um = moe8.u_max(P, rows, k)
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    h = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, TILE, um * I]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
    )
    work = moe8._work(device, P, eff_cpb)
    key = (
        "up_relu2_rows",
        dev_mod.cache_device_id(device),
        E,
        H,
        I,
        banks,
        k,
        rows,
        bool(ids32),
        kw,
        eff_cpb,
        sa,
        fidelity,
        tb,
        lim_bits,
        str(x.memory_config()),
        str(ids.memory_config()),
        str(w.memory_config()),
        str(mc),
    )
    prog = _PROGRAMS.get(key)
    if prog is None:
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c, _, _ in work])
        off_c = -(-(6208 + 128 + 4 * E) // 16) * 16
        rscr = -(-(off_c + 64 * um) // 64) * 64
        wscr = -(-(4096 + 128 + 2 * E + 63) // 64) * 64 + 64
        cbs = [
            _cb(cores, 0, ttnn.bfloat16, BF_TILE, kt),
            _cb(cores, 1, w_dtype, tb, 3 * kw * ncmax),
            _cb(cores, 2, ttnn.bfloat16, BF_TILE, 2),
            _cb(cores, 3, ttnn.bfloat16, BF_TILE, 1),
            _cb(cores, 9, ttnn.bfloat16, rscr, 1),
            _cb(cores, 10, ttnn.bfloat16, wscr, 1),
            _cb(cores, 16, ttnn.bfloat16, BF_TILE, 2 * ncmax),
        ]
        if sa != 0:
            cbs.append(_cb(cores, 4, w_dtype, tb, 3 * kw * ncmax))
        ct_r = [kt, kw, ncmax, k, eff_cpb, banks, it, int(ids32), rows, E, sa, G, tb]
        for t in (x, ids, w, P["up_table"]):
            ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_w = [ncmax, k, eff_cpb, banks, it, int(ids32), rows, E, G, kt, kw, sa, tb]
        for t in (h, ids, P["up_table"]):
            ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        ct_c = [kt, kw, ncmax, sa, lim_bits, two_inv_lim_bits]

        vcs = dev_mod.read_vcs([(c, (b,)) for c, b, _ in work])
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for (c, b, j), vc in zip(work, vcs):
            rd[c.x][c.y] = [
                x.buffer_address(),
                P["up"].buffer_address(),
                P["up_table"].buffer_address(),
                ids.buffer_address(),
                w.buffer_address(),
                b,
                j,
                vc,
            ]
            wr[c.x][c.y] = [
                h.buffer_address(),
                ids.buffer_address(),
                b,
                j,
                P["up"].buffer_address(),
                P["up_table"].buffer_address(),
                vc,
            ]
            cp[c.x][c.y] = [0]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=_source("moe_upr_reader.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_r,
                    runtime_args=rd,
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("moe_upr2_writer.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_w,
                    runtime_args=wr,
                    config=ttnn.WriterConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=_source("moe_upr_compute.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                    core_ranges=cores,
                    compile_time_args=ct_c,
                    runtime_args=cp,
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=dev_mod.FIDELITY[fidelity],
                        math_approx_mode=False,
                        fp32_dest_acc_en=True,
                        dst_full_sync_en=True,
                    ),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _PROGRAMS[key] = prog
    else:
        rd, wr = prog.kernels[0].runtime_args, prog.kernels[1].runtime_args
        x_addr = x.buffer_address()
        up_addr = P["up"].buffer_address()
        tbl_addr = P["up_table"].buffer_address()
        ids_addr = ids.buffer_address()
        w_addr = w.buffer_address()
        h_addr = h.buffer_address()
        for c, _, _ in work:
            r_args = rd[c.x][c.y]
            r_args[0] = x_addr
            r_args[1] = up_addr
            r_args[2] = tbl_addr
            r_args[3] = ids_addr
            r_args[4] = w_addr
            w_args = wr[c.x][c.y]
            w_args[0] = h_addr
            w_args[1] = ids_addr
            w_args[4] = up_addr
            w_args[5] = tbl_addr

    ttnn.generic_op([x, P["up"], P["up_table"], ids, w, h], prog)
    return h
