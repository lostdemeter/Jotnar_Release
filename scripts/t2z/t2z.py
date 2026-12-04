#!/usr/bin/env python3
"""t2z — lossless T2 model container (prototype).

Packs the exact T2 planes of a layer (or a whole model cache) into one .t2z
file together with the Jotnar listing(s), and verifies a byte-identical round
trip.

Codecs:
  * dict16  — per-tensor dictionary + 16-bit index (L0)
  * auto    — per-tensor dictionary + ceil(log2 K) bit-packed index (L1)
  * rans    — planned (L2)

No arithmetic changes.  The decoded planes are bit-identical to the input;
the container is a storage codec, not a requantisation.

Container layout (little-endian):

    magic        "T2Z1"
    u32          header_len
    header_len   JSON header
    data section:
        graph bytes (one or more, e.g. model.jotnar + layer/head listings)
        per tensor:
            dict   s[K] i8, e[K] u16, m[K] i32, z[K] u8   (8*K bytes)
            stream ceil(n*bits/8) bytes
    sha256       over every byte before the footer

Tensor dictionary and stream offsets in the header are relative to the
start of the data section, so the JSON length does not affect them.

Usage:
    # one layer
    python3 t2z.py pack --cache /tmp/opencode/qwen_cache/layer0 \
        --listing demos/qwen2-7b/layer0-t2.asm --graph demos/qwen2-7b/layer0-t2.asm \
        --out layer0.t2z --bits auto

    # whole model
    python3 t2z.py pack --model /tmp/opencode/qwen_cache \
        --layer-listing demos/qwen2-7b/layer0-t2.asm \
        --head-listing demos/qwen2-7b/head-t2.asm \
        --out qwen2-7b.t2z --bits auto

    python3 t2z.py verify --packed qwen2-7b.t2z --model /tmp/opencode/qwen_cache
    python3 t2z.py info --packed qwen2-7b.t2z
    python3 t2z.py census --cache /tmp/opencode/qwen_cache/layer0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MAGIC = b"T2Z1"
FORMAT = "t2z/1"
K_LATTICE = 512
BIAS = 32768
M_BITS = 30

IN_RE = re.compile(r"^IN\s+(\w+)\s+AS\s+(?:T2|T|I):\[([0-9,]+)\]", re.M)
LAYER_RE = re.compile(r"^layer(\d+)$")

RANS_SRC = Path(__file__).with_name("rans.c")
RANS_BIN = Path(__file__).with_name("rans")


def ensure_rans() -> Path:
    if not RANS_BIN.exists() or RANS_BIN.stat().st_mtime < RANS_SRC.stat().st_mtime:
        subprocess.run(["cc", "-O2", "-o", str(RANS_BIN), str(RANS_SRC)], check=True)
    return RANS_BIN


def rans_encode_file(raw: Path, k: int, n: int, out: Path) -> None:
    ensure_rans()
    subprocess.run([str(RANS_BIN), "encode", str(raw), str(k), str(n), str(out)], check=True)


def rans_decode_file(enc: Path, out: Path) -> None:
    ensure_rans()
    subprocess.run([str(RANS_BIN), "decode", str(enc), str(out)], check=True)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_range(h, mv, start: int, end: int, chunk: int = 1 << 20) -> None:
    for off in range(start, end, chunk):
        h.update(mv[off : min(off + chunk, end)])


def gguf_module():
    try:
        import gguf
        return gguf
    except ImportError:
        path = os.environ.get("GGUF_PY") or "/home/balrog/Documents/OpenCode/llama.cpp-dory/gguf-py"
        if path not in sys.path:
            sys.path.insert(0, path)
        import gguf
        return gguf


def plane_hashes(s: np.ndarray, e: np.ndarray, m: np.ndarray, z: np.ndarray) -> dict:
    """Canonical hash of the four decoded planes."""
    return {
        "s": sha256_bytes(np.ascontiguousarray(s, dtype=np.int8).tobytes()),
        "e": sha256_bytes(np.ascontiguousarray(e, dtype="<u2").tobytes()),
        "m": sha256_bytes(np.ascontiguousarray(m, dtype="<i4").tobytes()),
        "z": sha256_bytes(np.ascontiguousarray(z, dtype=np.uint8).tobytes()),
    }


def read_bits(path: Path, n: int, *, signed: bool) -> np.ndarray:
    """Read a 1-bit plane that may be packed (n/8 bytes) or raw (n bytes)."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size == n:
        if signed:
            return np.where(raw > 0, 1, -1).astype(np.int8)
        return raw.astype(np.uint8)
    if raw.size == (n + 7) // 8:
        bits = np.unpackbits(raw, bitorder="little")[:n]
        if signed:
            return np.where(bits > 0, 1, -1).astype(np.int8)
        return bits.astype(np.uint8)
    raise ValueError(f"{path}: size {raw.size}, want {n} or {(n + 7) // 8}")


def read_planes(d: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mp = d / f"{name}.m.bin"
    if not mp.exists():
        raise FileNotFoundError(mp)
    m = np.fromfile(mp, dtype="<i4")
    n = int(m.size)

    ep = d / f"{name}.e.bin"
    eraw = np.fromfile(ep, dtype=np.uint8)
    if eraw.size == 2 * n:
        e = np.frombuffer(eraw.tobytes(), dtype="<u2").astype(np.uint16)
    elif eraw.size == 4 * n:
        e = np.frombuffer(eraw.tobytes(), dtype="<i4").astype(np.int64)
        if e.min() < 0 or e.max() > 65535:
            raise ValueError(f"{ep}: exponent outside 0..65535")
        e = e.astype(np.uint16)
    else:
        raise ValueError(f"{ep}: size {eraw.size}, want {2 * n} or {4 * n}")

    s = read_bits(d / f"{name}.s.bin", n, signed=True)
    z = read_bits(d / f"{name}.z.bin", n, signed=False)
    return s, e, m, z


def make_key(
    s: np.ndarray,
    e: np.ndarray,
    m: np.ndarray,
    z: np.ndarray,
    m_lo: int | None = None,
) -> np.ndarray:
    """Pack (s,z,e,m) into a unique int64 key.

    `m_lo` must be the tensor-wide minimum when this is called on chunks; a
    per-chunk minimum would make the same absolute m map to different keys.
    """
    m64 = m.astype(np.int64)
    lo = int(m64.min()) if m_lo is None else m_lo
    span = int(m64.max()) - lo
    if span >= (1 << 32):
        raise ValueError("mantissa span exceeds 32 bits")
    return (
        (((s.astype(np.int64) + 1) * 2 + z.astype(np.int64)) << 48)
        | (e.astype(np.int64) << 32)
        | (m64 - lo)
    )


def bits_for(k: int) -> int:
    return max(1, int(math.ceil(math.log2(max(k, 2)))))


def pack_indices(idx: np.ndarray, bits: int) -> bytes:
    if bits == 16:
        return idx.astype("<u2").tobytes()
    shifts = np.arange(bits, dtype=np.uint64)
    bm = ((idx.astype(np.uint64)[:, None] >> shifts) & 1).astype(np.uint8)
    return np.packbits(bm.reshape(-1), bitorder="little").tobytes()


def unpack_indices(stream: bytes, n: int, bits: int) -> np.ndarray:
    if bits == 16:
        return np.frombuffer(stream, dtype="<u2", count=n).astype(np.int64)
    raw = np.frombuffer(stream, dtype=np.uint8)
    ba = np.unpackbits(raw, bitorder="little")[: n * bits].reshape(n, bits)
    shifts = np.arange(bits, dtype=np.uint64)
    return (ba.astype(np.uint64) << shifts).sum(axis=1).astype(np.int64)


def tensor_names(d: Path) -> list[str]:
    return sorted(p.name[: -len(".e.bin")] for p in d.glob("*.e.bin"))


def parse_shapes(listing: Path | None) -> dict[str, list[int]]:
    if not listing or not listing.exists():
        return {}
    text = listing.read_text()
    out: dict[str, list[int]] = {}
    for name, dims in IN_RE.findall(text):
        out[name] = [int(x) for x in dims.split(",") if x]
    return out


def dir_tensors(d: Path, listing: Path | None, allowed: set[str] | None = None) -> list[dict]:
    shapes = parse_shapes(listing)
    out = []
    for name in tensor_names(d):
        if allowed is not None and name not in allowed:
            continue
        s, e, m, z = read_planes(d, name)
        out.append(
            {
                "dir": d.name,
                "name": name,
                "shape": shapes.get(name, [int(s.size)]),
                "n": int(s.size),
                "s": s,
                "e": e,
                "m": m,
                "z": z,
            }
        )
    return out


def iter_dir_specs(d: Path, listing: Path | None, allowed: set[str] | None = None):
    """Yield tensor metadata without loading the planes."""
    shapes = parse_shapes(listing)
    for name in tensor_names(d):
        if allowed is not None and name not in allowed:
            continue
        mp = d / f"{name}.m.bin"
        n = mp.stat().st_size // 4
        yield {
            "dir": d.name,
            "_dir": d,
            "name": name,
            "shape": shapes.get(name, [n]),
            "n": n,
        }


def model_dirs(root: Path, only: set[str] | None) -> list[Path]:
    layers = []
    for p in root.iterdir():
        if p.is_dir() and LAYER_RE.match(p.name):
            layers.append((int(LAYER_RE.match(p.name).group(1)), p))
    layers.sort()
    out = [p for _, p in layers]
    if (root / "head").is_dir():
        out.append(root / "head")
    if only:
        out = [p for p in out if p.name in only]
    return out


def model_manifest(root: Path, dirs: list[Path], total_n: int | None = None) -> bytes:
    lines = [
        "MODEL qwen2-7b-instruct",
        "FORMAT t2z/1",
        "K 512",
        "BIAS 32768",
        "T2 30",
        f"LAYERS {sum(1 for d in dirs if LAYER_RE.match(d.name))}",
    ]
    for d in dirs:
        if LAYER_RE.match(d.name):
            lines.append(f"LAYER {int(LAYER_RE.match(d.name).group(1))} layer0-t2.asm weights={d.name}/*")
    for d in dirs:
        if d.name == "head":
            lines.append("HEAD head-t2.asm weights=head/HEAD,head/R")
    if total_n:
        lines.append(f"PARAMS {total_n}")
    lines.append("NOTE embed_tokens is not packed in this build")
    return ("\n".join(lines) + "\n").encode()


def build_tensor(t: dict, bits_mode: str, chunk: int = 1_048_576) -> tuple[dict, bytes]:
    """Build one tensor's dictionary + index stream in bounded memory.

    Two passes over the in-memory planes:
      1. collect the global distinct symbols (a few thousand) in a dict;
      2. map each chunk to indices and bit-pack it.

    `chunk` is divisible by 8, so a `bits`-wide chunk ends on a byte boundary
    and the per-chunk byte strings concatenate without a bit reservoir.
    """
    s, e, m, z = t["s"], t["e"], t["m"], t["z"]
    n = int(t["n"])
    m_lo = int(m.min())

    table: dict[int, tuple[int, int, int, int]] = {}
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        key = make_key(s[st:en], e[st:en], m[st:en], z[st:en], m_lo)
        uk, first = np.unique(key, return_index=True)
        for j, kk in enumerate(uk.tolist()):
            if kk not in table:
                fi = st + int(first[j])
                table[kk] = (int(s[fi]), int(e[fi]), int(m[fi]), int(z[fi]))

    keys = np.fromiter(sorted(table), dtype=np.int64, count=len(table))
    k = int(keys.size)
    use_rans = bits_mode == "rans"
    bits = 0 if use_rans else (16 if bits_mode == "16" else bits_for(k))

    ds = np.fromiter((table[kk][0] for kk in keys.tolist()), dtype=np.int8, count=k)
    de = np.fromiter((table[kk][1] for kk in keys.tolist()), dtype="<u2", count=k)
    dm = np.fromiter((table[kk][2] for kk in keys.tolist()), dtype="<i4", count=k)
    dz = np.fromiter((table[kk][3] for kk in keys.tolist()), dtype=np.uint8, count=k)

    raw_path = enc_path = None
    rf = None
    if use_rans:
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=".u16")
        raw_path = Path(tf.name)
        tf.close()
        enc_path = raw_path.with_suffix(".rans")
        rf = open(raw_path, "wb")
    try:
        stream = bytearray()
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            key = make_key(s[st:en], e[st:en], m[st:en], z[st:en], m_lo)
            idx = np.searchsorted(keys, key).astype(np.int64)
            if use_rans:
                rf.write(np.asarray(idx, dtype="<u2").tobytes())
            else:
                stream += pack_indices(idx, bits)
        if use_rans:
            rf.close()
            rf = None
            rans_encode_file(raw_path, k, n, enc_path)
            stream = bytearray(enc_path.read_bytes())
    finally:
        if rf is not None:
            rf.close()
        if raw_path is not None:
            raw_path.unlink(missing_ok=True)
        if enc_path is not None:
            enc_path.unlink(missing_ok=True)

    dblob = b"".join(
        [
            np.ascontiguousarray(ds).tobytes(),
            np.ascontiguousarray(de).tobytes(),
            np.ascontiguousarray(dm).tobytes(),
            np.ascontiguousarray(dz).tobytes(),
        ]
    )
    meta = {
        "dir": t["dir"],
        "name": t["name"],
        "key": f"{t['dir']}/{t['name']}",
        "shape": t["shape"],
        "n": n,
        "k": k,
        "bits": bits,
        "entropy": "rans" if use_rans else "fixed",
        "dict_rel": None,
        "dict_len": len(dblob),
        "stream_rel": None,
        "stream_len": len(stream),
        "plane_sha256": plane_hashes(s, e, m, z),
        "packed_sha256": sha256_bytes(dblob + bytes(stream)),
    }
    return meta, dblob + bytes(stream)


# ---------------------------------------------------------------------------
# Source codec (S): exact bf16/fp16 bits from safetensors
# ---------------------------------------------------------------------------

def load_wmap(snapshot: Path) -> dict[str, str]:
    idxp = snapshot / "model.safetensors.index.json"
    if idxp.exists():
        return json.load(open(idxp))["weight_map"]
    files = sorted(snapshot.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no .safetensors under {snapshot}")
    out = {}
    for p in files:
        out[p.name] = p.name
    return out


def hf_specs(snapshot: Path, wmap: dict[str, str]) -> list[dict]:
    from safetensors import safe_open

    specs = []
    for shard in sorted(set(wmap.values())):
        with safe_open(str(snapshot / shard), framework="pt") as f:
            names = sorted(n for n, s in wmap.items() if s == shard)
            for name in names:
                shape = list(f.get_slice(name).get_shape())
                n = int(np.prod(shape)) if shape else 1
                specs.append({"dir": "hf", "name": name, "shape": shape, "n": n, "shard": shard})
    return specs


def hf_bits(t) -> tuple[np.ndarray, str]:
    """Exact 16-bit patterns for a bf16/fp16 torch tensor."""
    import torch

    if t.dtype == torch.bfloat16:
        u = t.view(torch.int16).numpy().view(np.uint16)
        return u.reshape(-1), "bfloat16"
    if t.dtype == torch.float16:
        u = t.view(torch.int16).numpy().view(np.uint16)
        return u.reshape(-1), "float16"
    if t.dtype == torch.float32:
        raise SystemExit("f32 source is not wired yet; expected bf16/fp16")
    raise SystemExit(f"unsupported source dtype {t.dtype}")


def build_source_tensor(u16: np.ndarray, meta: dict, bits_mode: str, chunk: int = 1_048_576):
    """Dictionary-code exact 16-bit source patterns."""
    n = int(u16.size)
    counts = np.bincount(u16, minlength=65536)
    uniq = np.nonzero(counts)[0].astype(np.uint16)
    k = int(uniq.size)
    use_rans = bits_mode == "rans"
    bits = 0 if use_rans else (16 if bits_mode == "16" else bits_for(k))

    raw_path = enc_path = None
    rf = None
    if use_rans:
        tf = tempfile.NamedTemporaryFile(delete=False, suffix=".u16")
        raw_path = Path(tf.name)
        tf.close()
        enc_path = raw_path.with_suffix(".rans")
        rf = open(raw_path, "wb")
    try:
        stream = bytearray()
        for st in range(0, n, chunk):
            en = min(st + chunk, n)
            idx = np.searchsorted(uniq, u16[st:en]).astype(np.int64)
            if use_rans:
                rf.write(np.asarray(idx, dtype="<u2").tobytes())
            else:
                stream += pack_indices(idx, bits)
        if use_rans:
            rf.close()
            rf = None
            rans_encode_file(raw_path, k, n, enc_path)
            stream = bytearray(enc_path.read_bytes())
    finally:
        if rf is not None:
            rf.close()
        if raw_path is not None:
            raw_path.unlink(missing_ok=True)
        if enc_path is not None:
            enc_path.unlink(missing_ok=True)

    dblob = uniq.astype("<u2").tobytes()
    meta = dict(meta)
    meta.update(
        {
            "codec": "s16",
            "k": k,
            "bits": bits,
            "entropy": "rans" if use_rans else "fixed",
            "dict_len": len(dblob),
            "stream_len": len(stream),
            "source_sha256": sha256_bytes(np.ascontiguousarray(u16, dtype="<u2").tobytes()),
        }
    )
    return meta, dblob + bytes(stream)


def qwen2_profile() -> dict:
    return {
        "model": "Qwen2-7B-Instruct",
        "source_dtype": "bfloat16",
        "t2": {"k": 512, "bias": 32768, "m": 30},
        "hidden": 3584,
        "layers": 28,
        "heads": 28,
        "kv_heads": 4,
        "head_dim": 128,
        "intermediate": 18944,
        "vocab": 152064,
        "prompt_tokens": 5,
        "scale": "1/sqrt(128)",
        "transform_notes": (
            "WQ=q.T[:,PQ]*scale; BQ=tile(qb)[:,PQ]*scale; WK=k.T[:,PK]; "
            "BK=tile(kb)[:,PK]; WV=v.T; BV=tile(vb); WO=o.T; "
            "WGATE=gate.T; WUP=up.T; WDOWN=down.T; LN1=input_ln; "
            "LN2=post_ln; HEAD=lm_head.T; R=final_norm"
        ),
    }


def model_manifest_hf(specs: list[dict], total_n: int) -> bytes:
    lines = [
        "MODEL qwen2-7b-instruct",
        "FORMAT t2z/1",
        "CODEC s16 (exact bf16/fp16 source patterns)",
        "K 512",
        "BIAS 32768",
        "T2 30",
        "LAYERS 28",
        f"TENSORS {len(specs)}",
        f"PARAMS {total_n}",
        "NOTE constants are exact source tensors; T2 streams are derived by qwen2_profile.json",
    ]
    return ("\n".join(lines) + "\n").encode()


def cmd_pack_hf(args: argparse.Namespace) -> int:
    from safetensors import safe_open

    snapshot = Path(args.snapshot)
    wmap = load_wmap(snapshot)
    specs = hf_specs(snapshot, wmap)
    if args.only:
        pats = [p for p in args.only.split(",") if p]
        specs = [s for s in specs if any(p in s["name"] for p in pats)]
    if not specs:
        raise SystemExit("no source tensors selected")
    total_n = sum(s["n"] for s in specs)
    out = Path(args.out)

    graphs: list[tuple[str, bytes]] = [
        ("model.jotnar", model_manifest_hf(specs, total_n)),
        ("qwen2_profile.json", json.dumps(qwen2_profile(), indent=2).encode()),
    ]
    for lp in (args.layer_listing, args.head_listing):
        if lp and Path(lp).exists():
            graphs.append((Path(lp).name, Path(lp).read_bytes()))

    data_tmp = out.with_suffix(out.suffix + ".data.tmp")
    metas: list[dict] = []
    rel = 0
    graph_meta = []
    t0 = time.time()
    print(f"packing {len(specs)} source tensors ({total_n:,} params) ...", flush=True)
    try:
        with open(data_tmp, "wb") as df:
            for name, blob in graphs:
                graph_meta.append(
                    {"name": name, "rel": rel, "len": len(blob), "sha256": sha256_bytes(blob)}
                )
                df.write(blob)
                rel += len(blob)

            cur_shard = None
            f = None
            try:
                for i, spec in enumerate(specs, 1):
                    shard = spec["shard"]
                    if shard != cur_shard:
                        if f is not None:
                            f.__exit__(None, None, None)
                        f = safe_open(str(snapshot / shard), framework="pt")
                        f.__enter__()
                        cur_shard = shard
                    t = f.get_tensor(spec["name"])
                    u16, dtype = hf_bits(t)
                    meta, blob = build_source_tensor(u16, spec, args.bits)
                    del t, u16
                    meta["dtype"] = dtype
                    meta["dict_rel"] = rel
                    meta["stream_rel"] = rel + meta["dict_len"]
                    df.write(blob)
                    rel += len(blob)
                    metas.append(meta)
                    if i % 20 == 0 or i == len(specs):
                        print(
                            f"  {i}/{len(specs)} {meta['name']} n={meta['n']:,} "
                            f"k={meta['k']} bits={meta['bits']} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )
            finally:
                if f is not None:
                    f.__exit__(None, None, None)

        header = {
            "format": FORMAT,
            "k": K_LATTICE,
            "bias": BIAS,
            "m_bits": M_BITS,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": str(snapshot),
            "codec": "s16",
            "graphs": graph_meta,
            "tensors": metas,
            "data_len": rel,
        }
        hjson = json.dumps(header, separators=(",", ":")).encode()
        h = hashlib.sha256()
        with open(out, "wb") as f:
            head = MAGIC + struct.pack("<I", len(hjson)) + hjson
            f.write(head)
            h.update(head)
            with open(data_tmp, "rb") as df:
                for chunk in iter(lambda: df.read(1 << 20), b""):
                    f.write(chunk)
                    h.update(chunk)
            f.write(h.digest())
    finally:
        if data_tmp.exists():
            data_tmp.unlink()

    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
    print(f"  tensors={len(metas)} params={total_n:,} symbols={sum(m['k'] for m in metas):,}")
    print(f"  data={rel} header={len(hjson)} graphs={len(graph_meta)}")
    print(f"  bits/param={rel * 8 / total_n:.3f}")
    return 0


# ---------------------------------------------------------------------------
# Derive the Jotnar T2 streams from the exact source container
# ---------------------------------------------------------------------------

DH = 128
S_PROMPT = 5
H_QWEN = 3584
INTER_QWEN = 18944
KVD_QWEN = 512
NH_QWEN = 28
NKV_QWEN = 4
PHI = (1 + 5 ** 0.5) / 2
LNPHI = np.log(PHI)


def read_source_bits(mv, meta: dict, tmpdir: Path | None = None) -> np.ndarray:
    if tmpdir is None:
        with tempfile.TemporaryDirectory(prefix="t2z-src-") as td:
            return read_source_bits(mv, meta, Path(td))
    k, n = meta["k"], meta["n"]
    dblob = bytes(mv[meta["dict_rel"] : meta["dict_rel"] + meta["dict_len"]])
    uniq = np.frombuffer(dblob, dtype="<u2", count=k)
    out = np.empty(n, dtype=np.uint16)
    for st, idx in iter_meta_indices(mv, meta, tmpdir):
        out[st : st + idx.size] = uniq[idx]
    return out.reshape(meta["shape"])


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32)
    return (u << 16).view(np.float32)


def perm(n_heads: int) -> np.ndarray:
    idx = np.empty(DH, dtype=int)
    idx[0::2] = np.arange(DH // 2)
    idx[1::2] = np.arange(DH // 2, DH)
    return np.concatenate([h * DH + idx for h in range(n_heads)])


def encode_cache(v: np.ndarray, m_bits: int = 30):
    """Reproduce chain_layers.py::enc_to exactly."""
    flat = np.asarray(v, dtype=np.float64).reshape(-1)
    a = np.abs(flat)
    z = (a == 0).astype(np.uint8)
    e = np.clip(
        np.round(K_LATTICE * np.log(a + 1e-15) / LNPHI).astype(np.int64) + BIAS,
        0,
        65535,
    )
    base = PHI ** ((e - BIAS) / K_LATTICE)
    m = np.clip(
        np.round((a / base - 1.0) * (1 << m_bits)).astype(np.int64),
        -(1 << m_bits),
        (1 << m_bits) - 1,
    )
    s = np.where(flat >= 0, 1, -1).astype(np.int8)
    s[z != 0] = 1
    e[z != 0] = BIAS
    m[z != 0] = 0
    return s.reshape(np.shape(v)), e.astype(np.uint16).reshape(np.shape(v)), m.astype(np.int32).reshape(np.shape(v)), z.reshape(np.shape(v))


def derive_layer_streams(i: int, src: dict[str, np.ndarray]) -> dict[str, tuple]:
    p = f"model.layers.{i}."

    def g(suffix: str) -> np.ndarray:
        return bf16_to_f32(src[p + suffix])

    qw, qb = g("self_attn.q_proj.weight"), g("self_attn.q_proj.bias")
    kw, kb = g("self_attn.k_proj.weight"), g("self_attn.k_proj.bias")
    vw, vb = g("self_attn.v_proj.weight"), g("self_attn.v_proj.bias")
    ow = g("self_attn.o_proj.weight")
    gw, uw, dw = g("mlp.gate_proj.weight"), g("mlp.up_proj.weight"), g("mlp.down_proj.weight")
    ln1, ln2 = g("input_layernorm.weight"), g("post_attention_layernorm.weight")

    scale = 1.0 / np.sqrt(DH)
    pq, pk = perm(NH_QWEN), perm(NKV_QWEN)
    tiles = lambda b: np.tile(b, (S_PROMPT, 1))

    streams = {
        "WQ": np.ascontiguousarray(qw.T)[:, pq] * scale,
        "BQ": tiles(qb)[:, pq] * scale,
        "WK": np.ascontiguousarray(kw.T)[:, pk],
        "BK": tiles(kb)[:, pk],
        "WV": np.ascontiguousarray(vw.T),
        "BV": tiles(vb),
        "WO": np.ascontiguousarray(ow.T),
        "WGATE": np.ascontiguousarray(gw.T),
        "WUP": np.ascontiguousarray(uw.T),
        "WDOWN": np.ascontiguousarray(dw.T),
        "LN1": ln1,
        "LN2": ln2,
    }
    return {name: encode_cache(val) for name, val in streams.items()}


def derive_head_streams(src: dict[str, np.ndarray]) -> dict[str, tuple]:
    lm = bf16_to_f32(src["lm_head.weight"])
    r = bf16_to_f32(src["model.norm.weight"])
    return {"HEAD": encode_cache(np.ascontiguousarray(lm.T)), "R": encode_cache(r)}


def layer_source_names(i: int) -> list[str]:
    p = f"model.layers.{i}."
    return [
        p + "self_attn.q_proj.weight",
        p + "self_attn.q_proj.bias",
        p + "self_attn.k_proj.weight",
        p + "self_attn.k_proj.bias",
        p + "self_attn.v_proj.weight",
        p + "self_attn.v_proj.bias",
        p + "self_attn.o_proj.weight",
        p + "mlp.gate_proj.weight",
        p + "mlp.up_proj.weight",
        p + "mlp.down_proj.weight",
        p + "input_layernorm.weight",
        p + "post_attention_layernorm.weight",
    ]


def compare_stream(cache_dir: Path, name: str, derived: tuple) -> tuple[bool, str]:
    s, e, m, z = derived
    cs, ce, cm, cz = read_planes(cache_dir, name)
    ok = (
        np.array_equal(s.reshape(-1), cs)
        and np.array_equal(e.reshape(-1), ce)
        and np.array_equal(m.reshape(-1), cm)
        and np.array_equal(z.reshape(-1), cz)
    )
    return ok, name


def cmd_derive(args: argparse.Namespace) -> int:
    p = Path(args.packed)
    cache = Path(args.cache)
    f, mm, header, data_start, footer_ok = open_container(p)
    mv = None
    try:
        if not footer_ok:
            print(f"FAIL {p}: footer sha256 mismatch")
            return 1
        mv = memoryview(mm)[data_start : data_start + header["data_len"]]
        byname = {m["name"]: m for m in header["tensors"]}

        def read_names(names: list[str]) -> dict[str, np.ndarray]:
            out = {}
            for n in names:
                if n not in byname:
                    raise SystemExit(f"source tensor missing: {n}")
                out[n] = read_source_bits(mv, byname[n])
            return out

        targets = []
        if args.layer == "all":
            targets = [(str(i), f"layer{i}", derive_layer_streams) for i in range(28)]
            targets.append(("head", "head", derive_head_streams))
        elif args.layer == "head":
            targets = [("head", "head", derive_head_streams)]
        else:
            i = int(args.layer)
            targets = [(str(i), f"layer{i}", derive_layer_streams)]

        all_ok = True
        for key, cache_name, fn in targets:
            if key == "head":
                names = ["lm_head.weight", "model.norm.weight"]
                src = read_names(names)
                streams = derive_head_streams(src)
            else:
                src = read_names(layer_source_names(int(key)))
                streams = derive_layer_streams(int(key), src)
            print(f"== {cache_name} ({len(streams)} streams)")
            for name in sorted(streams):
                ok, _ = compare_stream(cache / cache_name, name, streams[name])
                all_ok &= ok
                print(f"   {'OK ' if ok else 'FAIL'} {name}")
        print("ALL EXACT" if all_ok else "MISMATCH")
        return 0 if all_ok else 1
    finally:
        if mv is not None:
            mv.release()
        mm.close()
        f.close()


GGUF_STREAM_MAP = {
    "token_embd.weight": "embed",
    "output_norm.weight": "R",
    "output.weight": "HEAD",
    "blk.{i}.attn_norm.weight": "LN1",
    "blk.{i}.ffn_norm.weight": "LN2",
    "blk.{i}.attn_q.weight": "WQ",
    "blk.{i}.attn_q.bias": "BQ",
    "blk.{i}.attn_k.weight": "WK",
    "blk.{i}.attn_k.bias": "BK",
    "blk.{i}.attn_v.weight": "WV",
    "blk.{i}.attn_v.bias": "BV",
    "blk.{i}.attn_output.weight": "WO",
    "blk.{i}.ffn_gate.weight": "WGATE",
    "blk.{i}.ffn_up.weight": "WUP",
    "blk.{i}.ffn_down.weight": "WDOWN",
}


def gguf_profile(reader, total_n: int) -> dict:
    counts: dict[str, int] = {}
    for t in reader.tensors:
        name = t.tensor_type.name
        counts[name] = counts.get(name, 0) + 1
    try:
        version = int(reader.fields["GGUF.version"].data[0])
    except Exception:
        version = None
    return {
        "format": "gguf",
        "version": version,
        "tensor_count": len(reader.tensors),
        "params": total_n,
        "quantization": counts,
        "stream_map": GGUF_STREAM_MAP,
        "dequant_note": (
            "GGUF blocks are preserved losslessly. T2 materialization requires a "
            "runtime dequantizer for Q5_K/Q6_K (and pass-through for F32)."
        ),
    }


def gguf_manifest(reader, input_path: Path, source_sha: str) -> dict:
    devices = []
    for t in sorted(reader.tensors, key=lambda x: int(x.data_offset)):
        devices.append(
            {
                "name": t.name,
                "tensor_type": t.tensor_type.name,
                "shape": [int(x) for x in t.shape],
                "n_elements": int(t.n_elements),
                "n_bytes": int(t.n_bytes),
                "data_offset": int(t.data_offset),
            }
        )
    try:
        version = int(reader.fields["GGUF.version"].data[0])
    except Exception:
        version = None
    return {
        "format": "gguf",
        "source": str(input_path),
        "source_sha256": source_sha,
        "file_size": input_path.stat().st_size,
        "version": version,
        "data_offset": int(reader.data_offset),
        "tensor_count": len(devices),
        "metadata_keys": sorted(reader.fields.keys()),
        "tensors": devices,
    }


def cmd_pack_gguf(args: argparse.Namespace) -> int:
    gguf = gguf_module()
    inp = Path(args.input)
    out = Path(args.out)
    if not inp.exists():
        raise SystemExit(f"missing input {inp}")
    source_sha = sha256_file(inp)
    reader = gguf.GGUFReader(str(inp))
    tensors = sorted(reader.tensors, key=lambda t: int(t.data_offset))
    total_n = sum(int(t.n_elements) for t in tensors)

    profile = gguf_profile(reader, total_n)
    manifest = gguf_manifest(reader, inp, source_sha)
    model_text = (
        "MODEL qwen2-7b-instruct (GGUF)\n"
        "FORMAT t2z/1\n"
        "CODEC gguf-raw\n"
        f"TENSORS {len(tensors)}\n"
        f"PARAMS {total_n}\n"
        "NOTE GGUF payload preserved losslessly; dequant profile maps tensors to Jotnar streams\n"
    ).encode()
    graphs = [
        ("model.jotnar", model_text),
        ("qwen2_gguf_profile.json", json.dumps(profile, indent=2).encode()),
        ("gguf_manifest.json", json.dumps(manifest, indent=2).encode()),
    ]
    for lp in (args.layer_listing, args.head_listing):
        if lp and Path(lp).exists():
            graphs.append((Path(lp).name, Path(lp).read_bytes()))

    data_tmp = out.with_suffix(out.suffix + ".data.tmp")
    metas: list[dict] = []
    graph_meta = []
    rel = 0
    gmeta = {
        "file_size": inp.stat().st_size,
        "source_sha256": source_sha,
        "data_offset": int(reader.data_offset),
        "tensor_count": len(tensors),
    }
    t0 = time.time()
    print(f"packing GGUF {inp} ({inp.stat().st_size:,} bytes, {len(tensors)} tensors) ...", flush=True)
    try:
        with open(data_tmp, "wb") as df, open(inp, "rb") as rawf:
            mm = mmap.mmap(rawf.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                for name, blob in graphs:
                    graph_meta.append(
                        {"name": name, "rel": rel, "len": len(blob), "sha256": sha256_bytes(blob)}
                    )
                    df.write(blob)
                    rel += len(blob)

                prefix = mm[: int(reader.data_offset)]
                gmeta.update(
                    {
                        "prefix_rel": rel,
                        "prefix_len": len(prefix),
                        "prefix_sha256": sha256_bytes(prefix),
                    }
                )
                df.write(prefix)
                rel += len(prefix)

                prev = int(reader.data_offset)
                for i, t in enumerate(tensors, 1):
                    off = int(t.data_offset)
                    nb = int(t.n_bytes)
                    if off < prev:
                        raise SystemExit(f"GGUF tensor overlap at {t.name}")
                    blob = mm[prev : off + nb]
                    sha = sha256_bytes(blob)
                    meta = {
                        "dir": "gguf",
                        "name": t.name,
                        "key": t.name,
                        "codec": "gguf",
                        "shape": [int(x) for x in t.shape],
                        "n": int(t.n_elements),
                        "tensor_type": t.tensor_type.name,
                        "gguf_offset": off,
                        "data_rel": rel,
                        "data_len": len(blob),
                        "n_bytes": nb,
                        "data_sha256": sha,
                    }
                    df.write(blob)
                    rel += len(blob)
                    metas.append(meta)
                    prev = off + nb
                    if i % 40 == 0 or i == len(tensors):
                        print(
                            f"  {i}/{len(tensors)} {t.name} {t.tensor_type.name} "
                            f"n={int(t.n_elements):,} ({time.time()-t0:.0f}s)",
                            flush=True,
                        )
                tail = mm[prev:]
                gmeta.update(
                    {
                        "tail_rel": rel,
                        "tail_len": len(tail),
                        "tail_sha256": sha256_bytes(tail),
                    }
                )
                df.write(tail)
                rel += len(tail)
            finally:
                mm.close()

        header = {
            "format": FORMAT,
            "k": K_LATTICE,
            "bias": BIAS,
            "m_bits": M_BITS,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": str(inp),
            "codec": "gguf-raw",
            "n_params": total_n,
            "graphs": graph_meta,
            "gguf": gmeta,
            "tensors": metas,
            "data_len": rel,
        }
        hjson = json.dumps(header, separators=(",", ":")).encode()
        h = hashlib.sha256()
        with open(out, "wb") as f:
            head = MAGIC + struct.pack("<I", len(hjson)) + hjson
            f.write(head)
            h.update(head)
            with open(data_tmp, "rb") as df:
                for chunk in iter(lambda: df.read(1 << 20), b""):
                    f.write(chunk)
                    h.update(chunk)
            f.write(h.digest())
    finally:
        if data_tmp.exists():
            data_tmp.unlink()

    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
    print(f"  tensors={len(metas)} params={total_n:,} gguf_bytes={inp.stat().st_size:,}")
    print(f"  data={rel} header={len(hjson)} graphs={len(graph_meta)}")
    print(f"  bits/param={rel * 8 / total_n:.3f}")
    return 0


def t2_decode_array(s, e, m, z) -> np.ndarray:
    s = np.asarray(s)
    e = np.asarray(e).astype(np.int64)
    m = np.asarray(m).astype(np.float64)
    z = np.asarray(z)
    v = s.astype(np.float64) * PHI ** ((e - BIAS) / K_LATTICE) * (1.0 + m / (1 << M_BITS))
    return np.where(z != 0, 0.0, v).astype(np.float32)


def encode_stream_stats(val) -> tuple[tuple, float, float]:
    t2 = encode_cache(val)
    s, e, m, z = t2
    v2 = t2_decode_array(s, e, m, z)
    diff = np.abs(v2.astype(np.float64) - np.asarray(val, dtype=np.float64))
    scale = max(float(np.abs(val).max()), 1e-30)
    return t2, float(diff.max()), float(diff.max() / scale)


def gguf_layer_t2(i: int, get) -> dict[str, tuple]:
    p = f"blk.{i}."
    qw, qb = get(p + "attn_q.weight"), get(p + "attn_q.bias")
    kw, kb = get(p + "attn_k.weight"), get(p + "attn_k.bias")
    vw, vb = get(p + "attn_v.weight"), get(p + "attn_v.bias")
    ow = get(p + "attn_output.weight")
    gw, uw, dw = get(p + "ffn_gate.weight"), get(p + "ffn_up.weight"), get(p + "ffn_down.weight")
    ln1, ln2 = get(p + "attn_norm.weight"), get(p + "ffn_norm.weight")

    scale = 1.0 / np.sqrt(DH)
    pq, pk = perm(NH_QWEN), perm(NKV_QWEN)
    tiles = lambda b: np.tile(b, (S_PROMPT, 1))
    streams = {
        "WQ": np.ascontiguousarray(qw.T)[:, pq] * scale,
        "BQ": tiles(qb)[:, pq] * scale,
        "WK": np.ascontiguousarray(kw.T)[:, pk],
        "BK": tiles(kb)[:, pk],
        "WV": np.ascontiguousarray(vw.T),
        "BV": tiles(vb),
        "WO": np.ascontiguousarray(ow.T),
        "WGATE": np.ascontiguousarray(gw.T),
        "WUP": np.ascontiguousarray(uw.T),
        "WDOWN": np.ascontiguousarray(dw.T),
        "LN1": ln1,
        "LN2": ln2,
    }
    return {name: encode_stream_stats(val) for name, val in streams.items()}


def gguf_head_t2(get) -> dict[str, tuple]:
    return {
        "HEAD": encode_stream_stats(get("output.weight").T),
        "R": encode_stream_stats(get("output_norm.weight")),
    }


def write_planes(d: Path, name: str, t2: tuple) -> None:
    s, e, m, z = t2
    d.mkdir(parents=True, exist_ok=True)
    np.packbits((np.asarray(s).reshape(-1) > 0).astype(np.uint8), bitorder="little").tofile(
        d / f"{name}.s.bin"
    )
    np.asarray(e).reshape(-1).astype("<u2").tofile(d / f"{name}.e.bin")
    np.asarray(m).reshape(-1).astype("<i4").tofile(d / f"{name}.m.bin")
    np.packbits((np.asarray(z).reshape(-1) != 0).astype(np.uint8), bitorder="little").tofile(
        d / f"{name}.z.bin"
    )


def cmd_dequant_gguf(args: argparse.Namespace) -> int:
    gguf = gguf_module()
    from gguf.quants import dequantize
    out = Path(args.out)
    if not (args.input or args.packed):
        raise SystemExit("dequant-gguf needs --input or --packed")

    mm = mv = None
    try:
        if args.packed:
            f, mm, header, data_start, ok = open_container(Path(args.packed))
            if not ok:
                raise SystemExit("packed container footer mismatch")
            mv = memoryview(mm)[data_start : data_start + header["data_len"]]
            metas = {m["name"]: m for m in header["tensors"] if m.get("codec") == "gguf"}
            source = args.packed

            def get(name: str) -> np.ndarray:
                meta = metas[name]
                gap = meta["data_len"] - meta["n_bytes"]
                raw = np.frombuffer(
                    mv[meta["data_rel"] + gap : meta["data_rel"] + meta["data_len"]],
                    dtype=np.uint8,
                )
                qtype = gguf.GGMLQuantizationType[meta["tensor_type"]]
                arr = np.asarray(dequantize(raw, qtype), dtype=np.float32)
                shape = meta["shape"]
                return arr.reshape(shape[::-1] if len(shape) == 2 else shape)

        else:
            reader = gguf.GGUFReader(args.input)
            by = {t.name: t for t in reader.tensors}
            source = args.input

            def get(name: str) -> np.ndarray:
                t = by[name]
                return np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32)

        layers = (
            list(range(28))
            if args.layers == "all"
            else [int(x) for x in args.layers.split(",") if x]
        )
        manifest = {
            "format": "gguf-t2",
            "source": source,
            "k": K_LATTICE,
            "bias": BIAS,
            "m_bits": M_BITS,
            "layers": layers,
            "streams": [],
        }
        max_err = 0.0
        for i in layers:
            streams = gguf_layer_t2(i, get)
            d = out / f"layer{i}"
            for name, (t2, ma, rel) in streams.items():
                write_planes(d, name, t2)
                manifest["streams"].append(
                    {"layer": i, "name": name, "n": int(np.asarray(t2[0]).size),
                     "max_abs": ma, "max_rel": rel}
                )
                max_err = max(max_err, ma)
            print(f"layer{i}: {len(streams)} streams, max_abs={max_err:.3e}", flush=True)

        if not args.no_head:
            streams = gguf_head_t2(get)
            for name, (t2, ma, rel) in streams.items():
                write_planes(out / "head", name, t2)
                manifest["streams"].append(
                    {"layer": "head", "name": name, "n": int(np.asarray(t2[0]).size),
                     "max_abs": ma, "max_rel": rel}
                )
                max_err = max(max_err, ma)
            print(f"head: {len(streams)} streams, max_abs={max_err:.3e}", flush=True)

        if not args.no_embed:
            emb = get("token_embd.weight")
            t2, ma, rel = encode_stream_stats(emb)
            write_planes(out / "embed", "embed_tokens", t2)
            manifest["streams"].append(
                {"layer": "embed", "name": "embed_tokens", "n": int(np.asarray(t2[0]).size),
                 "max_abs": ma, "max_rel": rel}
            )
            max_err = max(max_err, ma)
            print(f"embed: max_abs={ma:.3e}", flush=True)

        manifest["max_abs_error"] = max_err
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"wrote {out} ({len(manifest['streams'])} streams), max_abs={max_err:.3e}")
        return 0
    finally:
        if mv is not None:
            mv.release()
        if mm is not None:
            mm.close()
        if args.packed:
            try:
                f.close()
            except Exception:
                pass


def cmd_pack(args: argparse.Namespace) -> int:
    out = Path(args.out)
    specs: list[dict] = []
    graphs: list[tuple[str, bytes]] = []

    if args.model:
        root = Path(args.model)
        only = {x for x in (args.only or "").split(",") if x}
        dirs = model_dirs(root, only)
        if not dirs:
            raise SystemExit(f"no layer/head dirs under {root}")
        layer_listing = Path(args.layer_listing) if args.layer_listing else None
        head_listing = Path(args.head_listing) if args.head_listing else None
        for d in dirs:
            if d.name == "head":
                specs.extend(iter_dir_specs(d, head_listing or layer_listing, {"HEAD", "R"}))
            else:
                specs.extend(iter_dir_specs(d, layer_listing))
        total_n = sum(s["n"] for s in specs)
        graphs.append(("model.jotnar", model_manifest(root, dirs, total_n)))
        for listing in (layer_listing, head_listing):
            if listing and listing.exists():
                graphs.append((listing.name, listing.read_bytes()))
    else:
        cache = Path(args.cache)
        listing = Path(args.listing) if args.listing else None
        specs.extend(iter_dir_specs(cache, listing))
        if args.graph:
            gp = Path(args.graph)
            graphs.append((gp.name, gp.read_bytes()))

    data_tmp = out.with_suffix(out.suffix + ".data.tmp")
    metas: list[dict] = []
    rel = 0
    graph_meta = []

    print(f"packing {len(specs)} tensors ...", flush=True)
    t0 = time.time()
    try:
        with open(data_tmp, "wb") as df:
            for name, blob in graphs:
                graph_meta.append(
                    {"name": name, "rel": rel, "len": len(blob), "sha256": sha256_bytes(blob)}
                )
                df.write(blob)
                rel += len(blob)
            for i, spec in enumerate(specs, 1):
                s, e, m, z = read_planes(spec["_dir"], spec["name"])
                t = {k: v for k, v in spec.items() if k != "_dir"}
                t.update(s=s, e=e, m=m, z=z)
                meta, blob = build_tensor(t, args.bits)
                del s, e, m, z, t
                meta["dict_rel"] = rel
                meta["stream_rel"] = rel + meta["dict_len"]
                df.write(blob)
                rel += len(blob)
                metas.append(meta)
                if i % 20 == 0 or i == len(specs):
                    print(
                        f"  {i}/{len(specs)} {meta['key']} n={meta['n']:,} "
                        f"k={meta['k']} bits={meta['bits']} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

        header = {
            "format": FORMAT,
            "k": K_LATTICE,
            "bias": BIAS,
            "m_bits": M_BITS,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": str(Path(args.model) if args.model else Path(args.cache)),
            "codec": (
                "dict16"
                if args.bits == "16"
                else "rans"
                if args.bits == "rans"
                else "dict-auto"
            ),
            "graphs": graph_meta,
            "tensors": metas,
            "data_len": rel,
        }
        hjson = json.dumps(header, separators=(",", ":")).encode()
        h = hashlib.sha256()
        with open(out, "wb") as f:
            head = MAGIC + struct.pack("<I", len(hjson)) + hjson
            f.write(head)
            h.update(head)
            with open(data_tmp, "rb") as df:
                for chunk in iter(lambda: df.read(1 << 20), b""):
                    f.write(chunk)
                    h.update(chunk)
            f.write(h.digest())
    finally:
        if data_tmp.exists():
            data_tmp.unlink()

    total_n = sum(m["n"] for m in metas)
    total_k = sum(m["k"] for m in metas)
    print(f"wrote {out} ({out.stat().st_size:,} bytes)")
    print(f"  tensors={len(metas)} params={total_n:,} symbols={total_k:,}")
    print(f"  data={rel} header={len(hjson)} graphs={len(graph_meta)}")
    print(f"  bits/param={rel * 8 / total_n:.3f}")
    return 0


CHUNK = 1_048_576


def open_container(p: Path):
    """mmap the container; returns (file, mmap, header, data_start, footer_ok)."""
    f = open(p, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if mm[:4] != MAGIC:
        mm.close()
        f.close()
        raise ValueError(f"{p}: bad magic")
    hlen = struct.unpack("<I", mm[4:8])[0]
    header = json.loads(mm[8 : 8 + hlen])
    data_start = 8 + hlen
    end = len(mm) - 32
    h = hashlib.sha256()
    for off in range(0, end, 1 << 20):
        h.update(mm[off : min(off + (1 << 20), end)])
    footer_ok = h.digest() == mm[end:]
    return f, mm, header, data_start, footer_ok


def iter_indices(mv, n: int, bits: int, chunk: int = CHUNK):
    """Yield (start, indices) over the stream without materialising n*bits."""
    if bits == 16:
        arr = np.frombuffer(mv, dtype="<u2", count=n)
        for st in range(0, n, chunk):
            yield st, arr[st : min(st + chunk, n)].astype(np.int64)
        return
    shifts = np.arange(bits, dtype=np.uint64)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        m = en - st
        off = (st * bits) // 8
        nbytes = (m * bits + 7) // 8
        raw = np.frombuffer(mv[off : off + nbytes], dtype=np.uint8)
        ba = np.unpackbits(raw, bitorder="little")[: m * bits].reshape(m, bits)
        yield st, (ba.astype(np.uint64) << shifts).sum(axis=1).astype(np.int64)


def iter_file_indices(path: Path, n: int, chunk: int = CHUNK):
    mm = np.memmap(path, dtype="<u2", mode="r", shape=(n,))
    try:
        for st in range(0, n, chunk):
            yield st, mm[st : min(st + chunk, n)].astype(np.int64)
    finally:
        del mm


def iter_meta_indices(mv, meta: dict, tmpdir: Path):
    """Yield (start, indices) for a tensor, fixed-width or rANS."""
    n = meta["n"]
    stream = mv[meta["stream_rel"] : meta["stream_rel"] + meta["stream_len"]]
    if meta.get("entropy") == "rans":
        tag = meta.get("key", meta["name"]).replace("/", "_")
        enc = tmpdir / f"{tag}.rans"
        raw = tmpdir / f"{tag}.u16"
        enc.write_bytes(bytes(stream))
        rans_decode_file(enc, raw)
        try:
            yield from iter_file_indices(raw, n)
        finally:
            enc.unlink(missing_ok=True)
            raw.unlink(missing_ok=True)
    else:
        yield from iter_indices(stream, n, meta["bits"])


def plane_layout(d: Path, name: str) -> dict:
    mp = d / f"{name}.m.bin"
    n = mp.stat().st_size // 4
    es = (d / f"{name}.e.bin").stat().st_size
    ss = (d / f"{name}.s.bin").stat().st_size
    zs = (d / f"{name}.z.bin").stat().st_size
    e_w = 2 if es == 2 * n else 4 if es == 4 * n else 0
    if not e_w:
        raise ValueError(f"{d}/{name}.e.bin: unexpected size {es} for n={n}")
    return {"n": n, "e_w": e_w, "s_packed": ss != n, "z_packed": zs != n}


def chunk_planes(d: Path, name: str, st: int, en: int, lay: dict):
    """Read one chunk of the four source planes without loading the tensor."""
    m = np.fromfile(str(d / f"{name}.m.bin"), dtype="<i4", count=en - st, offset=st * 4)
    if lay["e_w"] == 2:
        e = np.fromfile(str(d / f"{name}.e.bin"), dtype="<u2", count=en - st, offset=st * 2)
    else:
        e = np.fromfile(str(d / f"{name}.e.bin"), dtype="<i4", count=en - st, offset=st * 4)
        e = np.clip(e, 0, 65535).astype(np.uint16)
    if lay["s_packed"]:
        raw = np.fromfile(str(d / f"{name}.s.bin"), dtype="u1", count=(en - st + 7) // 8, offset=st // 8)
        s = np.where(np.unpackbits(raw, bitorder="little")[: en - st] > 0, 1, -1).astype(np.int8)
    else:
        raw = np.fromfile(str(d / f"{name}.s.bin"), dtype="i1", count=en - st, offset=st)
        s = np.where(raw > 0, 1, -1).astype(np.int8)
    if lay["z_packed"]:
        raw = np.fromfile(str(d / f"{name}.z.bin"), dtype="u1", count=(en - st + 7) // 8, offset=st // 8)
        z = np.unpackbits(raw, bitorder="little")[: en - st].astype(np.uint8)
    else:
        z = np.fromfile(str(d / f"{name}.z.bin"), dtype="u1", count=en - st, offset=st)
    return s, e, m, z


def cmd_verify(args: argparse.Namespace) -> int:
    p = Path(args.packed)
    f, mm, header, data_start, footer_ok = open_container(p)
    mv = None
    tmpdir = None
    try:
        if not footer_ok:
            print(f"FAIL {p}: footer sha256 mismatch")
            return 1
        mv = memoryview(mm)[data_start : data_start + header["data_len"]]
        for g in header.get("graphs", []):
            h = hashlib.sha256()
            hash_range(h, mv, g["rel"], g["rel"] + g["len"])
            got = h.hexdigest()
            if got != g["sha256"]:
                print(f"FAIL graph {g['name']}: sha256 {got} != {g['sha256']}")
                return 1

        if args.gguf:
            src = Path(args.gguf)
            src_sha = sha256_file(src)
            gm = header.get("gguf", {})
            if src_sha != gm.get("source_sha256"):
                print(f"FAIL source sha256 {src_sha} != {gm.get('source_sha256')}")
                return 1
            h = hashlib.sha256()
            hash_range(h, mv, gm["prefix_rel"], gm["prefix_rel"] + gm["prefix_len"])
            for meta in header["tensors"]:
                if meta.get("codec") == "gguf":
                    hash_range(h, mv, meta["data_rel"], meta["data_rel"] + meta["data_len"])
            hash_range(h, mv, gm["tail_rel"], gm["tail_rel"] + gm["tail_len"])
            if h.hexdigest() != src_sha:
                print("FAIL reconstructed GGUF sha256 mismatch")
                return 1

        root = Path(args.model) if args.model else None
        cache = Path(args.cache) if args.cache else None
        hf_root = Path(args.hf) if args.hf else None
        wmap = load_wmap(hf_root) if hf_root is not None else None
        ok = True
        total_n = 0
        tmpdir = Path(tempfile.mkdtemp(prefix="t2z-verify-"))
        for meta in header["tensors"]:
            name, n, k = meta["name"], meta["n"], meta.get("k", 0)
            if meta.get("codec") == "gguf":
                h = hashlib.sha256()
                hash_range(h, mv, meta["data_rel"], meta["data_rel"] + meta["data_len"])
                if h.hexdigest() != meta["data_sha256"]:
                    print(f"FAIL {name}: GGUF block hash mismatch")
                    ok = False
                total_n += n
                continue
            if meta.get("codec") == "s16":
                dblob = bytes(mv[meta["dict_rel"] : meta["dict_rel"] + meta["dict_len"]])
                uniq = np.frombuffer(dblob, dtype="<u2", count=k)
                hf_u16 = None
                if hf_root is not None:
                    from safetensors import safe_open

                    with safe_open(str(hf_root / wmap[name]), framework="pt") as sf:
                        hf_u16, _ = hf_bits(sf.get_tensor(name))
                    if hf_u16.size != n:
                        print(f"FAIL {name}: source size {hf_u16.size} != {n}")
                        ok = False
                hs = hashlib.sha256()
                bad = False
                for st, idx in iter_meta_indices(mv, meta, tmpdir):
                    if idx.size and (idx.min() < 0 or idx.max() >= k):
                        bad = True
                        break
                    bits = uniq[idx]
                    hs.update(np.ascontiguousarray(bits, dtype="<u2").tobytes())
                    if hf_u16 is not None and not np.array_equal(
                        bits, hf_u16[st : st + idx.size]
                    ):
                        print(f"FAIL {name}: source bits differ at chunk {st}")
                        ok = False
                        bad = True
                        break
                if bad:
                    print(f"FAIL {name}: index out of range")
                    ok = False
                elif hs.hexdigest() != meta["source_sha256"]:
                    print(f"FAIL {name}: source hash mismatch")
                    ok = False
                total_n += n
                continue

            dblob = bytes(mv[meta["dict_rel"] : meta["dict_rel"] + meta["dict_len"]])
            ds = np.frombuffer(dblob[:k], dtype=np.int8)
            de = np.frombuffer(dblob[k : 3 * k], dtype="<u2")
            dm = np.frombuffer(dblob[3 * k : 7 * k], dtype="<i4")
            dz = np.frombuffer(dblob[7 * k : 8 * k], dtype=np.uint8)

            if k <= 0:
                print(f"FAIL {meta['key']}: empty dictionary")
                ok = False
                continue
            hs = [hashlib.sha256() for _ in range(4)]
            src = root / meta["dir"] if root is not None else cache
            lay = plane_layout(src, name) if src is not None else None
            bad_range = False
            for st, idx in iter_meta_indices(mv, meta, tmpdir):
                if idx.size and (idx.min() < 0 or idx.max() >= k):
                    bad_range = True
                    break
                s, e, m, z = ds[idx], de[idx], dm[idx], dz[idx]
                hs[0].update(np.ascontiguousarray(s, dtype=np.int8).tobytes())
                hs[1].update(np.ascontiguousarray(e, dtype="<u2").tobytes())
                hs[2].update(np.ascontiguousarray(m, dtype="<i4").tobytes())
                hs[3].update(np.ascontiguousarray(z, dtype=np.uint8).tobytes())
                if src is not None:
                    cs, ce, cm, cz = chunk_planes(src, name, st, st + idx.size, lay)
                    if not (
                        np.array_equal(s, cs)
                        and np.array_equal(e, ce)
                        and np.array_equal(m, cm)
                        and np.array_equal(z, cz)
                    ):
                        print(f"FAIL {meta['key']}: decoded chunk at {st} differs from source")
                        ok = False
                        break
            if bad_range:
                print(f"FAIL {meta['key']}: index out of range")
                ok = False
            else:
                got = {k2: hs[i].hexdigest() for i, k2 in enumerate(("s", "e", "m", "z"))}
                if got != meta["plane_sha256"]:
                    print(f"FAIL {meta['key']}: plane hash mismatch")
                    ok = False
            total_n += n

        print(f"{'OK' if ok else 'FAIL'} {p}: {len(header['tensors'])} tensors, {total_n:,} params")
        return 0 if ok else 1
    finally:
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)
        if mv is not None:
            mv.release()
        mm.close()
        f.close()


def cmd_info(args: argparse.Namespace) -> int:
    p = Path(args.packed)
    f, mm, header, data_start, footer_ok = open_container(p)
    mv = None
    try:
        mv = memoryview(mm)[data_start : data_start + header["data_len"]]
        total_n = sum(m["n"] for m in header["tensors"]) or header.get("n_params", 0)
        total_k = sum(m.get("k", 0) for m in header["tensors"])
        print(f"{p}")
        if not footer_ok:
            print("  WARNING: footer sha256 mismatch")
        bpp = header["data_len"] * 8 / total_n if total_n else 0.0
        print(f"  format={header['format']} codec={header.get('codec')} bits/param={bpp:.3f}")
        if header.get("gguf"):
            g = header["gguf"]
            print(
                f"  gguf file_size={g.get('file_size', 0):,} tensors={g.get('tensor_count', 0)} "
                f"prefix={g.get('prefix_len', 0):,} tail={g.get('tail_len', 0):,}"
            )
        codecs = {}
        for m in header["tensors"]:
            codecs[m.get("codec", "t2")] = codecs.get(m.get("codec", "t2"), 0) + 1
        print(f"  tensors={len(header['tensors'])} params={total_n:,} symbols={total_k:,} codecs={codecs}")
        print(f"  header={len(json.dumps(header, separators=(',', ':')))} data={header['data_len']} graphs={len(header.get('graphs', []))}")
        for g in header.get("graphs", []):
            print(f"    graph {g['name']:<20} len={g['len']:>8}")
        bydir: dict[str, int] = {}
        for m in header["tensors"]:
            bydir[m["dir"]] = bydir.get(m["dir"], 0) + m["n"]
        print(f"  dirs={len(bydir)} params_by_dir={sum(bydir.values()):,}")
        return 0
    finally:
        if mv is not None:
            mv.release()
        mm.close()
        f.close()


def tensor_stats(mv, meta: dict, tmpdir: Path) -> dict:
    codec = meta.get("codec", "t2")
    n = int(meta["n"])
    k = int(meta.get("k", 0))
    out = {
        "key": meta.get("key", meta["name"]),
        "name": meta["name"],
        "codec": codec,
        "shape": meta.get("shape"),
        "n": n,
        "k": k,
        "bits": meta.get("bits", 0),
        "entropy": meta.get("entropy", "fixed"),
        "dict_len": meta.get("dict_len", 0),
        "stream_len": meta.get("stream_len", 0),
    }
    if codec == "gguf":
        out.update(
            {
                "tensor_type": meta.get("tensor_type"),
                "n_bytes": meta.get("n_bytes"),
                "gguf_offset": meta.get("gguf_offset"),
                "data_len": meta.get("data_len"),
            }
        )
        return out
    if codec not in ("t2", "s16") or n == 0:
        return out
    dblob = bytes(mv[meta["dict_rel"] : meta["dict_rel"] + meta["dict_len"]])
    counts = np.zeros(k, dtype=np.int64)

    if codec == "t2":
        ds = np.frombuffer(dblob[:k], dtype=np.int8)
        de = np.frombuffer(dblob[k : 3 * k], dtype="<u2")
        dm = np.frombuffer(dblob[3 * k : 7 * k], dtype="<i4")
        dz = np.frombuffer(dblob[7 * k : 8 * k], dtype=np.uint8)
        ehist = np.zeros(65536, dtype=np.int64)
        m_min = m_max = None
        m_sum = m_sq = 0.0
        sneg = zc = 0
        vmin, vmax = float("inf"), -float("inf")
        vsum = v_sq = 0.0
        for st, idx in iter_meta_indices(mv, meta, tmpdir):
            counts += np.bincount(idx, minlength=k)
            e = de[idx]
            ehist += np.bincount(e, minlength=65536)
            m = dm[idx].astype(np.float64)
            if m.size:
                mn, mx = float(m.min()), float(m.max())
                m_min = mn if m_min is None else min(m_min, mn)
                m_max = mx if m_max is None else max(m_max, mx)
                m_sum += float(m.sum())
                m_sq += float((m * m).sum())
            s = ds[idx]
            z = dz[idx]
            sneg += int((s < 0).sum())
            zc += int((z != 0).sum())
            v = t2_decode_array(s, e, dm[idx], z).astype(np.float64)
            if v.size:
                vmin = min(vmin, float(v.min()))
                vmax = max(vmax, float(v.max()))
                vsum += float(v.sum())
                v_sq += float((v * v).sum())
        p = counts[counts > 0] / max(n, 1)
        H = float(-(p * np.log2(p)).sum())
        top_e = np.argsort(ehist)[-8:][::-1]
        denom = max(n, 1)
        nz = np.nonzero(ehist)[0]
        out.update(
            {
                "entropy_bits": H,
                "phi_rung_min": int(nz[0]) if nz.size else None,
                "phi_rung_max": int(nz[-1]) if nz.size else None,
                "phi_rung_top": [
                    {"e": int(x), "count": int(ehist[x])} for x in top_e if ehist[x] > 0
                ],
                "residual_min": m_min,
                "residual_max": m_max,
                "residual_mean": m_sum / denom,
                "residual_std": float(np.sqrt(max(m_sq / denom - (m_sum / denom) ** 2, 0.0))),
                "sign_negative": sneg,
                "zero": zc,
                "value_min": vmin if vmin != float("inf") else None,
                "value_max": vmax if vmax != -float("inf") else None,
                "value_mean": vsum / denom,
                "value_std": float(np.sqrt(max(v_sq / denom - (vsum / denom) ** 2, 0.0))),
            }
        )
    else:
        uniq = np.frombuffer(dblob, dtype="<u2", count=k)
        for st, idx in iter_meta_indices(mv, meta, tmpdir):
            counts += np.bincount(idx, minlength=k)
        p = counts[counts > 0] / max(n, 1)
        H = float(-(p * np.log2(p)).sum())
        top = np.argsort(counts)[-8:][::-1]
        out.update(
            {
                "entropy_bits": H,
                "top_patterns": [
                    {"bits": hex(int(uniq[i])), "count": int(counts[i])}
                    for i in top
                    if counts[i] > 0
                ],
            }
        )
    return out


def cmd_inspect(args: argparse.Namespace) -> int:
    p = Path(args.packed)
    f, mm, header, data_start, footer_ok = open_container(p)
    mv = None
    tmpdir = None
    try:
        mv = memoryview(mm)[data_start : data_start + header["data_len"]]
        tensors = header["tensors"]
        total_n = sum(m["n"] for m in tensors) or header.get("n_params", 0)
        codecs: dict[str, int] = {}
        for m in tensors:
            c = m.get("codec", "t2")
            codecs[c] = codecs.get(c, 0) + 1
        bpp = header["data_len"] * 8 / total_n if total_n else 0.0
        report = {
            "path": str(p),
            "format": header["format"],
            "codec": header.get("codec"),
            "data_len": header["data_len"],
            "params": total_n,
            "bits_per_param": bpp,
            "tensors": len(tensors),
            "codecs": codecs,
            "graphs": header.get("graphs", []),
        }
        print(f"{p}")
        if not footer_ok:
            print("  WARNING: footer sha256 mismatch")
        print(
            f"  format={header['format']} codec={header.get('codec')} "
            f"data={header['data_len']:,} params={total_n:,} bits/param={bpp:.3f}"
        )
        print(f"  tensors={len(tensors)} codecs={codecs}")
        if header.get("gguf"):
            g = header["gguf"]
            print(
                f"  gguf file_size={g.get('file_size', 0):,} "
                f"tensors={g.get('tensor_count', 0)} prefix={g.get('prefix_len', 0):,}"
            )
            qt: dict[str, int] = {}
            for m in tensors:
                t = m.get("tensor_type", "?")
                qt[t] = qt.get(t, 0) + 1
            print(f"  quant_types={qt}")
        for g in header.get("graphs", []):
            print(f"  graph {g['name']:<24} len={g['len']:>10}")
            if g["name"].endswith("profile.json"):
                try:
                    prof = json.loads(bytes(mv[g["rel"] : g["rel"] + g["len"]]))
                    if "stream_map" in prof:
                        print(f"    stream_map={prof['stream_map']}")
                except Exception:
                    pass

        if args.tensor:
            meta = next(
                (m for m in tensors if args.tensor in (m.get("key"), m.get("name"))), None
            )
            if meta is None:
                print(f"  tensor not found: {args.tensor}")
                return 1
            tmpdir = Path(tempfile.mkdtemp(prefix="t2z-inspect-"))
            st = tensor_stats(mv, meta, tmpdir)
            report["tensor"] = st
            print(json.dumps(st, indent=2))
        else:
            print("  tensor table (first %d):" % args.limit)
            rows = []
            for m in tensors[: args.limit]:
                row = {
                    "key": m.get("key", m["name"]),
                    "codec": m.get("codec", "t2"),
                    "n": m["n"],
                    "k": m.get("k", 0),
                    "bits": m.get("bits", 0),
                    "entropy": m.get("entropy", "fixed"),
                    "dict_len": m.get("dict_len", 0),
                    "stream_len": m.get("stream_len", 0),
                }
                rows.append(row)
                if row["codec"] == "gguf":
                    print(
                        f"    {row['key']:<42} gguf  type={m.get('tensor_type'):<5} "
                        f"n={row['n']:>12,} bytes={m.get('n_bytes', 0):>12,}"
                    )
                else:
                    print(
                        f"    {row['key']:<42} {row['codec']:<5} n={row['n']:>12,} "
                        f"k={row['k']:>6} bits={row['bits']:>2} stream={row['stream_len']:>12,}"
                    )
            report["tensor_table"] = rows

        if args.json:
            Path(args.json).write_text(json.dumps(report, indent=2))
            print(f"  wrote {args.json}")
        return 0
    finally:
        if tmpdir is not None:
            shutil.rmtree(tmpdir, ignore_errors=True)
        if mv is not None:
            mv.release()
        mm.close()
        f.close()


def cmd_census(args: argparse.Namespace) -> int:
    d = Path(args.cache)
    tensors = dir_tensors(d, None)
    total_n = 0
    sum_h = 0.0
    sum_fix = 0.0
    rows = []
    for t in tensors:
        s, e, m, z = t["s"], t["e"], t["m"], t["z"]
        key = make_key(s, e, m, z)
        uniq = np.unique(key)
        idx = np.searchsorted(uniq, key).astype(np.int64)
        k = int(uniq.size)
        counts = np.bincount(idx, minlength=k).astype(np.float64)
        p = counts / counts.sum()
        h = float(-(p[p > 0] * np.log2(p[p > 0])).sum())
        bits = bits_for(k)
        n = t["n"]
        total_n += n
        sum_h += h * n
        sum_fix += bits * n
        rows.append((t["name"], n, k, h, bits))
    print(f"{d}: tensors={len(rows)} params={total_n:,}")
    for name, n, k, h, bits in sorted(rows, key=lambda x: -x[1]):
        print(f"  {name:<8} n={n:>10,} k={k:>7,} H={h:7.3f} bits/param  fixed={bits:>2}")
    print(f"  weighted H={sum_h / total_n:.3f} bits/param  fixed={sum_fix / total_n:.3f} bits/param")
    print(f"  size @H={sum_h / 8:.0f} bytes  @fixed={sum_fix / 8:.0f} bytes")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pack")
    p.add_argument("--cache", help="single layer directory")
    p.add_argument("--model", help="model root containing layer*/ and head/")
    p.add_argument("--listing", help="listing for shapes (single-layer mode)")
    p.add_argument("--layer-listing", help="layer listing for shapes/graph (model mode)")
    p.add_argument("--head-listing", help="head listing for shapes/graph (model mode)")
    p.add_argument("--graph", help="graph text to embed (single-layer mode)")
    p.add_argument("--only", help="comma list of dirs, e.g. layer0,head")
    p.add_argument("--out", required=True)
    p.add_argument("--bits", choices=["auto", "16", "rans"], default="auto")
    p.set_defaults(func=cmd_pack)

    h = sub.add_parser("pack-hf")
    h.add_argument("--snapshot", required=True, help="HF snapshot dir with safetensors")
    h.add_argument("--out", required=True)
    h.add_argument("--only", help="comma list of substrings, e.g. layers.0.,embed_tokens")
    h.add_argument("--layer-listing", help="Jotnar layer listing to embed")
    h.add_argument("--head-listing", help="Jotnar head listing to embed")
    h.add_argument("--bits", choices=["auto", "16", "rans"], default="auto")
    h.set_defaults(func=cmd_pack_hf)

    g = sub.add_parser("pack-gguf")
    g.add_argument("--input", required=True, help="GGUF file")
    g.add_argument("--out", required=True)
    g.add_argument("--layer-listing", help="Jotnar layer listing to embed")
    g.add_argument("--head-listing", help="Jotnar head listing to embed")
    g.set_defaults(func=cmd_pack_gguf)

    dq = sub.add_parser("dequant-gguf")
    dq.add_argument("--input", help="GGUF file")
    dq.add_argument("--packed", help="GGUF repack .t2z")
    dq.add_argument("--out", required=True, help="output T2 cache directory")
    dq.add_argument("--layers", default="all", help="all or comma list, e.g. 0,1")
    dq.add_argument("--no-head", action="store_true")
    dq.add_argument("--no-embed", action="store_true")
    dq.set_defaults(func=cmd_dequant_gguf)

    d = sub.add_parser("derive")
    d.add_argument("--packed", required=True)
    d.add_argument("--cache", required=True)
    d.add_argument("--layer", required=True, help="0..27, head, or all")
    d.set_defaults(func=cmd_derive)

    v = sub.add_parser("verify")
    v.add_argument("--packed", required=True)
    v.add_argument("--cache", help="single layer dir to compare against")
    v.add_argument("--model", help="model root to compare against")
    v.add_argument("--hf", help="HF snapshot to compare source bits against")
    v.add_argument("--gguf", help="original GGUF file to verify exact reconstruction")
    v.set_defaults(func=cmd_verify)

    i = sub.add_parser("info")
    i.add_argument("--packed", required=True)
    i.set_defaults(func=cmd_info)

    ins = sub.add_parser("inspect")
    ins.add_argument("--packed", required=True)
    ins.add_argument("--tensor", help="tensor key or name for detailed stats")
    ins.add_argument("--limit", type=int, default=40)
    ins.add_argument("--json", help="write a JSON report")
    ins.set_defaults(func=cmd_inspect)

    c = sub.add_parser("census")
    c.add_argument("--cache", required=True)
    c.set_defaults(func=cmd_census)

    a = ap.parse_args(argv)
    if a.cmd == "pack" and not (a.cache or a.model):
        ap.error("pack needs --cache or --model")
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
