#!/usr/bin/env python3
"""Losslessly bit-pack the T2 s/z planes in the weight cache.

Each s/z plane is 1 byte/element but carries 1 bit (s = sign, z = zero flag).
Packing to 1 bit/element lowers the cache from 8 B/param to 6.25 B/param
(e + m stay 2 B + 4 B). The emitted loader detects packed-or-raw by file size,
so the argv layout and the T2 contract do not change.

Usage:
  pack_cache_sz.py --root /tmp/opencode/qwen_cache --mode pack
  pack_cache_sz.py --root /tmp/opencode/qwen_cache --mode verify
  pack_cache_sz.py --root /tmp/opencode/qwen_cache --mode unpack
"""
import argparse
import os
from pathlib import Path

import numpy as np

# Only weight/constant streams are packed. The head dir also holds dynamic X and
# OUT planes; those stay raw so the drivers' decoders keep working.
LAYER_GLOBS = ["layer*"]
HEAD_STREAMS = {"R", "HEAD"}
STATIC_STREAMS = {"MASK"}


def pack_bits(bits):
    bits = np.ascontiguousarray(bits.astype(np.uint8) & 1)
    n = bits.size
    pad = (-n) & 7
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, np.uint8)])
    return np.packbits(bits, bitorder="little")


def unpack_bits(packed, n):
    return np.unpackbits(packed, bitorder="little")[:n]


def streams_for(d):
    d = Path(d)
    if d.name.startswith("layer"):
        names = sorted({p.name[:-6] for p in d.glob("*.s.bin")})
    elif d.name == "head":
        names = [n for n in HEAD_STREAMS if (d / f"{n}.s.bin").exists()]
    elif d.name == "static":
        names = [n for n in STATIC_STREAMS if (d / f"{n}.s.bin").exists()]
    else:
        names = []
    return names


def process_stream(d, name, mode):
    d = Path(d)
    m_path = d / f"{name}.m.bin"
    if not m_path.exists():
        return None
    cnt = m_path.stat().st_size // 4
    packed_sz = (cnt + 7) // 8
    out = {"dir": str(d), "name": name, "count": cnt}
    for comp in ("s", "z"):
        p = d / f"{name}.{comp}.bin"
        sz = p.stat().st_size
        if mode == "verify":
            if sz == packed_sz:
                arr = np.fromfile(p, np.uint8)
                bits = unpack_bits(arr, cnt) if comp == "z" else unpack_bits(arr, cnt)
                out[comp] = "packed"
            elif sz == cnt:
                out[comp] = "raw"
            else:
                out[comp] = f"BAD size {sz} (want {cnt} or {packed_sz})"
            continue
        if mode == "pack":
            if sz == packed_sz:
                out[comp] = "already packed"
                continue
            if sz != cnt:
                out[comp] = f"BAD size {sz} (want {cnt} raw)"
                continue
            raw = np.fromfile(p, np.int8 if comp == "s" else np.uint8)
            if comp == "s":
                bits = (raw > 0).astype(np.uint8)
                rebuilt = np.where(unpack_bits(pack_bits(bits), cnt) > 0, 1, -1).astype(np.int8)
            else:
                bits = (raw != 0).astype(np.uint8)
                rebuilt = unpack_bits(pack_bits(bits), cnt).astype(np.uint8)
            if not np.array_equal(rebuilt, raw):
                out[comp] = "ROUNDTRIP FAILED"
                continue
            pack_bits(bits).tofile(p)
            out[comp] = f"packed {sz}->{p.stat().st_size}"
        elif mode == "unpack":
            if sz == cnt:
                out[comp] = "already raw"
                continue
            if sz != packed_sz:
                out[comp] = f"BAD size {sz} (want {packed_sz} packed)"
                continue
            bits = unpack_bits(np.fromfile(p, np.uint8), cnt)
            if comp == "s":
                np.where(bits > 0, 1, -1).astype(np.int8).tofile(p)
            else:
                bits.astype(np.uint8).tofile(p)
            out[comp] = f"unpacked {sz}->{p.stat().st_size}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/tmp/opencode/qwen_cache")
    ap.add_argument("--mode", choices=["pack", "unpack", "verify"], default="pack")
    ap.add_argument("--only", default="", help="comma list of dir names, e.g. layer0,head")
    a = ap.parse_args()
    root = Path(a.root)
    only = {x for x in a.only.split(",") if x}

    dirs = []
    for g in LAYER_GLOBS:
        dirs += sorted(root.glob(g))
    for d in ("head", "static"):
        if (root / d).is_dir():
            dirs.append(root / d)
    if only:
        dirs = [d for d in dirs if d.name in only]

    total_before = total_after = 0
    rows = []
    for d in dirs:
        for name in streams_for(d):
            m_path = d / f"{name}.m.bin"
            if not m_path.exists():
                continue
            before = m_path.stat().st_size
            for comp in ("s", "z"):
                p = d / f"{name}.{comp}.bin"
                if p.exists():
                    before += p.stat().st_size
            r = process_stream(d, name, a.mode)
            if r is None:
                continue
            after = m_path.stat().st_size
            for comp in ("s", "z"):
                p = d / f"{name}.{comp}.bin"
                if p.exists():
                    after += p.stat().st_size
            total_before += before
            total_after += after
            rows.append(r)
            if a.mode != "verify":
                print(f"{d.name:>7}/{name:<6} {r.get('s','')} | {r.get('z','')}", flush=True)

    print(f"\nmode={a.mode} streams={len(rows)} "
          f"bytes_before={total_before/1e9:.2f}GB bytes_after={total_after/1e9:.2f}GB",
          flush=True)
    bad = [r for r in rows if any(str(r.get(c, "")).startswith("BAD") or
                                  "FAILED" in str(r.get(c, "")) for c in ("s", "z"))]
    if bad:
        print(f"ERRORS: {len(bad)}")
        for r in bad[:10]:
            print(r)
        raise SystemExit(1)
    print("OK", flush=True)


if __name__ == "__main__":
    main()
