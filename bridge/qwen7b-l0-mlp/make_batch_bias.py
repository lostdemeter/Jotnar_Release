#!/usr/bin/env python3
"""Create byte-exact [B,d] bias planes from the tiled layer cache.

The layer cache tiles BQ/BK/BV to the prefill length (5 identical rows). A
batched decode declares [B,d]; this repeats the first row B times, preserving
the source plane format (packed s/z, u16/int32 e, int32 m).
"""
import argparse
from pathlib import Path

H, KVD = 3584, 512
BIASES = {"BQ": H, "BK": KVD, "BV": KVD}


def first_row(src, name, dim):
    m_path = src / f"{name}.m.bin"
    if not m_path.exists():
        raise SystemExit(f"missing {m_path}")
    full = m_path.stat().st_size // 4
    out = {}
    for comp, esz in (("s", 1), ("z", 1), ("e", 2), ("m", 4)):
        p = src / f"{name}.{comp}.bin"
        sz = p.stat().st_size
        if comp in ("s", "z"):
            if sz == full:
                n = dim
            elif sz == (full + 7) // 8:
                n = (dim + 7) // 8
            else:
                raise SystemExit(f"{p}: size {sz} vs full {full}")
        elif comp == "e":
            if sz == full * 2:
                n = dim * 2
            elif sz == full * 4:
                n = dim * 4
            else:
                raise SystemExit(f"{p}: size {sz} vs full {full}")
        else:
            n = dim * 4
        data = p.read_bytes()[:n]
        if len(data) != n:
            raise SystemExit(f"{p}: short row ({len(data)} != {n})")
        out[comp] = data
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/tmp/opencode/qwen_cache")
    ap.add_argument("--dst", default="/tmp/opencode/qwen_cache_b4bias")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--layers", default="0-27")
    a = ap.parse_args()
    if "-" in a.layers:
        lo, hi = a.layers.split("-")
        layers = range(int(lo), int(hi) + 1)
    else:
        layers = [int(x) for x in a.layers.split(",")]
    for i in layers:
        src = Path(a.src) / f"layer{i}"
        dst = Path(a.dst) / f"layer{i}"
        dst.mkdir(parents=True, exist_ok=True)
        for name, dim in BIASES.items():
            rows = first_row(src, name, dim)
            for comp, data in rows.items():
                (dst / f"{name}.{comp}.bin").write_bytes(data * a.batch)
        print(f"layer{i} ok", flush=True)
    print(f"done: {a.dst}", flush=True)


if __name__ == "__main__":
    main()
