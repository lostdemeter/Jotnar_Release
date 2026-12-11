#!/usr/bin/env python3
"""Cross-model summary: read the navigation JSONs and put the models side by side.

Reads `target/navigation/{navigation_reading,schema_offset,navigation_site}_<model>.json`
(for any model tag given) and prints the pre-registered quantities next to each other. It does not
recompute anything and does not certify; it is a table over measured artifacts.

    python llm/tools/frame_xmodel_summary.py --models qwen25-1.5b-instruct qwen25-7b-instruct
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(out: Path, kind: str, model: str, sfx: str = ""):
    p = out / f"{kind}_{model}{sfx}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def fmt(x, nd=2):
    if x is None:
        return "  – "
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--chat", action="store_true", help="read the *_chat.json artifacts")
    ap.add_argument("--out", default=str(REPO / "target" / "navigation"))
    a = ap.parse_args()
    out = Path(a.out)
    sfx = "_chat" if a.chat else ""
    rows = {}
    for m in a.models:
        rd = load(out, "navigation_reading", m, sfx)
        sc = load(out, "schema_offset", m, sfx)
        si = load(out, "navigation_site", m, sfx)
        r = {}
        if rd:
            b = rd.get("base", {})
            def sign_hits(w, exp):
                sg = [b[k]["sg"] for k in b if k.endswith("|" + w)]
                valid = [s for s in sg if s is not None]
                return sum(1 for s in valid if s == exp), len(valid)
            for w, exp in (("smallest", -1), ("middle", 0), ("largest", 1)):
                h, n = sign_hits(w, exp)
                r[f"read_{w}"] = (h, n)
            iv = rd.get("interventions", {})
            r["nav_fwd"] = iv.get("nav_swap", {}).get("rate")
            r["nav_back"] = iv.get("nav_swap", {}).get("back_rate")
            r["gain"] = iv.get("gain_scale", {}).get("rate")
            r["random"] = iv.get("random_add", {}).get("rate")
            r["dir"] = iv.get("direction_add", {}).get("rate")
            r["reading_checks"] = rd.get("checks", {})
            r["L"] = rd.get("layer")
        if sc:
            for k, v in sc.get("acc", {}).items():
                r["acc_" + k] = (v.get("value"), v.get("n"))
            r["schema_checks"] = sc.get("checks", {})
        if si:
            for c in ("resid", "embed", "attn", "mlp", "both"):
                d = si.get("means", {}).get(c, {})
                r[c] = (d.get("used"), d.get("dist"))
            r["site_checks"] = si.get("checks", {})
        rows[m] = r

    print("== cross-model summary" + (" (chat)" if a.chat else " (raw prefix)") + " ==")
    hdr = f"{'quantity':<22}" + "".join(f"{m[:20]:>22}" for m in a.models)
    print(hdr)
    print("-" * len(hdr))
    keys = ["L", "read_smallest", "read_middle", "read_largest", "nav_fwd", "nav_back",
            "gain", "random", "dir",
            "acc_direct_extreme", "acc_pick_extreme", "acc_adjust_extreme", "acc_pick_synonym",
            "resid", "embed", "attn", "mlp", "both"]
    for k in keys:
        line = f"{k:<22}"
        for m in a.models:
            v = rows[m].get(k)
            if isinstance(v, tuple):
                line += f"{fmt(v[0])}/{fmt(v[1]):>4}        "
            else:
                line += f"{fmt(v):>22}"
        print(line)
    print("\n== gates ==")
    for m in a.models:
        for gk in ("reading_checks", "schema_checks", "site_checks"):
            ch = rows[m].get(gk)
            if ch:
                bad = [k for k, v in ch.items() if not v]
                print(f"  {m:<22} {gk:<16} {len(ch)-len(bad)}/{len(ch)} pass; fail={bad}")
    (out / f"xmodel_summary{'_chat' if a.chat else ''}.json").write_text(
        json.dumps(rows, indent=2, default=str))
    print("\nwrote", out / f"xmodel_summary{'_chat' if a.chat else ''}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
