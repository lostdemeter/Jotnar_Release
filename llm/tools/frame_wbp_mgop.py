#!/usr/bin/env python3
"""MGOP gate: multi-projection convergence, the step the reduced WBP drops.

GOP/MGOP (Gushurst) say a "wall is genuine" verdict from one 1-D residual is only genuine *for
that projection*; after 3 failed chaos injections you promote to MGOP and require >=2
independent projections to AGREE:

    convergence_ratio = sigma(scores) / mean(scores)
      < 0.01  -> HOLOGRAPHIC BOUND (the limit, consistent across projections)
      > 0.05  -> NEW STRUCTURE: the projections disagree -> recurse on the most divergent one
      else    -> inconclusive

This gate reads the per-projection scores we already produced and applies that rule, so the
provisional "genuine-wall" can be reclassified as "new structure at <projection>" instead of
being reported as final.

    python llm/tools/frame_wbp_mgop.py --model mistral-7b-v02
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def find(dirs, name):
    for d in dirs:
        p = Path(d) / name
        if p.exists():
            return json.loads(p.read_text())
    return None


def gate(scores):
    s = np.asarray([v for v in scores.values() if v is not None], float)
    if len(s) < 2:
        return {"n": int(len(s)), "ratio": None, "verdict": "insufficient-projections"}
    mu = float(s.mean()); sd = float(s.std())
    ratio = (sd / mu) if abs(mu) > 1e-12 else None
    divergent = max(scores, key=lambda k: (scores[k] if scores[k] is not None else -1e9))
    if ratio is None:
        verdict = "degenerate"
    elif ratio < 0.01:
        verdict = "holographic-bound"
    elif ratio > 0.05:
        verdict = "new-structure"
    else:
        verdict = "inconclusive"
    return {"n": int(len(s)), "mean": mu, "std": sd, "ratio": ratio,
            "divergent": divergent if verdict == "new-structure" else None, "verdict": verdict}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--position", default="last", choices=["last","all","content"])
    ap.add_argument("--positions", default="", help="comma list of positions for a position projection family")
    ap.add_argument("--models", default="", help="comma list for cross-model projection scores")
    ap.add_argument("--out", default=str(REPO / "target" / "wbp-mgop"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    key = a.model.replace("/", "_")
    grid = find((REPO / "target" / "wbp-grid",
                 REPO / "demos/geometric-downcast/content/wbp-grid"),
                f"wbpgrid_{key}_{a.goal1}_{a.goal2}_{a.position}.json") or find(
                (REPO / "target" / "wbp-grid", REPO / "demos/geometric-downcast/content/wbp-grid"),
                f"wbpgrid_{key}_{a.goal1}_{a.goal2}.json")
    basis = find((REPO / "target" / "wbp-basis",
                  REPO / "demos/geometric-downcast/content/wbp-basis"),
                 f"wbpbas_{key}_{a.goal1}_{a.goal2}_L19.json")

    res = {"model": a.model, "goal1": a.goal1, "goal2": a.goal2}
    if grid:
        # projection family 1: the SITE sweep. score = residual structure AR(2) per layer.
        proj = {k: v.get("ar2") for k, v in grid.get("layers", {}).items()}
        res["site_projections"] = proj
        res["site_gate"] = gate(proj)
        print("== MGOP site gate (residual AR(2) by layer) ==", flush=True)
        for k, v in proj.items():
            print(f"   L{k}: ar2 {v}", flush=True)
        g = res["site_gate"]
        print(f"   -> convergence_ratio {g['ratio']}  {g['verdict']}"
              f"{(' recurse@' + str(g['divergent'])) if g['divergent'] else ''}", flush=True)
    if basis:
        # projection family 2: the BASIS search at the divergent site. score = |held-out R2|.
        proj = {f"rank{r}": (abs(v["test"]) if v.get("test") is not None else None)
                for r, v in basis.get("real", {}).items()}
        dec = {f"rank{r}": (abs(v["test"]) if v.get("test") is not None else None)
               for r, v in basis.get("decoy", {}).items()}
        res["basis_projections"] = proj
        res["basis_gate"] = gate(proj)
        # §10-style decoy ratio: real vs decoy held-out magnitude, per rank
        ratios = {}
        for r in basis.get("real", {}):
            rt = basis["real"][r].get("test"); dt = basis["decoy"][r].get("test")
            if rt is not None and dt not in (None, 0):
                ratios[f"rank{r}"] = abs(rt) / abs(dt)
        res["calibration_ratio"] = ratios
        print("\n== MGOP basis gate at L19 (|held-out R^2| by rank) ==", flush=True)
        for k, v in proj.items():
            print(f"   {k}: |test| {v}  (decoy {dec.get(k)})", flush=True)
        g = res["basis_gate"]
        print(f"   -> convergence_ratio {g['ratio']}  {g['verdict']}", flush=True)
        if ratios:
            print(f"   §10 real/decoy ratio: {ratios}  (source: >5 likely real, <=2 numerology)", flush=True)

    # cross-model projections: score = max residual AR(2) per model (its most structured site)
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    if models:
        proj = {}
        profiles = {}
        for m in models:
            k = m.replace("/", "_")
            g = find((REPO / "target" / "wbp-grid",
                      REPO / "demos/geometric-downcast/content/wbp-grid"),
                     f"wbpgrid_{k}_{a.goal1}_{a.goal2}_{a.position}.json") or find(
                     (REPO / "target" / "wbp-grid", REPO / "demos/geometric-downcast/content/wbp-grid"),
                     f"wbpgrid_{k}_{a.goal1}_{a.goal2}.json")
            if g and g.get("layers"):
                best = max(g["layers"].items(), key=lambda kv: (kv[1].get("ar2") if kv[1].get("ar2") is not None else -1))
                proj[m] = best[1].get("ar2")
                profiles[m] = [v.get("ar2") for v in g["layers"].values()]  # layer-response profile
        res["model_projections"] = proj
        res["model_gate"] = gate(proj)
        # MGOP §5 projection correlation: are the models independent witnesses, or the same view?
        import itertools
        corr = {}
        for m1, m2 in itertools.combinations(profiles, 2):
            aa, bb = np.asarray(profiles[m1], float), np.asarray(profiles[m2], float)
            if len(aa) == len(bb) and len(aa) >= 3 and aa.std() > 1e-12 and bb.std() > 1e-12:
                corr[f"{m1}|{m2}"] = float(np.corrcoef(aa, bb)[0, 1])
        res["model_profile_corr"] = corr
        print("\n== MGOP cross-model gate (max residual AR(2) per model) ==", flush=True)
        for k, v in proj.items():
            print(f"   {k}: {v}", flush=True)
        g = res["model_gate"]
        print(f"   -> convergence_ratio {g['ratio']}  {g['verdict']}"
              f"{(' recurse@' + str(g['divergent'])) if g['divergent'] else ''}", flush=True)
        if corr:
            maxc = max(corr.values())
            note = "correlated (not independent)" if maxc > 0.8 else ("independent witnesses" if maxc < 0.5 else "mixed")
            print(f"   profile corr: { {k: round(v, 2) for k, v in corr.items()} }  -> {note}", flush=True)
            res["model_corr_note"] = note

    positions = [p.strip() for p in a.positions.split(",") if p.strip()]
    if positions:
        k = a.model.replace("/", "_")
        proj = {}
        for pos in positions:
            g = find((REPO / "target" / "wbp-grid",
                      REPO / "demos/geometric-downcast/content/wbp-grid"),
                     f"wbpgrid_{k}_{a.goal1}_{a.goal2}_{pos}.json") or find(
                     (REPO / "target" / "wbp-grid", REPO / "demos/geometric-downcast/content/wbp-grid"),
                     f"wbpgrid_{k}_{a.goal1}_{a.goal2}.json")
            if g and g.get("layers"):
                best = max(g["layers"].items(), key=lambda kv: (kv[1].get("ar2") if kv[1].get("ar2") is not None else -1))
                proj[pos] = best[1].get("ar2")
        res["position_projections"] = proj
        res["position_gate"] = gate(proj)
        print("\n== MGOP position gate (max residual AR(2) per token position) ==", flush=True)
        for kk, vv in proj.items():
            print(f"   {kk}: {vv}", flush=True)
        gg = res["position_gate"]
        print(f"   -> convergence_ratio {gg['ratio']}  {gg['verdict']}", flush=True)

    # overall: a certified bound needs every available projection family to converge.
    sg = res.get("site_gate", {}).get("verdict")
    bg = res.get("basis_gate", {}).get("verdict")
    mg = res.get("model_gate", {}).get("verdict")
    pg = res.get("position_gate", {}).get("verdict")
    fams = [x for x in (sg, bg, mg, pg) if x]
    if fams and all(x == "holographic-bound" for x in fams):
        res["verdict"] = "certified-bound"
    elif "new-structure" in fams:
        res["verdict"] = "promote-recurse"
    else:
        res["verdict"] = "inconclusive"
    print(f"\n   OVERALL: {res['verdict']}  (site={sg}, basis={bg}, models={mg}, positions={pg})", flush=True)
    (out / f"mgop_{key}_{a.goal1}_{a.goal2}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"mgop_{key}_{a.goal1}_{a.goal2}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
