#!/usr/bin/env python3
"""Wall-breaking protocol (GOP/MGOP) as one decision surface.

This is the orchestration layer over the WBP tools. It runs the MGOP multi-projection gate
(site x basis x model/position), applies the §9/§10 calibration guardrail, and returns the
protocol's decision:

  status:  certified-bound | promote-recurse | numerology | underpowered | inconclusive
  action:  contract | specialize | collect-data | monitor

Decision rules (from the full WBP, BACKUP_misc/termly_test/error_cracking/WALL_BREAKING_PROTOCOL.md):
  - all available projection families converge (sigma/mean < 0.01)  -> certified-bound -> contract
  - any family shows new structure     (sigma/mean > 0.05)          -> promote-recurse -> specialize
  - §10 real/decoy ratio <= 2 on every tested basis                 -> numerology      -> reject
  - data-sufficiency guard fails                                    -> underpowered    -> collect-data
  - otherwise                                                       -> inconclusive    -> monitor

    python llm/tools/frame_wall_break.py --model mistral-7b-v02 \
        --models qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02 --position last
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--models", default="qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02")
    ap.add_argument("--position", default="last", choices=["last", "all", "content"])
    ap.add_argument("--positions", default="", help="comma list for a position projection family")
    ap.add_argument("--out", default=str(REPO / "target" / "wall-break"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    key = a.model.replace("/", "_")

    # 1. run the MGOP multi-projection gate (reads the grid/basis artifacts)
    subprocess.run([sys.executable, str(HERE / "frame_wbp_mgop.py"),
                    "--model", a.model, "--goal1", a.goal1, "--goal2", a.goal2,
                    "--models", a.models, "--position", a.position, "--positions", a.positions],
                   capture_output=True, text=True)
    mg = None
    for cand in (REPO / "target" / "wbp-mgop", REPO / "demos/geometric-downcast/content/wbp-mgop"):
        p = cand / f"mgop_{key}_{a.goal1}_{a.goal2}.json"
        if p.exists():
            mg = json.loads(p.read_text()); break
    if not mg:
        print("FAILED: mgop produced no artifact", flush=True)
        return 1

    site = mg.get("site_gate", {}); basis = mg.get("basis_gate", {})
    models = mg.get("model_gate", {}); corr = mg.get("model_profile_corr", {})
    position = mg.get("position_gate", {})
    calib = mg.get("calibration_ratio", {})

    # 2. §10 calibration guardrail
    max_ratio = max(calib.values()) if calib else None
    if max_ratio is None:
        credibility = "unknown"
    elif max_ratio > 5:
        credibility = "credible"
    elif max_ratio <= 2:
        credibility = "numerology"
    else:
        credibility = "mild"

    # 3. decision tree — the wall's status is about structure; §10 judges the *basis claim*.
    verdicts = [g.get("verdict") for g in (site, basis, models, position) if g]
    has_structure = "new-structure" in verdicts
    bounds = verdicts and all(v == "holographic-bound" for v in verdicts)
    low_data = any(v in ("insufficient-projections", "underpowered") for v in verdicts)
    div = (models.get("divergent") or site.get("divergent") or basis.get("divergent"))
    if has_structure:
        status = "promote-recurse"
        action = f"specialize:{div}" + (" (reject numerology basis; try another term)"
                                        if credibility == "numerology" else "")
    elif bounds:
        status, action = "certified-bound", "contract"
    elif credibility == "numerology":
        status, action = "numerology", "reject"
    elif low_data:
        status, action = "underpowered", "collect-data"
    else:
        status, action = "inconclusive", "monitor"

    res = {"model": a.model, "goal1": a.goal1, "goal2": a.goal2, "position": a.position,
           "triage": "multi-projection residual (MGOP)",
           "stages": {"site": site, "basis": basis, "models": models, "position": position},
           "model_profile_corr": corr, "calibration_ratio": calib,
           "basis_credibility": credibility, "status": status, "action": action,
           "divergent": (models.get("divergent") or site.get("divergent") or basis.get("divergent"))}
    print(f"== WALL-BREAK {a.model} [{a.position}]  {a.goal1}+{a.goal2}", flush=True)
    print(f"   triage: {res['triage']}", flush=True)
    for nm, st in (("site", site), ("basis", basis), ("models", models), ("position", position)):
        if st:
            print(f"   {nm:7s}: sigma/mean {st.get('ratio')}  -> {st.get('verdict')}"
                  f"{(' @' + str(st.get('divergent'))) if st.get('divergent') else ''}", flush=True)
    if corr:
        print(f"   profile corr: { {k: round(v, 2) for k, v in corr.items()} }", flush=True)
    if calib:
        print(f"   §10 real/decoy: { {k: round(v, 2) for k, v in calib.items()} }  -> {credibility}", flush=True)
    print(f"\n   STATUS: {status}   ACTION: {action}", flush=True)

    (out / f"wallbreak_{key}_{a.goal1}_{a.goal2}_{a.position}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"wallbreak_{key}_{a.goal1}_{a.goal2}_{a.position}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
