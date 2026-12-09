#!/usr/bin/env python3
"""Autonomous wall dossier: the GOP/MGOP protocol as one callable product.

Runs the wall-break decision surface (site x basis x model x position + §9/§10), then writes a
human-readable dossier with the staged evidence, the correlation matrix, and a concrete action
plan (which MCP tool to call next). This is the "cool" wrapper: one call -> a defensible
decision about whether a wall is a basis problem, a bound, or numerology.

    python llm/tools/frame_wall_auto.py --model mistral-7b-v02 \
        --models qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02 --positions last,all,content
"""
from __future__ import annotations

import argparse
import datetime as _dt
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
    ap.add_argument("--positions", default="last,all,content")
    ap.add_argument("--out", default=str(REPO / "target" / "wall-dossier"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    key = a.model.replace("/", "_")

    subprocess.run([sys.executable, str(HERE / "frame_wall_break.py"),
                    "--model", a.model, "--goal1", a.goal1, "--goal2", a.goal2,
                    "--models", a.models, "--position", a.position, "--positions", a.positions],
                   capture_output=True, text=True)
    d = None
    for cand in (REPO / "target" / "wall-break", REPO / "demos/geometric-downcast/content/wall-break"):
        p = cand / f"wallbreak_{key}_{a.goal1}_{a.goal2}_{a.position}.json"
        if p.exists():
            d = json.loads(p.read_text()); break
    if not d:
        print("FAILED: no wall-break artifact", flush=True)
        return 1

    stages = d.get("stages", {})
    status, action = d.get("status"), d.get("action")
    cred = d.get("basis_credibility")
    div = d.get("divergent")

    def fnum(x, n=3):
        return f"{x:+.{n}f}" if isinstance(x, (int, float)) else "—"

    lines = [f"# Wall dossier — {a.model}", "",
             f"`{a.goal1} + {a.goal2}`  ·  generated {_dt.date.today().isoformat()}", "",
             "## Triage", "", f"- **{d.get('triage')}**", "", "## Projection families", "",
             "| family | σ/μ | verdict | divergent |", "|---|---:|---|---|"]
    for nm in ("site", "basis", "models", "position"):
        st = stages.get(nm)
        if st:
            lines.append(f"| {nm} | {fnum(st.get('ratio'))} | {st.get('verdict')} | "
                         f"{st.get('divergent') or '—'} |")
    corr = d.get("model_profile_corr") or {}
    if corr:
        lines += ["", "## Projection correlation (MGOP §5)", "",
                  "| pair | corr |", "|---|---:|"]
        for k, v in corr.items():
            lines.append(f"| {k} | {fnum(v, 2)} |")
        lines += ["", "High correlation → same view (don't certify from it). "
                      "Low/negative → independent witnesses."]
    calib = d.get("calibration_ratio") or {}
    if calib:
        lines += ["", "## §10 calibration (real / decoy)", "",
                  "| basis | ratio |", "|---|---:|"]
        for k, v in calib.items():
            lines.append(f"| {k} | {fnum(v, 2)} |")
        lines += ["", f"→ **{cred}** (`>5` likely real, `≤2` numerology)"]
    lines += ["", "## Decision", "", f"- **status:** `{status}`",
              f"- **action:** `{action}`"]

    # action plan
    plan = []
    if status == "certified-bound":
        plan.append("**Contract** the bound: it is consistent across the independent projections.")
    elif status == "promote-recurse" or status == "promote-recurse":
        if cred == "numerology":
            plan.append(f"The current basis is **numerology** (§10 ≤2). Try a different term at "
                        f"the divergent site: a nonlinear readout (`frame_wbp_basis`, MLP) or a "
                        f"post-move marker-margin feature (`frame_wbp_fit --feature-mode post`).")
        if div and div == a.model:
            plan.append(f"**{div}** is the divergent witness; the next independent view must be a "
                        f"**different marker pair** (not another layer/position/model of the same "
                        f"view) — correlated views cannot certify.")
        elif div:
            plan.append(f"Add **{div}** as an independent witness: run `frame_wbp_grid` there, "
                        f"then re-gate.")
        else:
            plan.append(f"Recurse on the divergent projection **{div}**: run the basis search "
                        f"there, re-gate.")
        plan.append("Re-run `frame_wall_break` after each new witness; stop only at "
                    "`certified-bound` or an exhausted portfolio.")
    elif status == "underpowered":
        plan.append("Collect more prompts (n ≥ 5× features) before re-running the fit.")
    else:
        plan.append("Monitor: add one more independent projection (marker pair / position / model).")
    lines += ["", "## Action plan", ""] + [f"{i+1}. {p}" for i, p in enumerate(plan)]

    md = "\n".join(lines)
    mp = out / f"WALL_DOSSIER_{key}_{a.goal1}_{a.goal2}_{a.position}.md"
    mp.write_text(md)
    (out / f"walldossier_{key}_{a.goal1}_{a.goal2}_{a.position}.json").write_text(
        json.dumps({"dossier": d, "action_plan": plan}, indent=2))
    print(md, flush=True)
    print("\nwrote", mp, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
