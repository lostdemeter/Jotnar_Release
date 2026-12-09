#!/usr/bin/env python3
"""frame_core — the discovery engine behind the frame MCP and the map driver.

Consolidates the proven, self-gating scripts into one callable layer. Each function
subprocesses the torch venv to run a script and returns its JSON. Thresholds,
held-out splits, and nulls stay inside the scripts: callers cannot move the bar.
All outputs are acceptance-lane measurements, not exact certificates.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

REPO = Path(os.environ.get("FRAME_REPO", str(Path(__file__).resolve().parents[2])))
PY = os.environ.get("FRAME_PY", os.path.expanduser("~/jotnar-venv/bin/python"))
OUT = Path(os.environ.get("FRAME_OUT", str(REPO / "target" / "frame-mcp")))

REGISTRY = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen25-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2-7b-instruct": "Qwen/Qwen2-7B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "mistral-7b-v02": "mistralai/Mistral-7B-Instruct-v0.2",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}
FRAMES = ["negation", "certainty", "tense", "number", "sentiment", "formality", "politeness"]


def resolve(model: str) -> str:
    if model in REGISTRY:
        return model
    for k, v in REGISTRY.items():
        if v == model:
            return k
    return model


def hfid(model: str) -> str:
    return REGISTRY.get(resolve(model), model)


def _run(script: str, args: list[str], timeout: int = 3600, subdir: str = "tools") -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(REPO / "llm" / subdir / script)] + args
    p = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
    return {"returncode": p.returncode, "stderr_tail": (p.stderr or "")[-600:]}


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def atlas(model: str) -> dict:
    key = resolve(model)
    r = _run("negation_certify_atlas.py", ["--models", key, "--out", str(OUT / "atlas")])
    d = _json(OUT / "atlas" / f"neg_atlas_{key}.json")
    if not d:
        return {"ok": False, "error": "atlas failed", **r}
    return {"ok": True, "model": d["model"], "layer": d["layer"],
            "matrix": d["M"], "diagonal_dominance": d["diag_dominance"],
            "valid_decisions": d["valid_decisions"]}


def certify(model: str, carriers: str = "Request:,Rewrite:", folds: int = 5,
            layer_frac: float = 0.6) -> dict:
    key = resolve(model)
    r = _run("negation_certify_prereg.py",
             ["--models", key, "--carriers", carriers, "--folds", str(folds),
              "--ctrl-frac", str(layer_frac), "--out", str(OUT / "certify")])
    d = _json(OUT / "certify" / f"neg_pre_{key}.json")
    if not d:
        return {"ok": False, "error": "certify failed", **r}
    return {"ok": True, "model": d["model"], "layer": d["layer"], "folds": d["folds"],
            "pass_rate": {c: d["per_carrier"][c]["pass_rate"] for c in d["per_carrier"]}}


def explain(model: str) -> dict:
    key = resolve(model)
    r = _run("negation_explain_mistral.py", ["--models", key, "--out", str(OUT / "explain")])
    d = _json(OUT / "explain" / "neg_mistral_all.json")
    if not d:
        return {"ok": False, "error": "explain failed", **r}
    return {"ok": True, "model": key, "diag": d.get(key, {}).get("per_layer", {})}


def site_sweep(model: str, layers: str = "8,10,12,14,16,18,22") -> dict:
    hf = hfid(model); base = hf.split("/")[-1]
    r = _run("negation_site.py", ["--model", hf, "--layers", layers, "--out", str(OUT / "site")])
    d = _json(OUT / "site" / f"negation_{base}.json")
    if not d:
        return {"ok": False, "error": "site sweep failed", **r}
    return {"ok": True, "model": d["model"], "results": d["results"]}


def two_site(model: str, layers: str = "14,16,18,22") -> dict:
    hf = hfid(model); base = hf.split("/")[-1]
    r = _run("two_site_compose.py", ["--model", hf, "--layers", layers, "--out", str(OUT / "two-site")])
    d = _json(OUT / "two-site" / f"two_site_{base}.json")
    if not d:
        return {"ok": False, "error": "two-site failed", **r}
    return {"ok": True, "model": d["model"], "best": d.get("best"),
            "best_result": d.get("best_result"), "controls": d.get("controls")}


STYLE_FRAMES = ("sentiment", "formality", "politeness")


def discover(model: str, frame: str = "sentiment", layer: int = 14) -> dict:
    """Auto-discover a style frame: run the audited portfolio loop (frame_loop.py) which
    proposes candidate designs, gates each, audits against known verdicts, and proposes
    next steps. Grammar frames are covered by atlas(); this is for style frames."""
    if frame not in STYLE_FRAMES:
        return {"ok": False, "error": f"discover supports {STYLE_FRAMES}; use atlas for grammar frames"}
    hf = hfid(model)
    out = OUT / "discover" / frame
    r = _run("frame_loop.py", ["--model", hf, "--layer", str(layer), "--apply", frame,
                               "--multi", "--out", str(out)], subdir="auto")
    files = sorted(out.glob("frame_loop_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return {"ok": False, "error": "discover failed", **r}
    d = json.loads(files[-1].read_text())
    conds = [{"name": c["name"], "verdict": c["verdict"], "transfer": c["transfer"],
              "content": c["content"], "causal_sign": c["causal_sign"],
              "null_shift": c["null_shift"], "reasons": c["reasons"], "next": c["next"]}
             for c in d["conditions"]]
    return {"ok": True, "frame": frame, "model": d["model"], "layer": d["layer"],
            "gate_discriminative": d["gate_discriminative"], "audit_agree": d["audit_agree"],
            "conditions": conds}


def report(model: str, deep: bool = True) -> dict:
    """Map a model: atlas + (deep) negation site sweep, two-site composition, register
    certification. Writes ATLAS_<model>.md. Draft only; acceptance-lane."""
    a = atlas(model)
    if not a.get("ok"):
        return a
    parts = [f"# Frame atlas — {a['model']}",
             "",
             f"Layer {a['layer']}. **Acceptance-lane measurement**, not an exact certificate.",
             "", "## Cross-decision matrix (x1e3; rows=direction, cols=decision)", ""]
    dd = a["diagonal_dominance"]; M = a["matrix"]; decs = a["valid_decisions"]
    parts.append("| dir | " + " | ".join(decs) + " |")
    parts.append("|---|" + "---:|" * len(decs))
    for f in FRAMES:
        if f in M:
            parts.append(f"| {f} | " + " | ".join(f"{M[f][g]*1e3:+.1f}" if g in M[f] else "-" for g in decs) + " |")
    parts += ["", "## Diagonal dominance", "",
              "| decision | diagonal-dominant |", "|---|---|"]
    for g in decs:
        parts.append(f"| {g} | {'yes' if dd.get(g) else 'no'} |")

    if deep:
        s = site_sweep(model)
        if s.get("ok"):
            parts += ["", "## Negation site sweep (causal sign: mean vs last-token)", "",
                      "| layer | mean | last |", "|---:|---:|---:|"]
            for L, row in s["results"].items():
                m = row.get("mean", {}).get("sign"); l = row.get("last", {}).get("sign")
                parts.append(f"| {L} | {m} | {l} |")
        t = two_site(model)
        if t.get("ok"):
            br = t.get("best_result") or {}
            parts += ["", "## Two-site negation composition", "",
                      f"best `{t.get('best')}`: transfer {br.get('transfer')}, "
                      f"content {br.get('content')}, orth {br.get('orth_cross')}, "
                      f"causal {br.get('causal_sign')}."]
        c = certify(model)
        if c.get("ok"):
            parts += ["", "## Politeness (pre-registered framing) — OOF pass rate", "",
                      "| carrier | OOF |", "|---|---:|"]
            for carrier, rate in c["pass_rate"].items():
                parts.append(f"| {carrier} | {rate} |")

    parts += ["", "## Honest limits",
              "- Acceptance-lane; thresholds/held-out/null fixed inside the scripts.",
              "- One base model, relative-depth layer (0.6n) unless noted.",
              "- The atlas is measurement; deep-dive sections are negation/politeness specific."]
    md = "\n".join(parts)
    safe = resolve(model).replace("/", "_")
    p = OUT / f"ATLAS_{safe}.md"
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(md)
    return {"ok": True, "model": a["model"], "markdown_path": str(p), "markdown": md}


def surface(model: str, discover: bool = False) -> dict:
    """Assemble a control surface for a model at the atlas layer: for each axis its
    effect on its own decision (authority) and leak into the others (coupling), plus any
    prior certified realization (e.g. discovered politeness designs). Writes
    surface_<model>.json + SURFACE_<model>.md. Acceptance-lane."""
    a = atlas(model)
    if not a.get("ok"):
        return a
    key = resolve(model)
    M = a["matrix"]; dd = a["diagonal_dominance"]; decs = a["valid_decisions"]
    axes = []
    for f in decs:
        if f not in M:
            continue
        own = M[f][f]
        leak = {g: (M[f][g] / own if abs(own) > 1e-9 else None) for g in decs if g != f}
        top = None
        if leak:
            tg = max(leak, key=lambda g: abs(leak[g]) if leak[g] is not None else -1)
            top = [tg, leak[tg]]
        axes.append({"frame": f, "effect_own": own, "diagonal_dominant": bool(dd.get(f)),
                     "leak": leak, "top_leak": top})
    surf = {"model": a["model"], "layer": a["layer"], "diagonal_dominance": dd,
            "matrix": M, "axes": axes}
    # attach prior discovered-design certificate if present (no re-run)
    cd = None
    for cand in (OUT / "certify" / f"cert_design_{key}.json",
                 REPO / "target" / "certify-design" / f"cert_design_{key}.json"):
        if cand.exists():
            cd = cand
            break
    if cd:
        try:
            d = json.loads(cd.read_text())
            surf["politeness_designs"] = {k: v["pass_rate"] for k, v in d.get("designs", {}).items()}
        except Exception:
            pass
    lines = [f"# Control surface — {a['model']}", "",
             f"layer {a['layer']}; **acceptance-lane**, not exact.", "",
             "| axis | effect (own) | diagonal-dominant | top leak (coupling) |", "|---|---:|---:|---|"]
    for ax in axes:
        tl = ax["top_leak"]
        tls = f"{tl[0]} {tl[1]:+.2f}" if tl and tl[1] is not None else "-"
        lines.append(f"| {ax['frame']} | {ax['effect_own']*1e3:+.1f} | "
                     f"{'yes' if ax['diagonal_dominant'] else 'no'} | {tls} |")
    if surf.get("politeness_designs"):
        lines += ["", "## Discovered politeness realizations (OOF pass rate)", "",
                  "| design | pass |", "|---|---:|"]
        for k, v in surf["politeness_designs"].items():
            lines.append(f"| {k} | {v} |")
    lines += ["", "## Notes",
              "- `effect` = per-unit (x1e3) effect of the axis direction on its own decision.",
              "- `leak` = effect on another decision relative to its own; large = coupled.",
              "- Coupled axes must be re-gated when composed. Acceptance-lane."]
    md = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"SURFACE_{key}.md"; p.write_text(md)
    jp = OUT / f"surface_{key}.json"; jp.write_text(json.dumps(surf, indent=2))
    return {"ok": True, "model": a["model"], "surface_json": str(jp),
            "markdown_path": str(p), "axes": axes, "markdown": md}


def calibrate(model: str, frames: str = "", alphas: str = "0,0.25,0.5,1,2,4,8") -> dict:
    """Alpha dose-response per axis: linear slope, linear regime, crossover alpha,
    saturation ratio, finiteness. Turns per-unit effect into a usable strength."""
    key = resolve(model)
    args = ["--models", key, "--alphas", alphas]
    if frames:
        args += ["--frames", frames]
    r = _run("frame_calibrate_alpha.py", args)
    d = _json(OUT / "calibrate-alpha" / f"calib_{key}.json")
    if not d:
        return {"ok": False, "error": "calibrate failed", **r}
    return {"ok": True, "model": d["model"], "layer": d["layer"], "axes": d["axes"]}
