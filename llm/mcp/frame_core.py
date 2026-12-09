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


def atlas(model: str, reuse: bool = False) -> dict:
    key = resolve(model)
    if reuse:
        for cand in (OUT / "atlas" / f"neg_atlas_{key}.json",
                     REPO / "target" / "frame-mcp" / "atlas" / f"neg_atlas_{key}.json",
                     REPO / "target" / "atlas" / f"neg_atlas_{key}.json"):
            d = _json(cand)
            if d:
                return {"ok": True, "model": d["model"], "layer": d["layer"],
                        "matrix": d["M"], "diagonal_dominance": d["diag_dominance"],
                        "valid_decisions": d["valid_decisions"], "cached": True}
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


def _artifact(dirs, filename: str):
    """First existing json among candidate dirs (no re-run)."""
    for d in dirs:
        p = Path(d) / filename
        if p.exists():
            return _json(p)
    return None


def _composition_verdict(inter, leak):
    """Classify a pair's decision side at one alpha. Returns (label, ok)."""
    bad = [x for x in (inter, leak) if x is not None]
    if not bad:
        return "unknown", None
    if inter is not None and inter < 0.85:
        return "sub-additive", False
    if leak is not None and abs(leak) >= 0.35:
        return "entangled", False
    if inter is not None and abs(inter - 1.0) <= 0.15 and (
            leak is None or abs(leak) <= 0.2):
        return "additive", True
    return "mixed", None


def surface(model: str, discover: bool = False) -> dict:
    """Assemble a control surface for a model at the atlas layer: for each axis its
    effect on its own decision (authority) and leak into the others (coupling), plus any
    prior certified realization (e.g. discovered politeness designs), its alpha
    calibration (recommended strength / saturation), and pair composition verdicts.
    Writes surface_<model>.json + SURFACE_<model>.md. Acceptance-lane."""
    a = atlas(model, reuse=True)
    if not a.get("ok"):
        return a
    key = resolve(model)
    M = a["matrix"]; dd = a["diagonal_dominance"]; decs = a["valid_decisions"]
    cdirs = (OUT / "calibrate-alpha", REPO / "target" / "calibrate-alpha",
             REPO / "demos/geometric-downcast/content/calibrate-alpha")
    gdirs = (OUT / "compose-gate", REPO / "target" / "compose-gate",
             REPO / "demos/geometric-downcast/content/compose-gate")
    sdirs = (OUT / "steer-gate", REPO / "target" / "steer-gate",
             REPO / "demos/geometric-downcast/content/steer-gate")
    ddirs = (OUT / "steer-discover", REPO / "target" / "steer-discover",
             REPO / "demos/geometric-downcast/content/steer-discover")
    ndirs = (OUT / "navigate", REPO / "target" / "navigate",
             REPO / "demos/geometric-downcast/content/navigate")
    calib = _artifact(cdirs, f"calib_{key}.json")
    compose = _artifact(gdirs, f"compose_{key}.json")
    steer = (_artifact(sdirs, f"steer_{key}.json")
             or _artifact(sdirs, f"steer_{hfid(key).replace('/', '_')}.json"))
    compose_alpha = 0.5  # calibrated composing regime (see calibrate-alpha)

    def best_discovery(frame):
        """Best gated (layer, realization) from a discovery sweep, if recorded."""
        for cand in ddirs:
            p = Path(cand) / f"discover_steer_{key}_{frame}.json"
            if not p.exists():
                continue
            d = _json(p); best = None
            for cell, c in d.get("cells", {}).items():
                try:
                    L = int(cell.split("@")[0][1:]); al = float(cell.split("@a")[-1])
                except Exception:
                    continue
                for rname, r in c.get("realizations", {}).items():
                    if r.get("pass") and (best is None or r["sep"] > best["sep"]):
                        best = {"layer": L, "realization": rname, "sep": r["sep"],
                                "alpha": al, "sep_null": c.get("sep_null")}
            if best:
                return best
        return None

    def navigation(frame):
        """Recorded controller runs for this frame (goal, verdict, chosen move)."""
        rows, seen = [], set()
        for cand in ndirs:
            for p in sorted(Path(cand).glob(f"navigate_{key}_{frame}_*.json")):
                d = _json(p)
                if not d:
                    continue
                comp = d.get("compose") or {}
                label = d.get("goal")
                if comp:
                    label = f"{label} + {comp.get('frame2')}:{comp.get('goal2')}"
                    wv = comp.get("weight")
                    if wv is not None:
                        label += f" w{wv}"
                    if comp.get("multi_site"):
                        label += f" msL{comp.get('layer2')}"
                    if comp.get("method") == "select":
                        label += " [select]"
                k = (label, d.get("prompt"))
                if k in seen:
                    continue
                seen.add(k)
                ch = d.get("chosen") or {}
                ctl = d.get("control") or {}
                gm, nm = ctl.get("goal_move"), ctl.get("null_move")
                if comp:
                    a1 = (comp.get("axis1") or {}).get("target") or {}
                    gm = a1.get("gm", comp.get("goal_move1"))
                    nm = a1.get("nm", comp.get("null_move1"))
                rows.append({"goal": label, "prompt": d.get("prompt"),
                             "verdict": d.get("verdict"),
                             "chosen": {k2: ch.get(k2) for k2 in ("realization", "layer", "position", "alpha")},
                             "goal_move": gm, "null_move": nm})
        return rows

    # summarise the generation-level steering gate per frame (lowest alpha)
    gen_summary = {}
    if steer:
        for frame, row in steer.get("frames", {}).items():
            al = row.get("alphas", {})
            if not al:
                continue
            a0 = min(al, key=lambda x: float(x))
            ar = al[a0]
            cands = {n: ar[n]["sep"] for n in ("design", "content_last") if n in ar}
            best = max(cands, key=lambda n: abs(cands[n])) if cands else None
            gen_summary[frame] = {
                "verdict": ar.get("verdict"), "alpha": float(a0), "preferred": best,
                "sep_best": cands.get(best),
                "weak": (cands.get(best) is not None and cands.get(best) < 0.5),
                "sep_design": ar.get("design", {}).get("sep"),
                "sep_content_last": ar.get("content_last", {}).get("sep"),
                "sep_content_mean": ar.get("content_mean", {}).get("sep"),
                "sep_null": ar.get("null", {}).get("sep"),
                "preferred_texts": (ar.get(best, {}).get("plus_texts", []) if best else [])[:3],
            }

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
        ax = {"frame": f, "effect_own": own, "diagonal_dominant": bool(dd.get(f)),
              "leak": leak, "top_leak": top}
        if calib and f in calib.get("axes", {}):
            c = calib["axes"][f]
            ax["alpha"] = {"linear_until": c.get("linear_until"),
                           "crossover": c.get("crossover"),
                           "sat_ratio": c.get("sat_ratio"),
                           "slope": c.get("slope"),
                           "recommended_alpha": compose_alpha}
        if f in gen_summary:
            ax["generation"] = gen_summary[f]
        disc = best_discovery(f)
        if disc:
            ax["discovery"] = disc
        nav = navigation(f)
        if nav:
            ax["navigation"] = nav
        axes.append(ax)
    surf = {"model": a["model"], "layer": a["layer"], "diagonal_dominance": dd,
            "matrix": M, "axes": axes, "compose_alpha": compose_alpha}
    if gen_summary:
        surf["generation"] = gen_summary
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
    # attach composition verdicts (no re-run): classify each pair at compose_alpha
    if compose:
        pairs = {}
        for pairname, rows in compose.get("pairs", {}).items():
            # pick the row closest to the target alpha
            keys = [k for k in rows if k.replace(".", "", 1).isdigit()]
            if not keys:
                continue
            ak = min(keys, key=lambda k: abs(float(k) - compose_alpha))
            row = rows[ak]
            sides = {}
            verdicts = []
            for dec in pairname.split("+"):
                r = row.get(dec, {})
                inter = r.get("interaction"); leak = r.get("leak")
                label, ok = _composition_verdict(inter, leak)
                sides[dec] = {"interaction": inter, "leak": leak, "verdict": label,
                              "additive": ok, "alpha": float(ak)}
                verdicts.append((label, ok))
            # pair-level: additive only if every side is additive
            if all(ok is True for _, ok in verdicts):
                pair_verdict = "additive"
            elif any(label == "entangled" for label, _ in verdicts):
                pair_verdict = "entangled"
            elif any(label == "sub-additive" for label, _ in verdicts):
                pair_verdict = "sub-additive"
            else:
                pair_verdict = "mixed"
            pairs[pairname] = {"alpha": float(ak), "verdict": pair_verdict, "sides": sides}
        surf["composition"] = {"compose_alpha": compose_alpha, "pairs": pairs}

    lines = [f"# Control surface — {a['model']}", "",
             f"layer {a['layer']}; **acceptance-lane**, not exact. compose at α={compose_alpha}.",
             "", "| axis | effect (own) | diag-dominant | top leak | linear-until α | crossover α |",
             "|---|---:|---:|---|---:|---:|"]
    for ax in axes:
        tl = ax["top_leak"]
        tls = f"{tl[0]} {tl[1]:+.2f}" if tl and tl[1] is not None else "-"
        al = ax.get("alpha", {})
        lu = al.get("linear_until")
        cx = al.get("crossover")
        lines.append(f"| {ax['frame']} | {ax['effect_own']*1e3:+.1f} | "
                     f"{'yes' if ax['diagonal_dominant'] else 'no'} | {tls} | "
                     f"{lu if lu is not None else '-'} | "
                     f"{('%.2f' % cx) if cx is not None else 'none'} |")
    if surf.get("composition"):
        lines += ["", f"## Composition verdicts (α = {compose_alpha})", "",
                  "| pair | verdict | interaction (per side) | leak (per side) |", "|---|---|---|---|"]
        for pairname, pv in surf["composition"]["pairs"].items():
            decs_ = pairname.split("+")
            inter = " / ".join(
                (f"{pv['sides'][d]['interaction']:.2f}"
                 if pv["sides"].get(d, {}).get("interaction") is not None else "-") for d in decs_)
            leak = " / ".join(
                (f"{pv['sides'][d]['leak']:+.2f}"
                 if pv["sides"].get(d, {}).get("leak") is not None else "-") for d in decs_)
            lines.append(f"| {pairname} | {pv['verdict']} | {inter} | {leak} |")
    if surf.get("generation"):
        lines += ["", "## Generation steering (α = smallest calibrated)", "",
                  "| frame | verdict | preferred estimator | sep (best) | design | content-last | content-mean | null |",
                  "|---|---|---|---|---:|---:|---:|---:|---:|"]
        for frame, g in surf["generation"].items():
            def fnum(x):
                return f"{x:+.2f}" if isinstance(x, (int, float)) else "-"
            verd = g.get("verdict")
            if g.get("weak"):
                verd = f"{verd} (weak)"
            lines.append(f"| {frame} | {verd} | {g.get('preferred')} | "
                         f"{fnum(g.get('sep_best'))} | {fnum(g.get('sep_design'))} | "
                         f"{fnum(g.get('sep_content_last'))} | {fnum(g.get('sep_content_mean'))} | "
                         f"{fnum(g.get('sep_null'))} |")
    disc_axes = [ax for ax in axes if ax.get("discovery")]
    if disc_axes:
        lines += ["", "## Discovered best site (realization × layer)", "",
                  "| axis | realization | layer | sep | α |", "|---|---|---:|---:|---:|"]
        for ax in disc_axes:
            d = ax["discovery"]
            lines.append(f"| {ax['frame']} | {d.get('realization')} | {d.get('layer')} | "
                         f"{d.get('sep', 0.0):+.2f} | {d.get('alpha')} |")
    nav_axes = [ax for ax in axes if ax.get("navigation")]
    if nav_axes:
        lines += ["", "## Controller runs (navigate)", "",
                  "| axis | goal | verdict | chosen (realization @ layer/pos/α) | goal_move | null_move |",
                  "|---|---|---|---|---:|---:|"]
        for ax in nav_axes:
            for n in ax["navigation"]:
                ch = n.get("chosen") or {}
                gm = n.get("goal_move"); nm = n.get("null_move")
                fmt = lambda x: f"{x:+.2f}" if isinstance(x, (int, float)) else "-"
                lines.append(f"| {ax['frame']} | {n.get('goal')} | {n.get('verdict')} | "
                             f"{ch.get('realization')} @ L{ch.get('layer')}/{ch.get('position')}/"
                             f"α{ch.get('alpha')} | {fmt(gm)} | {fmt(nm)} |")
    if surf.get("politeness_designs"):
        lines += ["", "## Discovered politeness realizations (OOF pass rate)", "",
                  "| design | pass |", "|---|---:|"]
        for k, v in surf["politeness_designs"].items():
            lines.append(f"| {k} | {v} |")
    lines += ["", "## Notes",
              "- `effect` = per-unit (x1e3) effect of the axis direction on its own decision.",
              "- `leak` = effect on another decision relative to its own; large = coupled.",
              "- `linear-until`/`crossover`: α ceiling before saturation / where the decision flips.",
              "- `composition`: additive only if interaction≈1 and leak small on every side;",
              "  **re-gate every composition at its target α** — never sum individual effects.",
              "- `generation`: separation = marker(+v) − marker(−v) on free generation; the",
              "  preferred estimator is the strongest of design / content-last at the smallest α.",
              "  `(weak)` = best separation < 0.5: passes the null but the effect is small — inspect samples.",
              "- `discovery`: best gated (realization × layer) from a site sweep.",
              "- `navigation`: recorded controller runs (goal, verdict, chosen move).",
              "- Acceptance-lane."]
    md = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"SURFACE_{key}.md"; p.write_text(md)
    jp = OUT / f"surface_{key}.json"; jp.write_text(json.dumps(surf, indent=2))
    return {"ok": True, "model": a["model"], "surface_json": str(jp),
            "markdown_path": str(p), "axes": axes,
            "composition": surf.get("composition"),
            "generation": surf.get("generation"),
            "calibration_attached": bool(calib), "markdown": md}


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


def steer(model: str, frames: str = "", alphas: str = "0.5,1.0") -> dict:
    """Generation steering gate: content vs design direction vs null on free generation.
    Returns per-frame verdict (content_control / design_control / both / none) and the
    separations. Acceptance-lane."""
    key = resolve(model)
    args = ["--model", key, "--alphas", alphas]
    if frames:
        args += ["--frames", frames]
    r = _run("frame_steer_gate.py", args)
    d = None
    for cand in (OUT / "steer-gate", REPO / "target" / "steer-gate"):
        d = d or _json(cand / f"steer_{key}.json")
        d = d or _json(cand / f"steer_{hfid(key).replace('/', '_')}.json")
    if not d:
        return {"ok": False, "error": "steer failed", **r}
    return {"ok": True, "model": d["model"], "layer": d["layer"], "frames": d["frames"]}


def wbp(model: str, goal1: str = "formal", goal2: str = "positive", layer: int = 16,
        train: int = 4, samples: int = 6, mus: str = "0.5,1.0,2.0", rotations: int = 0) -> dict:
    """WBP slice for the composition wall: residual peel + held-out selection over interaction
    features (additive / elementwise product / product-gain / Hadamard-rotated products) with
    a decoy. Returns the peel (structured vs ergodic) and the held-out verdict
    (wall-broken vs genuine-wall). Acceptance-lane; WBP proposes, the marker gate judges."""
    key = resolve(model)
    args = ["--model", key, "--goal1", goal1, "--goal2", goal2, "--layer", str(layer),
            "--train", str(train), "--samples", str(samples), "--mus", mus,
            "--rotations", str(rotations)]
    r = _run("frame_wbp_compose.py", args)
    d = None
    for cand in (OUT / "wbp-compose", REPO / "target" / "wbp-compose"):
        d = d or _json(cand / f"wbp_{key}_{goal1}_{goal2}.json")
    if not d:
        return {"ok": False, "error": "wbp failed", **r}
    return {"ok": True, "model": d["model"], "layer": d["layer"], "peel": d.get("peel"),
            "selection": d.get("selection"), "conditions": d.get("conditions")}


def wbp_fit(model: str, goal1: str = "formal", goal2: str = "positive", layer: int = 16,
            peel: int = 4, ergodic: float = 0.10, feature_mode: str = "post") -> dict:
    """Fitted interaction readout P=aF+bS+cF*S (held-out), then peel until the residual AR(2)
    is ergodic (with a data-sufficiency guard). feature_mode: pre (clean state) or post
    (state under the additive move). Verdict: ergodic / structure-remains / no-signal /
    underpowered. Mirrors the Jotnar listing interact3.asm (train A,B,C with jotnar-fit)."""
    key = resolve(model)
    args = ["--model", key, "--goal1", goal1, "--goal2", goal2, "--layer", str(layer),
            "--peel", str(peel), "--ergodic", str(ergodic), "--feature-mode", feature_mode]
    r = _run("frame_wbp_fit.py", args)
    d = None
    for cand in (OUT / "wbp-fit", REPO / "target" / "wbp-fit"):
        d = d or _json(cand / f"wbpfit_{key}_{goal1}_{goal2}_{feature_mode}.json")
    if not d:
        return {"ok": False, "error": "wbp_fit failed", **r}
    keys = ("model", "layer", "n", "feature_mode", "r2_linear", "r2_interaction", "c_hat",
            "peel", "verdict", "interaction_generalizes")
    return {"ok": True, **{k: d.get(k) for k in keys}}


def wbp_grid(model: str, goal1: str = "formal", goal2: str = "positive",
             layers: str = "0.4,0.5,0.6,0.7", samples: int = 3,
             position: str = "last") -> dict:
    """Two-axis WBP grid: site (layer) x basis (linear vs product interaction). Per layer:
    held-out R^2, c(L), residual AR(2). Verdict: navigable-cell (a layer where the interaction
    generalizes) or no-signal-across-sites. position: last/all/content injection site."""
    key = resolve(model)
    args = ["--model", key, "--goal1", goal1, "--goal2", goal2, "--layers", layers,
            "--samples", str(samples), "--position", position]
    r = _run("frame_wbp_grid.py", args)
    d = None
    for cand in (OUT / "wbp-grid", REPO / "target" / "wbp-grid",
                 REPO / "demos/geometric-downcast/content/wbp-grid"):
        d = d or _json(cand / f"wbpgrid_{key}_{goal1}_{goal2}_{position}.json")
        d = d or _json(cand / f"wbpgrid_{key}_{goal1}_{goal2}.json")
    if not d:
        return {"ok": False, "error": "wbp_grid failed", **r}
    return {"ok": True, "model": d.get("model"), "layers": d.get("layers"),
            "verdict": d.get("verdict"), "n": d.get("n"), "position": d.get("position")}


def wbp_basis(model: str, goal1: str = "formal", goal2: str = "positive", layer: int = 19,
              ranks: str = "1,2,3", position: str = "last") -> dict:
    """Basis search at one site: low-rank bilinear readout on the post-move state (PCA coords +
    products), rank selected on train, held-out, with a random-basis decoy and a
    data-sufficiency guard. position: last/all/content. Verdict: basis-found / no-basis /
    underpowered."""
    key = resolve(model)
    args = ["--model", key, "--goal1", goal1, "--goal2", goal2, "--layer", str(layer),
            "--ranks", ranks, "--position", position]
    r = _run("frame_wbp_basis.py", args)
    d = None
    for cand in (OUT / "wbp-basis", REPO / "target" / "wbp-basis",
                 REPO / "demos/geometric-downcast/content/wbp-basis"):
        d = d or _json(cand / f"wbpbas_{key}_{goal1}_{goal2}_L{layer}_{position}.json")
        d = d or _json(cand / f"wbpbas_{key}_{goal1}_{goal2}_L{layer}.json")
    if not d:
        return {"ok": False, "error": "wbp_basis failed", **r}
    return {"ok": True, "model": d.get("model"), "layer": d.get("layer"), "n": d.get("n"),
            "real": d.get("real"), "decoy": d.get("decoy"), "best_rank": d.get("best_rank"),
            "verdict": d.get("verdict")}


def wbp_mgop(model: str, goal1: str = "formal", goal2: str = "positive",
             models: str = "") -> dict:
    """MGOP gate: multi-projection convergence (the step the reduced WBP drops). Reads the site
    and basis projection scores and applies convergence_ratio = sigma/mean: <0.01 bound,
    >0.05 new-structure (recurse on the divergent projection), else inconclusive. Also reports
    the §10 real/decoy ratio (>5 likely real, <=2 numerology). `models` adds a cross-model
    projection family."""
    key = resolve(model)
    r = _run("frame_wbp_mgop.py", ["--model", key, "--goal1", goal1, "--goal2", goal2,
                                   "--models", models])
    d = None
    for cand in (OUT / "wbp-mgop", REPO / "target" / "wbp-mgop"):
        d = d or _json(cand / f"mgop_{key}_{goal1}_{goal2}.json")
    if not d:
        return {"ok": False, "error": "wbp_mgop failed", **r}
    return {"ok": True, "model": d.get("model"), "site_gate": d.get("site_gate"),
            "basis_gate": d.get("basis_gate"), "model_gate": d.get("model_gate"),
            "calibration_ratio": d.get("calibration_ratio"), "verdict": d.get("verdict")}


def wall_break(model: str, goal1: str = "formal", goal2: str = "positive",
               models: str = "qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02",
               position: str = "last", positions: str = "") -> dict:
    """Full wall-breaking protocol (GOP/MGOP) as one decision: runs the MGOP multi-projection
    gate (site, basis, model, position families), applies the §9/§10 calibration guardrail, and
    returns status/action (certified-bound→contract, promote-recurse→specialize,
    numerology→reject, underpowered→collect-data, inconclusive→monitor)."""
    key = resolve(model)
    r = _run("frame_wall_break.py", ["--model", key, "--goal1", goal1, "--goal2", goal2,
                                     "--models", models, "--position", position,
                                     "--positions", positions])
    d = None
    for cand in (OUT / "wall-break", REPO / "target" / "wall-break"):
        d = d or _json(cand / f"wallbreak_{key}_{goal1}_{goal2}_{position}.json")
    if not d:
        return {"ok": False, "error": "wall_break failed", **r}
    return {"ok": True, **{k: d.get(k) for k in (
        "model", "position", "triage", "stages", "model_profile_corr",
        "calibration_ratio", "basis_credibility", "status", "action", "divergent")}}


def wall_auto(model: str, goal1: str = "formal", goal2: str = "positive",
              models: str = "qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02",
              position: str = "last", positions: str = "last,all,content") -> dict:
    """Autonomous wall dossier: runs the full protocol and returns the decision, a concrete
    action plan, and a markdown dossier. One call -> a defensible verdict."""
    key = resolve(model)
    r = _run("frame_wall_auto.py", ["--model", key, "--goal1", goal1, "--goal2", goal2,
                                    "--models", models, "--position", position,
                                    "--positions", positions])
    d = None; md = None
    for cand in (OUT / "wall-dossier", REPO / "target" / "wall-dossier",
                 REPO / "demos/geometric-downcast/content/wall-dossier"):
        p = cand / f"walldossier_{key}_{goal1}_{goal2}_{position}.json"
        if p.exists():
            d = json.loads(p.read_text())
        m = cand / f"WALL_DOSSIER_{key}_{goal1}_{goal2}_{position}.md"
        if m.exists():
            md = m.read_text()
    if not d:
        return {"ok": False, "error": "wall_auto failed", **r}
    dd = d.get("dossier", {})
    return {"ok": True, "model": dd.get("model"), "status": dd.get("status"),
            "action": dd.get("action"), "basis_credibility": dd.get("basis_credibility"),
            "action_plan": d.get("action_plan"), "dossier_markdown": md}


def decode_passrate(model: str, goal1: str = "formal", goal2: str = "positive",
                    probes: int = 3, draws: int = 5, best_of: int = 24) -> dict:
    """Decoding-time selection measured as a pass RATE over draws: does best-of-N satisfy both
    goals reliably, or only on favorable draws? Returns overall pass rate + margin spread."""
    key = resolve(model)
    r = _run("frame_decode_passrate.py", ["--model", key, "--goal1", goal1, "--goal2", goal2,
                                          "--probes", str(probes), "--draws", str(draws),
                                          "--best-of", str(best_of)])
    d = None
    for cand in (OUT / "decode-passrate", REPO / "target" / "decode-passrate"):
        d = d or _json(cand / f"passrate_{key}_{goal1}_{goal2}.json")
    if not d:
        return {"ok": False, "error": "decode_passrate failed", **r}
    return {"ok": True, "model": d.get("model"), "overall_pass_rate": d.get("overall_pass_rate"),
            "margin_f": d.get("margin_f"), "margin_s": d.get("margin_s"),
            "per_probe": d.get("per_probe")}


def decode_constrain(model: str, prompt: str = "Write a short message to a colleague about the budget:\nMessage:",
                     samples: int = 8, max_new: int = 16) -> dict:
    """Hard constrained decoder: force both marker classes mid-sequence; measure whether the
    result is coherent (both markers, fluency NLL, repetition) vs unconstrained. Verdict:
    coherent-coexpression (the model can co-express) or forced-degraded (it cannot)."""
    key = resolve(model)
    r = _run("frame_decode_constrain.py", ["--model", key, "--prompt", prompt,
                                           "--samples", str(samples), "--max-new", str(max_new)])
    d = None
    for cand in (OUT / "decode-constrain", REPO / "target" / "decode-constrain"):
        d = d or _json(cand / f"constrain_{key}.json")
    if not d:
        return {"ok": False, "error": "decode_constrain failed", **r}
    return {"ok": True, "model": d.get("model"), "baseline": d.get("baseline"),
            "constrained": d.get("constrained"), "nll_delta": d.get("nll_delta"),
            "verdict": d.get("verdict"), "constrained_texts": d.get("constrained_texts")}


def realization(model: str, idea: str = "hello world", samples: int = 5) -> dict:
    """Realization switch: a decision-site direction that flips the same idea between English and
    code; gated on realization flip + idea persistence. Verdict: realization-controlled /
    idea-lost / realization-failed."""
    key = resolve(model)
    r = _run("frame_realization.py", ["--model", key, "--idea", idea, "--samples", str(samples)])
    d = None
    for cand in (OUT / "realization", REPO / "target" / "realization"):
        d = d or _json(cand / f"realization_{key}.json")
    if not d:
        return {"ok": False, "error": "realization failed", **r}
    return {"ok": True, "model": d.get("model"), "idea": d.get("idea"),
            "alphas": d.get("alphas")}


def length_control(model: str, samples: int = 5) -> dict:
    """Length control: terse vs expansive direction, measured as generated token length; compared
    to the trivial max_new constraint. Verdict: length-controlled / length-failed."""
    key = resolve(model)
    r = _run("frame_length.py", ["--model", key, "--samples", str(samples)])
    d = None
    for cand in (OUT / "length", REPO / "target" / "length"):
        d = d or _json(cand / f"length_{key}.json")
    if not d:
        return {"ok": False, "error": "length_control failed", **r}
    return {"ok": True, "model": d.get("model"), "baseline_len": d.get("baseline_len"),
            "alphas": d.get("alphas"), "constraint_baseline": d.get("constraint_baseline")}


def realization_atlas(model: str, idea: str = "hello world", alpha: float = 0.5) -> dict:
    """Realization atlas: per-realization (English/code/SQL/LaTeX/JSON) direction vs English;
    apply +alpha and measure target hit (diagonal), leakage (off-diagonal), idea persistence."""
    key = resolve(model)
    r = _run("frame_realization_atlas.py", ["--model", key, "--idea", idea,
                                            "--alpha", str(alpha)])
    d = None
    for cand in (OUT / "realization-atlas", REPO / "target" / "realization-atlas"):
        d = d or _json(cand / f"ratlas_{key}.json")
    if not d:
        return {"ok": False, "error": "realization_atlas failed", **r}
    return {"ok": True, "model": d.get("model"), "idea": d.get("idea"), "alpha": d.get("alpha"),
            "baseline": d.get("baseline"), "directions": d.get("directions"),
            "examples": d.get("examples")}


def capability_realization(model: str, limit: int = 0) -> dict:
    """Capability vs realization: same exact-answer items under direct / cot / json / latex / code.
    Exact integer grading; paired McNemar gate; direction gate on the direct prompt; decomposition
    into format-only gain, compute gain, and tool (interpreter) gain."""
    key = resolve(model)
    args = ["--model", key]
    if limit:
        args += ["--limit", str(limit)]
    r = _run("frame_capability_realization.py", args, timeout=7200)
    d = None
    for cand in (OUT / "capability-realization", REPO / "target" / "capability-realization"):
        d = d or _json(cand / f"capreal_{key}.json")
    if not d:
        return {"ok": False, "error": "capability_realization failed", **r}
    return {"ok": True, "model": d.get("model"), "layer": d.get("layer"),
            "n_items": d.get("n_items"), "gates": d.get("gates"),
            "acc": {k: v.get("acc") for k, v in d.get("realizations", {}).items()},
            "extract_fail": {k: v.get("extract_fail") for k, v in d.get("realizations", {}).items()},
            "comparisons": d.get("comparisons"), "steer": d.get("steer"),
            "decomposition": d.get("decomposition")}
