#!/usr/bin/env python3
"""Separate MCP server for LLM frame discovery ("frame-harvest").

Distinct from the Jotnar MCP (which is exact geometric-assembly): this exposes the
empirical frame-discovery pipeline as agent tools. Each tool shells out to a proven,
self-gating script and returns its JSON. Thresholds, train/test splits, and nulls
live inside the scripts, so an agent calling these tools cannot move the bar or
cherry-pick a split.

Run (on the GPU box, with the mcp venv):
    ~/frame-mcp-venv/bin/python llm/mcp/frame_server.py
Env:
    FRAME_REPO  path to the repo clone (default: this file's repo root)
    FRAME_PY    python that has torch+transformers (default: ~/jotnar-venv/bin/python)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

try:
    from mcp.server.fastmcp import FastMCP as _Server  # mcp < 2
except Exception:
    from mcp.server.mcpserver import MCPServer as _Server  # mcp >= 2

REPO = Path(os.environ.get("FRAME_REPO", str(Path(__file__).resolve().parents[2])))
PY = os.environ.get("FRAME_PY", os.path.expanduser("~/jotnar-venv/bin/python"))
OUT = Path(os.environ.get("FRAME_OUT", str(REPO / "target" / "frame-mcp")))

REGISTRY = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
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


def run(script: str, args: list[str], timeout: int = 3600) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(REPO / "llm" / "tools" / script)] + args
    p = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, timeout=timeout)
    return {"returncode": p.returncode, "stderr_tail": (p.stderr or "")[-800:]}


mcp = _Server("frame-harvest")


@mcp.tool()
def frame_models() -> dict:
    """List the frame model registry (key -> HF id) and the atlas frames."""
    return {"models": REGISTRY, "frames": FRAMES}


@mcp.tool()
def frame_atlas(model: str) -> dict:
    """Map a model's frame atlas: directions x decisions cross-effect matrix, held-out;
    diagonal dominance per decision. Runs negation_certify_atlas.py (fixed thresholds)."""
    key = resolve(model)
    r = run("negation_certify_atlas.py", ["--models", key, "--out", str(OUT / "atlas")])
    path = OUT / "atlas" / f"neg_atlas_{key}.json"
    if not path.exists():
        return {"ok": False, "error": "atlas failed", **r}
    d = json.loads(path.read_text())
    return {"ok": True, "model": d["model"], "layer": d["layer"],
            "matrix": d["M"], "diagonal_dominance": d["diag_dominance"],
            "valid_decisions": d["valid_decisions"]}


@mcp.tool()
def frame_certify(model: str, carriers: str = "Request:,Rewrite:",
                  folds: int = 5, layer_frac: float = 0.6) -> dict:
    """Certify the pre-registered (frame, framing) pair on held-out folds. The framing
    is fixed (no search); returns out-of-fold pass rate per carrier. Runs
    negation_certify_prereg.py (fixed thresholds/held-out)."""
    key = resolve(model)
    r = run("negation_certify_prereg.py",
            ["--models", key, "--carriers", carriers, "--folds", str(folds),
             "--ctrl-frac", str(layer_frac), "--out", str(OUT / "certify")])
    path = OUT / "certify" / f"neg_pre_{key}.json"
    if not path.exists():
        return {"ok": False, "error": "certify failed", **r}
    d = json.loads(path.read_text())
    rates = {c: d["per_carrier"][c]["pass_rate"] for c in d["per_carrier"]}
    return {"ok": True, "model": d["model"], "layer": d["layer"], "folds": d["folds"],
            "pass_rate": rates}


@mcp.tool()
def frame_explain(model: str) -> dict:
    """Representation diagnostic: politeness direction coherence, held-out transfer, and
    snr per layer (is a failure representational or control?). Runs
    negation_explain_mistral.py."""
    key = resolve(model)
    r = run("negation_explain_mistral.py", ["--models", key, "--out", str(OUT / "explain")])
    path = OUT / "explain" / "neg_mistral_all.json"
    if not path.exists():
        return {"ok": False, "error": "explain failed", **r}
    d = json.loads(path.read_text())
    return {"ok": True, "model": key, "diag": d.get(key, {}).get("per_layer", {})}


@mcp.tool()
def frame_report(model: str) -> dict:
    """Map + explain in one call: atlas (diagonal dominance) and representation
    diagnostic, with a short markdown summary. Draft only; not a certificate."""
    atlas = frame_atlas(model)
    if not atlas.get("ok"):
        return atlas
    dd = atlas["diagonal_dominance"]
    lines = [f"# Frame atlas — {atlas['model']}",
             f"layer {atlas['layer']}; acceptance-lane measurement, not a certificate.", "",
             "| decision | diagonal-dominant |", "|---|---|"]
    for g in atlas["valid_decisions"]:
        lines.append(f"| {g} | {'yes' if dd.get(g) else 'no'} |")
    return {"ok": True, "model": atlas["model"], "atlas": atlas,
            "markdown": "\n".join(lines)}


if __name__ == "__main__":
    mcp.run()
