#!/usr/bin/env python3
"""Separate MCP server for LLM frame discovery ("frame-harvest").

Distinct from the Jotnar exact MCP. Thin wrapper over `frame_core` (which runs the
proven, self-gating scripts). Thresholds/held-out/null live in the scripts, so tools
cannot move the bar.

Run:  ~/frame-mcp-venv/bin/python llm/mcp/frame_server.py
Env:  FRAME_REPO (clone), FRAME_PY (torch venv python), FRAME_OUT (output dir).
"""
from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frame_core as fc  # noqa: E402

try:
    from mcp.server.fastmcp import FastMCP as _Server  # mcp < 2
except Exception:
    from mcp.server.mcpserver import MCPServer as _Server  # mcp >= 2

mcp = _Server("frame-harvest")


@mcp.tool()
def frame_models() -> dict:
    """List the frame model registry (key -> HF id) and the atlas frames."""
    return {"models": fc.REGISTRY, "frames": fc.FRAMES}


@mcp.tool()
def frame_atlas(model: str) -> dict:
    """Directions x decisions cross-effect matrix + diagonal dominance (held-out)."""
    return fc.atlas(model)


@mcp.tool()
def frame_certify(model: str, carriers: str = "Request:,Rewrite:",
                  folds: int = 5, layer_frac: float = 0.6) -> dict:
    """Pre-registered (frame, framing) pair; out-of-fold pass rate per carrier."""
    return fc.certify(model, carriers, folds, layer_frac)


@mcp.tool()
def frame_explain(model: str) -> dict:
    """Politeness coherence/transfer/snr per layer (representation vs control)."""
    return fc.explain(model)


@mcp.tool()
def frame_site_sweep(model: str, layers: str = "8,10,12,14,16,18,22") -> dict:
    """Negation site/layer sweep: is the direction causal at mean or last token?"""
    return fc.site_sweep(model, layers)


@mcp.tool()
def frame_two_site(model: str, layers: str = "14,16,18,22") -> dict:
    """Two-site negation composition: mean specificity + last-token control + controls."""
    return fc.two_site(model, layers)


@mcp.tool()
def frame_report(model: str, deep: bool = True) -> dict:
    """Map a model end to end and write ATLAS_<model>.md (draft; acceptance-lane)."""
    return fc.report(model, deep)


@mcp.tool()
def frame_discover(model: str, frame: str = "sentiment", layer: int = 14) -> dict:
    """Auto-discover a style frame: run the audited portfolio loop (candidate designs ->
    gate each -> audit vs known verdicts -> propose next). Grammar frames: use atlas."""
    return fc.discover(model, frame, layer)


@mcp.tool()
def frame_surface(model: str) -> dict:
    """Build a control surface: each axis's effect on its own decision + leak (coupling),
    plus certified realizations. Writes SURFACE_<model>.md. Acceptance-lane."""
    return fc.surface(model)


@mcp.tool()
def frame_calibrate(model: str, frames: str = "", alphas: str = "0,0.25,0.5,1,2,4,8") -> dict:
    """Alpha dose-response per axis: linear slope, linear regime, crossover, saturation."""
    return fc.calibrate(model, frames, alphas)


@mcp.tool()
def frame_steer(model: str, frames: str = "", alphas: str = "0.5,1.0") -> dict:
    """Generation steering gate: content vs design direction vs null on free generation;
    per-frame verdict (content_control / design_control / both / none)."""
    return fc.steer(model, frames, alphas)


@mcp.tool()
def frame_wbp(model: str, goal1: str = "formal", goal2: str = "positive", layer: int = 16,
              train: int = 4, samples: int = 6, mus: str = "0.5,1.0,2.0",
              rotations: int = 0) -> dict:
    """WBP slice for the composition wall: residual peel (AR) + held-out selection over
    interaction features (additive / product / product-gain / Hadamard-rotated products) with
    a decoy. `rotations>0` runs the automated basis family. Verdict: wall-broken vs
    genuine-wall."""
    return fc.wbp(model, goal1, goal2, layer, train, samples, mus, rotations)


@mcp.tool()
def frame_wbp_fit(model: str, goal1: str = "formal", goal2: str = "positive", layer: int = 16,
                  peel: int = 4, ergodic: float = 0.10, feature_mode: str = "post") -> dict:
    """Fitted interaction readout P=aF+bS+cF*S on held-out, then peel the residual until AR(2)
    is ergodic (data-sufficiency guarded). feature_mode: pre (clean) or post (under the move).
    Mirrors the Jotnar listing interact3.asm trained with jotnar-fit. Verdict: ergodic /
    structure-remains / no-signal / underpowered."""
    return fc.wbp_fit(model, goal1, goal2, layer, peel, ergodic, feature_mode)


@mcp.tool()
def frame_wbp_grid(model: str, goal1: str = "formal", goal2: str = "positive",
                   layers: str = "0.4,0.5,0.6,0.7", samples: int = 3,
                   position: str = "last") -> dict:
    """Two-axis WBP grid: site (layer) x basis (linear vs product interaction). Per layer:
    held-out R^2, c(L), residual AR(2). position: last/all/content. Verdict: navigable-cell or
    no-signal-across-sites."""
    return fc.wbp_grid(model, goal1, goal2, layers, samples, position)


@mcp.tool()
def frame_wbp_basis(model: str, goal1: str = "formal", goal2: str = "positive", layer: int = 19,
                    ranks: str = "1,2,3", position: str = "last") -> dict:
    """Basis search at one site: low-rank bilinear readout on the post-move state (PCA coords +
    products), rank selected on train, held-out, random-basis decoy, data-sufficiency guard.
    position: last/all/content. Verdict: basis-found / no-basis / underpowered."""
    return fc.wbp_basis(model, goal1, goal2, layer, ranks, position)


@mcp.tool()
def frame_wbp_mgop(model: str, goal1: str = "formal", goal2: str = "positive",
                   models: str = "") -> dict:
    """MGOP gate: multi-projection convergence (sigma/mean; <0.01 bound, >0.05 new-structure ->
    recurse on the divergent projection). Also the §10 real/decoy ratio (>5 likely real, <=2
    numerology). `models` adds a cross-model projection family."""
    return fc.wbp_mgop(model, goal1, goal2, models)


@mcp.tool()
def frame_wall_break(model: str, goal1: str = "formal", goal2: str = "positive",
                     models: str = "qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02",
                     position: str = "last", positions: str = "") -> dict:
    """Full wall-breaking protocol (GOP/MGOP) as one decision surface: runs the MGOP
    multi-projection gate (site, basis, model, position), applies the §9/§10 calibration
    guardrail, and returns status/action (certified-bound→contract, promote-recurse→specialize,
    numerology→reject, underpowered→collect-data, inconclusive→monitor)."""
    return fc.wall_break(model, goal1, goal2, models, position, positions)


@mcp.tool()
def frame_wall_auto(model: str, goal1: str = "formal", goal2: str = "positive",
                    models: str = "qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02",
                    position: str = "last", positions: str = "last,all,content") -> dict:
    """Autonomous wall dossier: runs the full GOP/MGOP protocol and returns the decision, a
    concrete action plan, and a markdown dossier. One call -> a defensible verdict."""
    return fc.wall_auto(model, goal1, goal2, models, position, positions)


@mcp.tool()
def frame_decode_passrate(model: str, goal1: str = "formal", goal2: str = "positive",
                          probes: int = 3, draws: int = 5, best_of: int = 24) -> dict:
    """Decoding-time selection as a pass RATE over draws: does best-of-N satisfy both goals
    reliably or only on favorable draws? Returns overall pass rate + margin spread."""
    return fc.decode_passrate(model, goal1, goal2, probes, draws, best_of)


@mcp.tool()
def frame_decode_constrain(model: str,
                           prompt: str = "Write a short message to a colleague about the budget:\nMessage:",
                           samples: int = 8, max_new: int = 16) -> dict:
    """Hard constrained decoder: force both marker classes mid-sequence; measure coherence (both
    markers, fluency NLL, repetition) vs unconstrained. Verdict: coherent-coexpression or
    forced-degraded (the boundary test)."""
    return fc.decode_constrain(model, prompt, samples, max_new)


@mcp.tool()
def frame_realization(model: str, idea: str = "hello world", samples: int = 5) -> dict:
    """Realization switch: flip the same idea between English and code; gate on realization flip
    + idea persistence. Verdict: realization-controlled / idea-lost / realization-failed."""
    return fc.realization(model, idea, samples)


@mcp.tool()
def frame_length(model: str, samples: int = 5) -> dict:
    """Length control: terse vs expansive direction, measured as generated token length; compared
    to the max_new constraint. Verdict: length-controlled / length-failed."""
    return fc.length_control(model, samples)


@mcp.tool()
def frame_realization_atlas(model: str, idea: str = "hello world", alpha: float = 0.5) -> dict:
    """Realization atlas: per-realization (English/code/SQL/LaTeX/JSON) direction vs English;
    apply +alpha; measure target hit (diagonal), leakage (off-diagonal), idea persistence."""
    return fc.realization_atlas(model, idea, alpha)


@mcp.tool()
def frame_capability_realization(model: str, limit: int = 0) -> dict:
    """Capability vs realization: same exact-answer items under direct / cot / json / latex / code.
    Exact integer grading with extraction failures separated; paired McNemar gate (gap>=0.15,
    p<0.05); direction gate on the direct prompt; decomposition into format-only gain, compute
    gain, and tool (interpreter) gain."""
    return fc.capability_realization(model, limit)


if __name__ == "__main__":
    mcp.run()

