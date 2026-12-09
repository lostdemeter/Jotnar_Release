#!/usr/bin/env python3
"""Render the wall-breaking protocol as a map (PNG dashboard + peel-scan GIF).

Reads the artifacts (grid / basis / mgop / wallbreak) and draws:
  A projection-family convergence (sigma/mean vs the 0.01 bound / 0.05 new-structure bars)
  B residual structure by site (peel) across layers, three models
  C model-profile correlation heatmap (MGOP §5)
  D token-position family at L19
  E §10 real/decoy calibration (numerology <= 2, real > 5)
  F the decision
and a GIF that scans the peel across layers.

    python llm/tools/frame_wall_map.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.animation as anim

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
C = REPO / "demos/geometric-downcast/content"
BG, PANEL, FG = "#0d1117", "#161b22", "#c9d1d9"
GREEN, AMBER, RED, BLUE, PURPLE, DIM = "#3fb950", "#d29922", "#f85149", "#58a6ff", "#bc8cff", "#6e7681"


def load(d, name):
    p = d / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    grid = C / "wbp-grid"
    mg = load(C / "wbp-mgop", "mgop_mistral-7b-v02_formal_positive.json")
    wb = load(REPO / "target/wall-break", "wallbreak_mistral-7b-v02_formal_positive_last.json")
    mist = load(grid, "wbpgrid_mistral-7b-v02_formal_positive.json")
    q15 = load(grid, "wbpgrid_qwen25-1.5b-instruct_formal_positive.json")
    q7 = load(grid, "wbpgrid_qwen25-7b-instruct_formal_positive.json")
    pall = load(grid, "wbpgrid_mistral-7b-v02_formal_positive_all.json")
    pcon = load(grid, "wbpgrid_mistral-7b-v02_formal_positive_content.json")

    def prof(g, n):
        return [int(k) / n for k in g["layers"]], [g["layers"][k]["ar2"] or 0 for k in g["layers"]]

    stages = (wb or mg)["stages"]
    fam = {"site": stages.get("site", {}).get("ratio"),
           "basis": stages.get("basis", {}).get("ratio"),
           "models": stages.get("models", {}).get("ratio"),
           "position": stages.get("position", {}).get("ratio")}
    calib = (wb or mg).get("calibration_ratio", {}) or {}
    corr = (wb or mg).get("model_profile_corr", {}) or {}
    ctx = {"model": "Mistral-7B", "pair": "formal + positive", "status": (wb or mg)["status"],
           "action": (wb or mg)["action"], "cred": (wb or mg)["basis_credibility"]}

    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "text.color": FG,
                         "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                         "axes.edgecolor": DIM, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"WALL DOSSIER  —  {ctx['model']}  ·  {ctx['pair']}", fontsize=20, color=FG, y=0.98)
    fig.text(0.5, 0.935, "GOP/MGOP: is the wall a basis problem, a bound, or numerology?",
             ha="center", fontsize=11, color=DIM)

    # A — projection families
    a = ax[0, 0]
    names = list(fam); vals = [fam[k] if fam[k] is not None else np.nan for k in names]
    cols = [GREEN if v < 0.01 else (AMBER if v <= 0.05 else RED) for v in vals]
    a.barh(names, vals, color=cols, alpha=0.85, height=0.55)
    a.axvline(0.01, color=GREEN, ls="--", lw=1.2); a.axvline(0.05, color=AMBER, ls="--", lw=1.2)
    a.set_xscale("log"); a.set_xlim(5e-3, 2)
    for i, v in enumerate(vals):
        a.text(v * 1.08, i, f"{v:.3f}", va="center", fontsize=10, color=FG)
    a.text(0.98, 0.96, "green = bound (<0.01)\namber = new structure (>0.05)",
           transform=a.transAxes, ha="right", va="top", fontsize=8, color=DIM,
           bbox=dict(boxstyle="round,pad=0.3", fc=PANEL, ec=DIM, lw=0.6))
    a.set_title("A · projection convergence  σ/μ", fontsize=13, color=BLUE, loc="left")
    a.set_xlabel("σ/μ (log)")

    # B — peel by site
    a = ax[0, 1]
    for g, n, lab, col in ((mist, 32, "Mistral-7B", PURPLE), (q15, 28, "Qwen-1.5B", BLUE),
                           (q7, 28, "Qwen-7B", DIM)):
        x, y = prof(g, n); a.plot(x, y, "-o", color=col, lw=2, ms=6, label=lab, alpha=0.9)
    x, y = prof(mist, 32); i = int(np.argmax(y))
    a.scatter([x[i]], [y[i]], s=220, facecolor="none", edgecolor=AMBER, lw=2.5, zorder=5)
    a.text(x[i], y[i] + 0.03, f"L{int(x[i]*32)}  AR(2)={y[i]:.2f}", ha="center", color=AMBER, fontsize=10)
    a.axhline(0.1, color=DIM, ls=":", lw=1)
    a.set_title("B · residual structure by site (peel)", fontsize=13, color=BLUE, loc="left")
    a.set_xlabel("layer fraction"); a.set_ylabel("residual AR(2)"); a.legend(frameon=False, fontsize=9)
    a.set_ylim(-0.02, 0.6)

    # C — correlation heatmap
    a = ax[0, 2]
    order = ["qwen25-1.5b-instruct", "qwen25-7b-instruct", "mistral-7b-v02"]
    labels = ["Qwen1.5B", "Qwen7B", "Mistral"]
    M = np.eye(3)
    idx = {k: i for i, k in enumerate(order)}
    for k, v in corr.items():
        a1, a2 = k.split("|"); i, j = idx[a1], idx[a2]; M[i, j] = M[j, i] = v
    im = a.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    a.set_xticks(range(3)); a.set_xticklabels(labels); a.set_yticks(range(3)); a.set_yticklabels(labels)
    for i in range(3):
        for j in range(3):
            a.text(j, i, f"{M[i,j]:+.2f}", ha="center", va="center",
                   color="white" if abs(M[i, j]) > 0.4 else "#222", fontsize=10)
    a.set_title("C · model-profile correlation (MGOP §5)", fontsize=13, color=BLUE, loc="left")

    # D — position family
    a = ax[1, 0]
    pos = {"last": mist, "all": pall, "content": pcon}
    pv = [max(v["ar2"] or 0 for v in pos[k]["layers"].values()) for k in pos]
    a.bar(list(pos), pv, color=[PURPLE, BLUE, AMBER], alpha=0.85, width=0.55)
    for i, v in enumerate(pv):
        a.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    a.set_ylim(0, 0.6)
    a.set_title("D · token-position family at L19", fontsize=13, color=BLUE, loc="left")
    a.set_ylabel("max residual AR(2)")
    a.text(0.5, 0.05, f"σ/μ = {fam['position']:.3f}", transform=a.transAxes, ha="center",
           color=AMBER, fontsize=11)

    # E — §10 calibration
    a = ax[1, 1]
    ks = list(calib); vv = [calib[k] for k in ks]
    a.bar(ks, vv, color=RED, alpha=0.85, width=0.5)
    a.axhline(2, color=AMBER, ls="--", lw=1.2); a.axhline(5, color=GREEN, ls="--", lw=1.2)
    for i, v in enumerate(vv):
        a.text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=11)
    a.set_ylim(0, 5.6)
    a.text(1.4, 2.1, "numerology ≤2", color=AMBER, fontsize=8, ha="right")
    a.text(1.4, 5.1, "real >5", color=GREEN, fontsize=8, ha="right")
    a.set_title("E · §10 calibration  real/decoy", fontsize=13, color=BLUE, loc="left")
    a.set_ylabel("ratio")

    # F — decision
    a = ax[1, 2]; a.axis("off")
    a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.text(0.5, 0.86, "F · DECISION", ha="center", fontsize=13, color=BLUE)
    box = FancyBboxPatch((0.08, 0.42), 0.84, 0.30, boxstyle="round,pad=0.02",
                         fc="#1f2630", ec=AMBER, lw=2)
    a.add_patch(box)
    a.text(0.5, 0.62, ctx["status"].replace("-", " ").upper(), ha="center", fontsize=17, color=AMBER)
    a.text(0.5, 0.50, ctx["action"][:44], ha="center", fontsize=9, color=FG)
    a.text(0.5, 0.30, "structure: real, localized at L19 (position-invariant)", ha="center",
           fontsize=9, color=GREEN)
    a.text(0.5, 0.22, "basis: numerology (§10 ≤2) → try another term", ha="center", fontsize=9, color=RED)
    a.text(0.5, 0.14, "next: a different marker pair (not the same view)", ha="center",
           fontsize=9, color=BLUE)

    fig.tight_layout(rect=[0, 0, 1, 0.925])
    out = REPO / "target/wall-map"; out.mkdir(parents=True, exist_ok=True)
    png = out / "wall_map.png"
    fig.savefig(png, facecolor=BG, dpi=130)
    print("wrote", png)

    # GIF — scan the peel
    fig2, ax2 = plt.subplots(figsize=(10, 5.2))
    fig2.patch.set_facecolor(BG); ax2.set_facecolor(PANEL)
    x, y = prof(mist, 32)
    frames = 24
    def upd(f):
        ax2.clear(); ax2.set_facecolor(PANEL)
        frac = f / (frames - 1)
        cutoff = frac
        xs = [xi for xi in x if xi <= cutoff + 0.01]
        ys = [yi for xi, yi in zip(x, y) if xi <= cutoff + 0.01]
        ax2.plot(x, y, "-", color=PURPLE, lw=1.5, alpha=0.25)
        if xs:
            ax2.plot(xs, ys, "-o", color=PURPLE, lw=2.5, ms=7)
        ax2.axvline(cutoff, color=AMBER, lw=1.5, alpha=0.8)
        ax2.axhline(0.1, color=DIM, ls=":", lw=1)
        ax2.set_xlim(0.35, 0.75); ax2.set_ylim(-0.02, 0.6)
        ax2.set_xlabel("layer fraction"); ax2.set_ylabel("residual AR(2)")
        ax2.set_title(f"Mistral-7B · peel scan  (fraction {cutoff:.2f})", color=FG)
        for xi, yi in zip(x, y):
            if abs(xi - cutoff) < 0.03:
                ax2.annotate(f"AR(2)={yi:.2f}", (xi, yi), textcoords="offset points",
                             xytext=(6, 8), color=AMBER, fontsize=10)
    an = anim.FuncAnimation(fig2, upd, frames=frames, interval=160)
    gif = REPO / "target/wall-map" / "wall_peel.gif"
    an.save(gif, writer=anim.PillowWriter(fps=8))
    print("wrote", gif)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
