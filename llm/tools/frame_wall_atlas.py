#!/usr/bin/env python3
"""Wall atlas: model x token-position, colored by residual structure at the best layer.

Reads the WBP grid artifacts and renders a heatmap so we can see whether the composition wall
is **universal** (structure in every model) or **family-specific** (one model carries it).

    python llm/tools/frame_wall_atlas.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GRID = REPO / "demos/geometric-downcast/content/wbp-grid"
BG, PANEL, FG, DIM = "#0d1117", "#161b22", "#c9d1d9", "#6e7681"

MODELS = [("mistral-7b-v02", "Mistral-7B"), ("qwen25-1.5b-instruct", "Qwen-1.5B"),
          ("qwen25-7b-instruct", "Qwen-7B")]
POS = ["last", "all", "content"]


def load(model, pos):
    names = [f"wbpgrid_{model}_formal_positive_{pos}.json"]
    if pos == "last":
        names.append(f"wbpgrid_{model}_formal_positive.json")  # canonical default
    for name in names:
        p = GRID / name
        if p.exists():
            return json.loads(p.read_text())
    return None


def main() -> int:
    data = np.full((len(MODELS), len(POS)), np.nan)
    bestL = [["" for _ in POS] for _ in MODELS]
    for i, (mk, _) in enumerate(MODELS):
        for j, pos in enumerate(POS):
            d = load(mk, pos)
            if not d or not d.get("layers"):
                continue
            items = [(k, v.get("ar2")) for k, v in d["layers"].items() if v.get("ar2") is not None]
            if not items:
                continue
            k, v = max(items, key=lambda kv: kv[1])
            data[i, j] = v
            bestL[i][j] = f"L{k}"

    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": PANEL, "text.color": FG,
                         "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                         "axes.edgecolor": DIM, "font.family": "DejaVu Sans"})
    fig, (ax, axb, axc) = plt.subplots(1, 3, figsize=(19, 6),
                                      gridspec_kw={"width_ratios": [2.4, 1, 1]})
    fig.suptitle("WALL ATLAS  —  formality + sentiment", fontsize=20, color=FG, y=0.98)
    fig.text(0.5, 0.925, "residual structure AR(2) at each model's best layer  ·  higher = more structured",
             ha="center", fontsize=10, color=DIM)

    cmap = plt.colormaps["inferno"].copy()
    cmap.set_bad("#2a2f37")
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=0, vmax=0.52, aspect="auto")
    ax.set_xticks(range(len(POS))); ax.set_xticklabels(POS)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels([m[1] for m in MODELS])
    for i in range(len(MODELS)):
        for j in range(len(POS)):
            v = data[i, j]
            if np.isnan(v):
                ax.text(j, i, "not run", ha="center", va="center", color=DIM, fontsize=10)
            else:
                ax.text(j, i, f"{v:.2f}\n{bestL[i][j]}", ha="center", va="center",
                        color="white" if v < 0.42 else "#1a1a1a", fontsize=12, weight="bold")
    ax.set_title("A · model × token position", fontsize=13, color="#58a6ff", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("max residual AR(2)", color=FG)

    # B — per-model aggregate (across positions): family-specific vs universal
    means = np.nanmean(data, axis=1)
    cols = ["#bc8cff", "#58a6ff", "#6e7681"]
    axb.barh([m[1] for m in MODELS], means, color=cols, alpha=0.9, height=0.55)
    for i, v in enumerate(means):
        if not np.isnan(v):
            axb.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=11)
    axb.set_xlim(0, max(0.55, np.nanmax(means) * 1.3 if not np.isnan(means).all() else 0.55))
    axb.set_title("B · family aggregation", fontsize=13, color="#58a6ff", loc="left")
    axb.set_xlabel("mean max AR(2) across positions")
    axb.axvline(0.1, color=DIM, ls=":", lw=1)

    # C — position aggregation across models
    means_pos = np.nanmean(data, axis=0)
    axc.bar(POS, means_pos, color=["#bc8cff", "#58a6ff", "#d29922"], alpha=0.9, width=0.55)
    for j, v in enumerate(means_pos):
        if not np.isnan(v):
            axc.text(j, v + 0.01, f"{v:.3f}", ha="center", fontsize=11)
    axc.set_ylim(0, 0.55)
    axc.set_title("C · position aggregation", fontsize=13, color="#58a6ff", loc="left")
    axc.set_ylabel("mean max AR(2) across models")
    axc.text(0.5, 0.97, "content span reveals structure\nhidden at the last token",
             transform=axc.transAxes, ha="center", va="top", color="#d29922", fontsize=9)

    strong = np.nanmax(data) if not np.isnan(data).all() else 0
    spread = np.nanmax(means) - np.nanmin(means) if not np.isnan(means).all() else 0
    pos_spread = np.nanmax(means_pos) - np.nanmin(means_pos) if not np.isnan(means_pos).all() else 0
    if spread > 0.2:
        verdict = "family-specific: one model carries the structure"
    elif strong > 0.2:
        verdict = "universal: structure in every model"
    else:
        verdict = "no structure"
    fig.text(0.5, 0.02,
             f"reading: {verdict}   ·   max {strong:.2f}   ·   model spread {spread:.2f}   ·   "
             f"position effect {pos_spread:.2f} (content {means_pos[-1]:.2f} vs last {means_pos[0]:.2f})",
             ha="center", fontsize=11, color="#d29922")

    fig.tight_layout(rect=[0, 0.04, 1, 0.91])
    out = REPO / "target/wall-atlas"; out.mkdir(parents=True, exist_ok=True)
    png = out / "wall_atlas.png"
    fig.savefig(png, facecolor=BG, dpi=140)
    print("wrote", png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
