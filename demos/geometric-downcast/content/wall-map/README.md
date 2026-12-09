# Wall map — the protocol, visualized

`llm/tools/frame_wall_map.py`. Reads the artifacts and renders:

- **`wall_map.png`** — the dossier dashboard (panels A–F).
- **`wall_peel.gif`** — a "peel scan": a moving line across the layers that draws the residual
  AR(2) profile (Mistral), showing structure peaking at L19 and dissolving by L22.

## Panels
- **A · projection convergence** — σ/μ per family vs the `0.01` bound (green) and `0.05`
  new-structure (amber) lines. All families are new-structure; **position is tightest (0.114)**.
- **B · residual structure by site (peel)** — AR(2) vs layer fraction for Mistral / Qwen-1.5B /
  Qwen-7B. **Mistral peaks at L19 (0.50)**; the Qwen models are near-ergodic except a late bump
  (Qwen-1.5B L20 0.30).
- **C · model-profile correlation (MGOP §5)** — Qwen1.5B|Qwen7B **+0.73** (same view);
  Qwen|Mistral **−0.57/−0.51** (independent witnesses).
- **D · token-position family at L19** — `last 0.498 / all 0.389 / content 0.504`; the structure
  is **position-invariant** (σ/μ 0.114).
- **E · §10 calibration** — real/decoy ratios 0.97, 0.61 → **numerology** (≤2).
- **F · decision** — `promote recurse` → `specialize:Mistral` (basis numerology → try another
  term; next independent view = a different marker pair).

## Reading
The residual structure is **real and localized at L19, position-invariant**, but **no
linear/bilinear term captures it** (the basis is numerology-grade), and the views that agree
(Qwen family) are **correlated** — so the protocol refuses to certify a bound and says: recurse
with a different marker pair.

## Re-run
```
python llm/tools/frame_wall_map.py
```
