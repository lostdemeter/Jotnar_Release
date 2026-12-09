# Control surface — populated (Qwen2.5-1.5B/7B, Mistral-7B-v0.2)

`llm/mcp/frame_core.surface()` / `run_surface.py` / MCP `frame_surface`; the atlas layer
(0.6n). Artifacts: `surface_<model>.json`, `SURFACE_<model>.md`.

A **control surface** per model: for each axis, its **effect on its own decision**
(authority, per-unit ×1e3) and its **leak** into other decisions (coupling, relative to
its own effect). Certified realizations (discovered politeness designs) are attached.

## Axes (authority | strongest coupling)

| axis | Qwen-1.5B | Qwen-7B | Mistral-7B |
|---|---|---|---|
| negation | 102.8 (→ sentiment 0.95) | 71.8 (→ sentiment 0.61) | 419 (→ sentiment 0.49) |
| certainty | 138.4 (→ sentiment 0.18) | 56.7 (→ sentiment 0.31) | 483 (→ negation 0.17) |
| tense | 99.2 (→ negation 0.22) | 5.3 (→ negation 6.47)* | 517 (→ negation 0.24) |
| number | 8.9 (weak) | 7.2 (weak) | 112.5 (weak) |
| sentiment | 102.1 (→ negation 0.46) | 65.9 (→ negation 0.54) | 521 (→ negation 0.74) |
| formality | 26.3 (→ sentiment 0.68) | 20.4 | 161.8 (→ tense 0.74) |
| politeness | modal 1.00 / please_listen 1.00 | same | same |

\* A **weak** axis has a small `effect_own`, so its `leak` ratio is noise-dominated — do
not trust it. Strong axes: negation, certainty, tense, sentiment. Weak: number,
formality, and tense on Qwen-7B.

## What the surface says

- **Four strong, usable knobs** — negation, certainty, tense (except Qwen-7B), sentiment
  — with large effects (50–520) on their own decisions and clear diagonal dominance.
- **One dominant coupling: negation ↔ sentiment** (0.46–0.95). These two share the
  positivity/affirmation axis and must not be dialed independently without re-gating.
- **Weak/noisy knobs**: number, formality — small effects, unreliable leak.
- **Politeness has certified realizations** (`modal`, `please_listen`) at 1.00 OOF on all
  three models — the realization is the knob, and it works even on Mistral.
- **Mistral's effects are ~4–5× larger** per unit — a different scale, same coupling
  *structure* (negation↔sentiment, formality↔tense).

## Honest limits

- Acceptance-lane; per-unit effects are linearized, one layer (0.6n), one decision per axis.
- Coupling is measured as `M[f][g]/M[f][f]`; for weak axes it is noise — flagged.
- A "surface" is not a guarantee: composition of coupled knobs is re-gated, never
  inherited (6bf/6bj discipline).
- Generation-level steering (text) is still the open gap; this surface steers decisions.

## Re-run

```
~/jotnar-venv/bin/python llm/mcp/run_surface.py --model qwen25-1.5b-instruct
~/jotnar-venv/bin/python llm/mcp/run_surface.py --model qwen25-7b-instruct
~/jotnar-venv/bin/python llm/mcp/run_surface.py --model mistral-7b-v02
```
