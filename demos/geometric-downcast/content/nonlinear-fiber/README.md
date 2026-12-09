# Nonlinear fiber — a better fit does not make the min-norm section behavioral

`llm/tools/nonlinear_fiber.py`, Qwen2.5-Coder-1.5B-Instruct layer 14.

Fit a small MLP `F: prose decision-state → code decision-state` (d→256→d, 500
steps) and compare with the linear `F`.

| metric | linear | MLP |
|---|---:|---:|
| held-out reconstruction MSE | 99.5 | **74.4** |
| median sensitivity (‖J u‖ over random u) | 1.62 | **1.02** |
| null-direction fraction (< 0.25 × median) | 0.00 | 0.00 |
| nonlinear min-norm section: prose rate | 0.00 (linear) | **0.00** |

The MLP fits better and is **more contractive** (lower sensitivity), so the local
forward map is smoother. But the **min-norm section is still 0% prose**: a better
nonlinear decoder does **not** turn the canonical section behavioral.

## What this says

The "canonical section is not behavioral" result is **not a linearity artifact**.
Whether the map is linear or a better-fitting nonlinear MLP, the min-norm preimage
generates code. The behavioral section must be chosen on the **data manifold** (a
real prose point, or the prose sub-cone direction from the section search), not by
fitting a better inverse.

This reinforces the fiber picture: the forward map is a quotient; the fiber is a
cone; the reverse is a section; and the section is a **modeling choice**, not the
pseudoinverse.

## Honest limits

- Small MLP on ~600 pairs; one model/layer; 8 held-out tasks for the nonlinear
  section; coarse code heuristic.
- The sensitivity threshold (0.25 × median) found no near-null directions; the
  contraction is a shift, not a sharp null space.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/nonlinear_fiber.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out target/nonlinear-fiber
```
