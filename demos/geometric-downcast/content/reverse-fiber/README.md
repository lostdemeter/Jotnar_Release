# Reverse bridge as a canonical section of a fiber

`llm/tools/reverse_bridge_fiber.py`, Qwen2.5-Coder-1.5B-Instruct layer 14.

Forward is a path: the decision-site direction +v turns a prose prompt into code.
The reverse is **not** the inverse: many prose explanations map to the same code,
so the preimage is a fiber — a **cone of possibilities**. A single direction
(−v) is one member of a section, not the inverse. This tests the fiber structure
and the canonical section.

## The fiber is large

Fit `F: prose decision-state → code decision-state` on train tasks (5 prose
framings per task), then measure on held-out tasks:

| metric | value |
|---|---:|
| effective rank of F @90% energy | **35** / 1536 |
| effective rank of F @95% energy | **53** / 1536 |
| within-task / between-task spread (code) | 1.12 |
| within-task / between-task spread (prose) | 2.27 |
| canonical-section distance to cone center | 5.88 |
| cone radius | 11.81 |

The forward map is **low-rank (~35–53 effective dimensions)**, so its kernel is
huge: the preimage of a code is a high-dimensional cone, not a point. The
canonical section (min-norm preimage) lies *inside* the cone geometrically (5.88 <
11.81).

## The reverse: canonical section is not behavioral; a fiber point is

Free-generation prose rate (`1 − code rate`) from a code-request prompt:

| condition | prose rate |
|---|---:|
| baseline | 0.00 |
| −v (the forward direction, reversed) | **0.00** |
| **canonical section** (min-norm preimage) | **0.00** |
| **random point in the fiber** (a prose variant state) | **0.375** |
| random direction | 0.00 |

So:

- The single reverse direction **fails** — forward is a path, but its negative is
  not the inverse.
- The **canonical section** (min-norm) also fails behaviorally, even though it is
  geometrically inside the fiber. It is a *mathematical* section, not a
  *behavioral* one.
- A **random data point in the fiber** (an actual prose decision-state for the
  same task) produces prose **37.5%** of the time. The fiber contains valid prose
  preimages; you have to sample the cone, not take the min-norm point.

## What this says

> Forward navigation is a path; the reverse is a **cone** of valid preimages. A
> reverse is a **canonical section of the fiber** — but the canonical section has
> to be chosen on the model's prose manifold, not by minimum norm. The min-norm
> section is inside the cone and still generates code.

This is exactly the fiber/conical picture: the forward map quotients (low-rank,
~35–53 dims), the backward fiber is a cone, and choosing a section is a modeling
choice. The best section here is a **behavioral** one (a real fiber point), not
the pseudoinverse.

## Honest limits

- One model/layer; 5 hand-written prose framings; 16 held-out tasks for
  generation; prose heuristic is coarse.
- The forward map F is linear; a nonlinear map could have a different fiber.
- `random_prose` at 37.5% is modest; the fiber is wide and generation is not
  deterministic under injection.
- Measurement, not a certificate.

## Next

- **Behavioral section search**: among sampled fiber points, pick the one whose
  generation is prose (a search over the cone), and measure the success rate.
- **Nonlinear fiber**: fit a decoder (not a linear F) and compare the section.
- **Cone geometry**: map the fiber's principal directions and see whether the
  prose cone has an internal structure (which fiber directions are "prose-like").
