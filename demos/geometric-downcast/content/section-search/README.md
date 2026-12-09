# Behavioral section search + cone geometry

`llm/tools/section_search.py`, Qwen2.5-Coder-1.5B-Instruct layer 14.

Reverse is a canonical section of the fiber of `F: prose → code`. The fiber is
large (effective rank 35 of 1536). This searches the fiber behaviorally and maps
its prose sub-cone.

## Section search (16 held-out tasks)

Free-generation prose rate and success (≥1 prose sample):

| section | prose rate | success (≥1) | fiber residual |
|---|---:|---:|---:|
| canonical (min-norm) | 0.000 | 0.000 | **2.63** |
| **data (real prose variants)** | **0.275** | **0.688** | 9.47 |
| null-space samples | 0.039 | 0.125 | 10.62 |
| random fiber samples | 0.031 | 0.125 | 10.52 |

Two things to read together:

- The **canonical section is the most faithful to the fiber** (residual 2.63) but
  **0% behavioral**.
- The **data points are behavioral** (27.5% prose, 68.8% success) but *less*
  faithful to the linear fiber (residual 9.47). There is a **fidelity/behavior
  trade-off**: the exactly-in-fiber point is not on the model's prose manifold.
- Null-space and random fiber points are neither: the cone is large, but its
  generic points are not behavioral. The behavioral section is a **small
  data-manifold region inside the cone**.

## Cone geometry: the prose sub-cone has a specific axis

Inject `p_hat + scale · cone_radius · u` for the top within-task prose PCA
directions and random directions:

| direction | scale 0.5 | 1.0 | 2.0 |
|---|---:|---:|---:|
| pc1 (dominant within-task) | 0.00 | 0.00 | 0.00 |
| pc2 | 0.00 | 0.17 | 0.42 |
| pc3 | 0.00 | 0.00 | 0.00 |
| **pc4** | 0.08 | 0.25 | **0.83** |
| random | 0.00 | 0.08 | — |

The prose sub-cone is **not the dominant variation (pc1)**; it is a specific
direction (**pc4** reaches 83% prose at scale 2), with pc2 secondary. So the fiber
has internal structure: some directions are prose-like, most are not.

## What this says

- The reverse is a **canonical section**, but the right section is a
  **data-manifold point inside the fiber**, not the min-norm point. The min-norm
  section trades behavior for fiber fidelity.
- The prose cone is a **sub-cone**: a specific axis (pc4), not the top variance.
- "Sample the fiber and pick a prose one" works at 68.8% with 5 real prose
  variants; generic fiber samples do not.

## Honest limits

- 16 held-out tasks; 5 hand-written prose framings; coarse code heuristic.
- The cone-PCA directions are within-task framing variations, not a clean "prose
  content" basis.
- The scale for pc4 is large (2× cone radius); the effect is directional but
  threshold-like.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/section_search.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out target/section-search
```
