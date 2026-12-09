# Wall dossier — mistral-7b-v02

`formal + positive`  ·  generated 2026-12-09

## Triage

- **multi-projection residual (MGOP)**

## Projection families

| family | σ/μ | verdict | divergent |
|---|---:|---|---|
| site | +1.035 | new-structure | 19 |
| basis | +0.206 | new-structure | rank1 |
| models | +0.545 | new-structure | mistral-7b-v02 |
| position | +0.114 | new-structure | content |

## Projection correlation (MGOP §5)

| pair | corr |
|---|---:|
| qwen25-1.5b-instruct|qwen25-7b-instruct | +0.73 |
| qwen25-1.5b-instruct|mistral-7b-v02 | -0.57 |
| qwen25-7b-instruct|mistral-7b-v02 | -0.51 |

High correlation → same view (don't certify from it). Low/negative → independent witnesses.

## §10 calibration (real / decoy)

| basis | ratio |
|---|---:|
| rank1 | +0.97 |
| rank2 | +0.61 |

→ **numerology** (`>5` likely real, `≤2` numerology)

## Decision

- **status:** `promote-recurse`
- **action:** `specialize:mistral-7b-v02 (reject numerology basis; try another term)`

## Action plan

1. The current basis is **numerology** (§10 ≤2). Try a different term at the divergent site: a nonlinear readout (`frame_wbp_basis`, MLP) or a post-move marker-margin feature (`frame_wbp_fit --feature-mode post`).
2. **mistral-7b-v02** is the divergent witness; the next independent view must be a **different marker pair** (not another layer/position/model of the same view) — correlated views cannot certify.
3. Re-run `frame_wall_break` after each new witness; stop only at `certified-bound` or an exhausted portfolio.