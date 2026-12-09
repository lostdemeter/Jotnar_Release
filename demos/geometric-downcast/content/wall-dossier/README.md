# Wall dossier — the full protocol as one call

`llm/tools/frame_wall_auto.py`; MCP `frame_wall_auto`. Artifacts:
`WALL_DOSSIER_<model>_<goal1>_<goal2>_<position>.md` + `walldossier_*.json`.

The capstone: one call runs the **GOP/MGOP protocol** end-to-end and returns a defensible
decision with an action plan. It wraps `frame_wall_break` (site × basis × model × position
families + §9/§10) and renders the evidence as a dossier.

## Example — Mistral, `formal + positive`

| family | σ/μ | verdict | divergent |
|---|---:|---|---|
| site | 1.035 | new-structure | L19 |
| basis | 0.206 | new-structure | rank1 |
| models | 0.545 | new-structure | Mistral |
| position | 0.114 | new-structure | content |

- **Correlation**: Qwen1.5B|Qwen7B **+0.73** (same view); Qwen|Mistral **−0.51/−0.57**
  (independent) → Mistral is the independent witness.
- **§10 real/decoy**: 0.97 / 0.61 → **numerology** (≤2).
- **Decision**: `promote-recurse` → `specialize:Mistral` (reject numerology basis; try another
  term).
- **Action plan**: the current basis is numerology → try a nonlinear / post-move term; Mistral is
  already the divergent witness → the next *independent* view must be a **different marker
  pair**, not another layer/position/model of the same view.

This is the honest product: the tool says *what we know, what failed, and what to do next* —
and refuses to certify a bound from correlated views or a numerology-grade basis.

## Re-run / call it from an MCP client

```
frame_wall_auto(model="mistral-7b-v02", goal1="formal", goal2="positive",
                models="qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02",
                positions="last,all,content")
```
