# MGOP gate — the missing step, and it overturns "genuine-wall"

`llm/tools/frame_wbp_mgop.py`; MCP `frame_wbp_mgop`; Mistral-7B-v0.2. Artifact:
`mgop_mistral-7b-v02_formal_positive.json`.

## Where this comes from
The original protocol in `BACKUP_misc` is **GOP / MGOP — the Gushurst Optimization Protocol /
Multifold Gushurst Optimization Protocol**. Its decisive rule, which the reduced WBP we had been
using dropped:

> A wall is never "genuine" from **one** 1-D ergodic residual — that verdict is only "genuine
> **for this projection**." After three failed chaos injections you **promote to MGOP** and
> certify only when ≥2 independent projections **converge**:
> `convergence_ratio = σ/μ < 0.01` ⇒ holographic bound; `> 0.05` ⇒ **new structure**, recurse on
> the most divergent projection.

Plus §10, "the single most important step": `ratio = hits / median(decoy hits)`; `>5` likely
real, `≤2` **numerology**.

## Applied to our composition wall

**Site gate** — projection score = residual structure AR(2) at each layer:

| L13 | L16 | L19 | L22 |
|---:|---:|---:|---:|
| 0.079 | 0.147 | **0.498** | 0.005 |

`convergence_ratio = 1.035` (≫ 0.05) → **new-structure, recurse@L19**.

**Basis gate at L19** — projection score = |held-out R²| by rank (1,2):

`0.223, 0.147 → convergence_ratio = 0.206` (≫ 0.05) → **new-structure**.

**§10 calibration** — real/decoy |R²|: `rank1 0.97`, `rank2 0.61` → both **≤ 2 = numerology**
(our earlier "real beats decoy" is below the source's `>5` bar).

**OVERALL: `promote-recurse`** — not `genuine-wall`.

## Cross-model projections (are the models independent witnesses?)

Per-model max residual AR(2) (each model's most structured site):

| model | max AR(2) | site |
|---|---:|---|
| Qwen2.5-1.5B | 0.296 | L20 (0.7n) |
| Qwen2.5-7B | 0.100 | L20 (0.7n) |
| Mistral-7B | 0.498 | L19 (0.6n) |

`convergence_ratio = 0.545` (≫ 0.05) → **new-structure, recurse@Mistral**.

**Profile correlation** (layer-response vectors): Qwen1.5B|Qwen7B **+0.73** (same family),
Qwen|Mistral **−0.51 / −0.57** (anti-correlated) → **mixed**. Mistral is the independent
witness; the Qwen family shares a profile.

**OVERALL: `promote-recurse`** — the structure is **family/model-specific**, not a universal
bound; MGOP says recurse on the divergent (Mistral) projection with more independent views
(token positions, markers) before certifying.

## Position family (token position as an independent witness)

Max residual AR(2) per token position at L19 (Mistral): `last 0.498`, `all 0.389`,
`content 0.504` → `σ/μ = 0.114` → **new-structure** (divergent: content), but this is the
**tightest** family yet. The structure at L19 is **nearly position-invariant**; the fit is still
no-signal at every position (R² < 0). So the wall is a property of the **site**, not the token
position.

## The reading

- Our earlier conclusion ("no-basis / genuine-wall") was a **single-projection verdict**. Under
  the full GOP/MGOP protocol it is **`promote-recurse`**: the site projections disagree (the
  structure is localized at **L19**), the basis projections at L19 also disagree, and the
  real/decoy ratio is numerology-grade.
- So the wall is **not certified**. MGOP says: **run more independent projections** — other
  **models**, **token positions**, **markers** — and only if they converge (σ/μ < 0.01) call it
  a bound; otherwise recurse on whichever one diverges.

This is exactly the step you felt was missing: *the protocol does not let a single ergodic
verdict end the search.*

## Next
Run MGOP across independent projections (Qwen-1.5B/7B, Mistral × last/all/content token ×
formality+sentiment / other marker pairs). Convergence ⇒ certified bound; a divergent projection
⇒ the next search site.

## Re-run
```
python llm/tools/frame_wbp_mgop.py --model mistral-7b-v02
```
