# Two-site composition — well-formed, gate discriminative, 0.07 short

`llm/tools/two_site_compose.py`, Qwen2.5-1.5B-Instruct.

Negation has its specific part and its causal part at different sites. This
certifies the **pair**: `v_spec` (mean) for transfer/content/specificity,
`v_ctrl` (last token) for causal/null. Cross controls (wrong specification,
wrong control) must fail.

## Result (grid over L14/16/18/22 for each site)

Every layer pair gives the same specificity and causal, because the mean
specificity is layer-stable:

| metric | correct pair | bar |
|---|---:|---:|
| transfer | 1.00 | ≥0.90 |
| content | 0.99 | ≥0.90 |
| **orth cross** | **0.67** | ≤0.60 |
| causal | **1.00** | ≥0.90 |
| null shift | −0.08 | — |
| verdict | **fail** | |

So the composed object is **well-formed** (transfer/content/causal all pass) but
the specific part is **0.67, just above the 0.60 bar**. No layer improves it.

## Controls: the gate is not permissive

| pair | orth cross | causal | verdict |
|---|---:|---:|---|
| correct (negation mean + negation last) | 0.67 | 1.00 | fail (0.67) |
| **wrong spec** (certainty direction on negation pairs) | **1.00** | 1.00 | fail |
| **wrong control** (certainty direction on negation prompts) | 0.67 | **0.50** | fail |

The gate refuses the wrong-spec and wrong-control pairs. It is **discriminative**;
it does not accept a mismatched composition.

## The reading

- The **two-site object is the right structure**: specificity and control live at
  different sites, and the gate can evaluate them separately.
- The gate is **honest**: it refuses the correct pair at 0.67 rather than moving
  the bar.
- **Negation remains refused by a narrow, quantified margin** (0.67 vs 0.60), not
  by a site separation anymore. The refusal is now precise: the control part is
  solved (1.00), the specific part is 0.07 short.

## What would certify it

- A better specific part (a different reference, a different layer/representation,
  or a two-direction specific subspace) that brings orth cross to ≤0.60.
- Or an **independently justified** 0.7 threshold (not a fitted one).

The composition doesn't magically pass — it makes the refusal quantitative, which
is the honest outcome.

## Honest limits

- One model; matched negation pairs; the specificity reference is the other
  syntactic frames at the same site.
- The specificity is layer-stable at 0.67; a two-direction subspace might lower it.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/two_site_compose.py --out target/two-site
```
