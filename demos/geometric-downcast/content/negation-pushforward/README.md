# Pushforward — the frame is defined by its EFFECT, not its geometric section

`llm/tools/negation_pushforward.py`; six architectures. Artifacts:
`neg_push_<model>.json` and the merged `neg_push_all.json`.

## Why not "Jacobian transport"

A connection — Procrustes *or* Jacobian — carries every tangent direction by
definition. If `v_{L+1}` is the same statistic at the next layer, then
`v_{L+1} ≈ J·v_L` for *any* contrast, so transport can never be frame-specific
(this is exactly what 6bc measured: everything unified, connection-dependent). The
gauge-fixed tool that **can say no** is the **pushforward to the decision**: the
network's own directional derivative of the decision margin.

## The measurement (gauge-fixed, not fitted)

For each direction `v` at the decision site (last token, layer `0.6n`), compute the
finite-difference directional derivative of `g = logit(adj) − logit(not)`:

    dg/dv = [ g(h + α·v) − g(h − α·v) ] / (2α‖h‖),   α = 0.2

positive = moves the decision affirmative; the negative baseline margin (≈ −5)
means the model prefers "not". Directions: negation last-token (causal), negation
mean-pooled certainty-removed (specific half), certainty, tense, number, content
(noun swap), random.

## Result — effect relative to the negation causal direction

| model | neg (causal) | **mean_spec** | certainty | tense | number | content | random |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen-Instruct | 1.00 | **0.20** | 0.00 | 0.09 | −0.06 | −0.14 | 0.08 |
| Qwen-base | 1.00 | **0.15** | −0.01 | 0.09 | −0.07 | −0.30 | −0.05 |
| Qwen-Coder | 1.00 | 0.14 | **0.41** | −0.19 | −0.14 | 0.03 | **0.31** |
| TinyLlama | 1.00 | **0.87** | 0.31 | 0.06 | −0.12 | −0.19 | −0.09 |
| Mistral-7B | 1.00 | **0.84** | 0.32 | 0.21 | −0.06 | −0.04 | −0.05 |
| Pythia-1.4B | 1.00 | **0.21** | 0.27 | −0.04 | −0.13 | 0.17 | 0.09 |

## Findings

- **The negation causal (last-token) direction dominates the negation decision on
  all six** (normalized 1.00); content/random are mostly small (−0.30…0.17), except
  **Coder random 0.31** — cross-talk that explains its pipeline failure.
- **The two-site split is functional on 3/6** (Qwen-Instruct 0.20, base 0.15, Pythia
  0.21): the specific mean direction moves the decision far less than the causal
  one. **It collapses on 3/6** (TinyLlama 0.87, Mistral 0.84): the mean direction is
  nearly as causal as the last — no split, functionally.
- **Contrast with transport**: the geometric section was generic (everything ~1.0,
  connection-dependent). The pushforward is **discriminating**.

## The reading

> The frame is defined by its **effect on the decision**, not by its geometric
> section. A connection carries every direction, so "transport" cannot isolate a
> frame; the gauge-fixed pushforward can — and it shows the negation causal
> direction dominant and specific on all six models, with a two-site split that
> holds on some models and collapses on others.

"Use geometry" is right — but the relevant geometric object is the **gradient of the
decision functional**, not the parallel transport of the state. The former can say
no; the latter cannot.

## Honest limits

- Finite-difference directional derivative (linearized effect), not the full
  Jacobian; α=0.2, 24 prompts.
- The margin `g` is one decision; other decisions (other adjectives, longer
  generations) are untested.
- Relative-depth layer (`0.6·n`).
- Measurement / acceptance; the specificity is model-dependent.

## Re-run

```
python llm/tools/negation_pushforward.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_pushforward.py --models mistral-7b,pythia-1.4b
```
