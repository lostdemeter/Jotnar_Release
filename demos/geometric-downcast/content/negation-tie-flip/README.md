# Tie the flip to the certified object — only the causal half flips

`llm/tools/negation_tie_flip.py`; six architectures. Artifacts:
`neg_tie_<model>.json` and the merged `neg_tie_all.json`.

The cloze flipped a forced choice with a last-token direction at `0.75·n`. The
two-site gate certified **two** objects: a mean-site, certainty-removed direction
(the SPECIFIC half; orth 0.43 at L14) and a last-token direction (the CAUSAL half;
sign 1.00 at L16/L22). Is the flipping direction the certified causal half, or just
a large perturbation?

This runs the same cloze while varying the direction **and** the injection layer,
so direction and layer are not confounded:

- `last@Lc` — last-token negation direction at the causal layer (the certified causal half);
- `mean_cert@Ls` — mean certainty-removed direction at its own layer (the certified specific half);
- `mean_cert@Lc` — the specific direction injected at the causal layer (isolates direction);
- `last@Ls` — the causal direction injected at the specific layer (isolates layer);
- `mean_neg@Lc` — the raw mean direction at the causal layer;
- `null@Lc` — Gaussian-random perturbation at the causal layer.

Flip α = alpha where the mean sequence gap crosses zero (baseline is affirmative).
`aff@−3` is the affirmative fraction at the far end of the sweep.

## Result — the certified specific half never flips

| model | Lc | **last@Lc** | mean_cert@Ls | mean_cert@Lc | last@Ls | mean_neg@Lc | null@Lc | aff@−3 (last) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B-Instruct | 17 | **−2.35** | none | none | none | none | none | 0.08 |
| Qwen2.5-1.5B (base) | 17 | **−2.82** | none | none | none | none | none | 0.50 |
| Qwen2.5-Coder-1.5B | 17 | **−2.16** | none | none | −2.34 | none | none | 0.08 |
| TinyLlama-1.1B | 13 | **−1.33** | none | none | −2.27 | none | none | 0.42 |
| Mistral-7B | 19 | **−1.88** | none | none | none | none | none | 0.75 |
| Pythia-1.4B | 14 | **−0.86** | none | none | −1.23 | none | none | 0.00 |

- **`last@Lc` (certified causal) flips on 6/6.**
- **`mean_cert` (certified specific) never flips — at 6/6 models × 2 layers.** In
  every case the affirmative stays at 1.00 and the gap stays strongly positive.
- **`mean_neg@Lc` (raw mean) never flips 6/6; `null@Lc` never flips 6/6.**
- `last@Ls` flips on 3/6 (Coder, TinyLlama, Pythia) but not 3/6 (Instruct, base,
  Mistral) — the last-token *direction* is sometimes causal at nearby layers, but
  the certified causal layer is the reliable site.
- `cos(last@Lc, mean_cert)` is **0.24–0.40** (distinct directions);
  `cos(last@Lc, last@Ls)` is 0.63–0.83 (the last-token direction is layer-stable).

## The reading

> The flip is the **certified causal half** of the two-site object — the last-token
> direction at the causal layer. It is **not** a perturbation (the same-layer mean
> vector and the null do not flip), **not** the raw frame mean, and **not** the
> certified specific direction (which never flips, at any layer, on any model).
>
> Specificity and causality are different objects: the mean direction that
> certifies *what the frame is* does not control *the decision*; the last-token
> direction that controls the decision is the one that flips it.

This closes the loop: the cloze flip is the certified causal part of the negation
frame, verified against the certified specific part as a same-subject control.

## Honest limits

- 12 held-out items per model; binary decision → the flip α is a zero-crossing of a
  noisy mean.
- `last@Ls` flipping on 3/6 shows the causal direction has some power off the
  certified layer; the *specific* direction is the part that never transfers to
  causality.
- Decision-level (sequence score), not text; a measurement, not a certificate.
- One seed for the split and the null.

## Re-run

```
python llm/tools/negation_tie_flip.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_tie_flip.py --models mistral-7b,pythia-1.4b
```
