# Cross-frame null — the position-axis "section" is not frame-specific (and the connection isn't gauge-fixed)

`llm/tools/negation_cross_frame.py`; six architectures. Artifacts:
`neg_xframe_<model>.json` (thin connection), plus the `full`/`thin` Instruct
comparison in `full_qwen25-1.5b-instruct.json` / `thin_qwen25-1.5b-instruct.json`.

The position-axis transport unified negation's mean-vs-last split (raw ~0.6 →
transport ~1.0). Is that frame-specific, or generic to the representation cloud?
Run the same probe for the other certified frames and for nulls:

- frames: negation, certainty, tense, number;
- nulls: **content** (a noun swap — not a rule-governed frame), **random** (two
  unrelated affirmative sentences).

Metric: mean-vs-last cosine **after** position-axis transport (`ml_transport`).

## Result — no consistent frame-vs-null separation (thin connection)

| model | negation | certainty | tense | number | content | random |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-Instruct | 0.95 | 0.67 | 0.91 | 0.42 | 0.24 | **0.91** |
| Qwen-base | 0.85 | 0.30 | 0.99 | 0.30 | 0.58 | **0.80** |
| Qwen-Coder | 0.96 | 0.93 | 0.92 | 0.26 | 0.67 | 0.33 |
| TinyLlama | 0.99 | 0.83 | 0.91 | 0.92 | 0.38 | 0.42 |
| Mistral-7B | 0.92 | 0.64 | 0.98 | 0.69 | 0.44 | 0.78 |
| Pythia-1.4B | 0.67 | 0.32 | 0.99 | 0.66 | 0.68 | **0.84** |

- **Frames do not reliably unify more than the nulls.** On several models the
  **random** contrast transports as much as or more than certainty/number/negation
  (Instruct random 0.91; base 0.80; Pythia 0.84 > negation 0.67).
- The only near-consistent signal: **tense** is high everywhere (0.91–0.99), and
  **content-swap** tends low (0.24–0.68) — but not always (Coder content 0.67 >
  random 0.33).
- **The result is connection-dependent and unstable.** With the **full** orthogonal
  Procrustes, every contrast unifies to ~1.0 (generic) — and the full SVD
  *crashes* on content/random (null-space non-convergence). With the **thin**
  (data-subspace) connection the numbers swing wildly per model and frame.

## The reading

> The mean-vs-last "one section" is a property of the **representation cloud**, not
> of the frame. It does **not** distinguish negation (or any certified frame) from a
> content swap or a random sentence pair. Geometry explained the coordinate drift
> (6bb), but it did not produce a frame-specific certificate.

And the deeper methodological point: **an orthogonal-Procrustes connection is not
gauge-fixed** — the rotation in the null space is arbitrary, so the "invariant" is
partly a choice. The full connection overfits (→ generic 1.0), the thin one is
unstable; neither is the model's actual transport. To decide frame-specificity
geometrically, the connection must be **principled** — the model's own **Jacobian**
(pushforward), or a metric-induced Levi-Civita connection — not a fitted Procrustes.

## Honest verdict

- **Not certified frame-specific.** The position-axis unification is generic
  (random unifies too) and connection-dependent.
- **6bb stands for negation** (mean=last unifies 0.85–1.00 under thin, 1.0 full) but
  it is **not a discriminator**: a random pair unifies just as well.
- **What stays frame-specific is the causal control** (which contrasts steer the
  decision), not the geometric section.

## Next

- **Jacobian transport**: replace Procrustes with the model's pushforward (JVP) —
  gauge-fixed by the network — and re-run the cross-frame null. That is the only way
  to decide whether the section is frame-specific or cloud-generic.
- **Functional test**: does the transported mean now steer? If the section is real,
  the transported representative should carry both specificity and causality.

## Re-run

```
python llm/tools/negation_cross_frame.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b --pairs 25 --fracs 0.6 --procrustes thin
python llm/tools/negation_cross_frame.py --models mistral-7b,pythia-1.4b --pairs 25 --fracs 0.6 --procrustes thin
```
