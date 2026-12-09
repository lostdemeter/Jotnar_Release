# Negation specificity — the 0.67 was a 3-example artifact

`llm/tools/negation_subspace.py`, `negation_confound.py`, `negation_regate.py`,
`negation_stability.py`, `negation_final.py`; Qwen2.5-1.5B-Instruct.

The two-site gate refused negation at orth cross 0.67 (bar 0.60). The user asked
for a 2-D specific subspace. That did **not** close the gap — but chasing it found
the real cause: the specificity metric was dominated by held-out sets of **3
pairs**. With adequate data the same object certifies.

## 1. The 2-D subspace does not help

| method | leading-dir orth cross | note |
|---|---:|---|
| mean residualized vs all means (1-D) | 0.67 | baseline |
| residual PCA (top-2) | 0.67 | leading dir = residual mean |
| contrastive whitening (top-2) | **1.00** | chases the shared morphology axis |

The second residual component is orthogonal and small (singular values 173 : 39 at
L22), so it cannot move a *directional* specificity metric; whitening the other
frames' covariance makes the leading direction *less* specific. **The subspace
hypothesis was wrong.**

## 2. The cause: 3-pair test sets

The binding frames (tense, number) had 12 pairs → 9 train / **3 test**, so 0.67
was literally 2 of 3 examples. Resampling the split 20× (40 nouns, 10 held-out
per other frame):

| construction | layer | mean orth cross | std | max | pass rate |
|---|---:|---:|---:|---:|---:|
| resid_all | 14 | 0.554 | 0.134 | 0.90 | 0.85 |
| resid_all | 22 | 0.518 | 0.098 | 0.80 | 0.90 |
| **remove_cert_only** | **14** | **0.453** | **0.059** | **0.55** | **1.00** |
| remove_cert_only | 18 | 0.530 | 0.059 | 0.60 | 1.00 |

The mean cross is 0.45–0.56, **below 0.60**. The 0.67 was estimation noise.

## 3. The structural finding: negation and certainty share a truth-modal axis

The **raw** mean-pooled negation direction classifies certainty pairs at **1.00**,
and the certainty direction classifies negation pairs at **0.95**. At the mean
site, grammatical negation and the certainty/modal operator share a dominant
axis. The negation-specific direction only appears after removing that axis.

## 4. Final gate (expanded pairs, thresholds unchanged)

Specificity at the mean site (L14); control at the last token (L16/L22).

| object | transfer | content | orth cross | causal sign | null | verdict |
|---|---:|---:|---:|---:|---:|---|
| remove_cert_only + last-token | 1.00 | 0.99 | **0.43** | 0.98–0.99 | 0.19 / −0.19 | **pass** |
| resid_all + last-token | 1.00 | 0.99 | 0.60 | 0.98–0.99 | pass (borderline) | |
| **wrong spec** (certainty mean → negation pairs) | 0.95 | 0.95 | **1.00** | — | fail |
| **wrong control** (certainty last-token → negation prompts) | — | — | — | **0.63** | fail |

`transfer/content ≥ 0.90`, `orth cross ≤ 0.60`, `causal ≥ 0.90`, `null ≤ 0.5×shift`
— **no threshold moved**. The wrong-spec and wrong-control objects are refused,
so the gate is discriminative.

## 5. The reading

> **The negation two-site object certifies** — specific mean residual + last-token
> causal control — once specificity is estimated on more than 3 examples. The
> earlier refusal was a small-sample artifact, not a property of the frame. The
> stable construction removes the truth-modal (certainty) axis, because raw
> negation and certainty are nearly collinear at the mean site.

This changes the atlas: **negation is certified**, with the precise caveat that
its specific part is the negation residual orthogonal to the truth-modal axis, and
its causal part is at the last token.

## Honest limits

- One model. The specificity margin is modest (0.43–0.55 vs 0.60); `resid_all`
  still fails on ~10% of splits, so the *stable* claim depends on removing the
  certainty axis.
- The cross reference is the other syntactic frames; specificity to *other*
  semantics is untested.
- The causal result is an acceptance measurement (sign consistency), not a
  byte-parity certificate.
- This corrects the earlier `TWO_SITE_COMPOSE.md` refusal — that refusal was
  sample-limited.

## Re-run

```
python llm/tools/negation_subspace.py --out target/negation-subspace
python llm/tools/negation_confound.py --out target/negation-confound
python llm/tools/negation_regate.py --out target/negation-regate
python llm/tools/negation_stability.py --out target/negation-stability
python llm/tools/negation_final.py --out target/negation-final
```
