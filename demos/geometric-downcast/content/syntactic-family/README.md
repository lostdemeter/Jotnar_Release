# Syntactic entanglement — reference/layer/pair-design, not fundamental

`llm/tools/syntactic_entanglement.py`, Qwen2.5-1.5B-Instruct.

The family atlas refused certainty/tense/number/negation on specificity (residual
1.00). This asks whether that is representational or an artifact of the reference,
layer, or pair design.

## The directions are near-orthogonal (not collinear)

Gram off-diagonal mean of the four syntactic directions: **0.03 / 0.05 / 0.04 /
0.01 / 0.00 / 0.01 / −0.02** across layers 8–22. So the axes are near-orthogonal;
the entanglement is **not** collinearity.

## The cross matrix has structure (layer 14)

`v_f` on `g`'s pairs:

|  | certainty | tense | number | negation |
|---|---:|---:|---:|---:|
| certainty | 1.00 | 0.83 | 0.17 | 0.83 |
| tense | 1.00 | 1.00 | 1.00 | 0.00 |
| number | 1.00 | 1.00 | 1.00 | 0.00 |
| negation | 1.00 | 0.33 | 0.00 | 1.00 |

Tense and number are generic over **morphological** changes (they separate each
other and certainty); negation is distinct.

## Pairwise orthogonalization recovers a specific part

Remove the other three directions from each `v_f`; the residual's own transfer and
cross:

| frame | own transfer | cross mean | cross max |
|---|---:|---:|---:|
| certainty | 1.00 | **0.22** | 0.33 |
| tense | 1.00 | 0.44 | 0.67 |
| number | 1.00 | 0.44 | 0.67 |
| negation | 1.00 | 0.72 | 1.00 |

The earlier "residual 1.00" was the **family-shared-PC** residualization, which is
too weak. Pairwise orthogonalization leaves a specific certainty part (0.22), a
moderate tense/number part (0.44), and a non-specific negation part (0.72).

## Deeper layers separate them

Cross mean by layer: 0.64 (L8) → 0.60 (L14) → 0.51 (L16/18) → **0.28 (L22)**;
orthogonalized cross 0.53 → 0.40. The orth transfer stays 1.00. So the axes become
**more separable with depth**.

## Matched pairs halve the cross

Lexically controlled syntactic pairs (same clause, one controlled change) at L14:
cross mean **0.31** (vs 0.60 for the original pairs), cross min 0.00. The pair
design was a major contributor.

## The reading

The syntactic entanglement is **partly reference-induced, partly
layer-dependent, and partly pair-design-induced — not a fundamental
representational collapse**:

- the directions are near-orthogonal;
- matched pairs and a deeper layer cut the cross substantially;
- the specific residual survives for certainty and partly for tense/number.

Negation remains the hardest (residual cross 0.72), and a fully specific syntactic
frame still needs a better design.

So the style atlas is certified; the syntactic family is **separable in
principle** with a family-specific reference, a deeper layer, and matched pairs —
not a wall.

## Honest limits

- One model; matched-pair test only at L14; small matched sets.
- Orthogonalization is linear; a nonlinear entanglement may persist.
- Negation remains non-specific.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/syntactic_entanglement.py --out target/syntactic
```
