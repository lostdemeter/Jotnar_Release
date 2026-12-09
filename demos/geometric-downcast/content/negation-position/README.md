# Position-axis transport — the mean-vs-last split is a moving-frame artifact

`llm/tools/negation_position_transport.py`; six architectures. Artifacts:
`neg_pos_<model>.json` and the merged `neg_pos_all.json`.

The two-site split is mean-pooled (centroid) vs last-token (one point). Both are
differences between an affirmative and negated sentence. Since the prefix is shared,
all per-position differences live in the shared **suffix**:

    aff: "The {noun} is {adj} here today ."
    neg: "The {noun} is not {adj} here today ."
    shared suffix (aligned from end): {adj}, here, today, .   (4 positions)

At each layer, define the per-position frame difference `d_j = mean(h_aff[j] −
h_neg[j])` along the suffix, and parallel-transport along the position axis with the
layer's Procrustes (state-cloud) connection `Q_j`.

- `raw_j` = `<d_j, d_{j+1}>` (statistics: drift along positions)
- `trans_j` = `<Q_jᵀ d_j, d_{j+1}>` (geometry: after transport)
- `v_mean = unit(Σ_j d_j)`, `v_last = unit(d_{L−1})` (the two-site directions)
- mean-last **raw** cos vs mean-last **transport** cos.
- nulls: shuffled cloud-difference direction; random direction.

## Result — transport unifies mean and last on all six

| model | raw_j | trans_j | mean-last raw | **mean-last transport** | shuffled | random |
|---|---:|---:|---:|---:|---:|---:|
| Qwen-Instruct | +0.60 | **+0.99** | +0.67 | **+0.99** | −0.44 | +0.03 |
| Qwen-base | +0.63 | **+0.99** | +0.67 | **+0.99** | −0.39 | +0.03 |
| Qwen-Coder | +0.68 | **+1.00** | +0.72 | **+1.00** | −0.46 | +0.03 |
| TinyLlama | +0.57 | **+0.99** | +0.71 | **+1.00** | −0.39 | +0.01 |
| Mistral-7B | +0.65 | **+0.99** | +0.76 | **+1.00** | −0.35 | +0.01 |
| Pythia-1.4B | +0.53 | **+1.00** | +0.62 | **+1.00** | −0.51 | +0.02 |

- **The frame direction is covariantly constant along the sequence**: raw drift
  0.53–0.68 → transport **0.99–1.00** at every adjacent position pair.
- **The two-site split dissolves under transport**: mean-last cosine 0.62–0.76 →
  **0.99–1.00**.
- **It is not identity**: a random direction transported is **+0.01–0.03**; a
  shuffled cloud-difference direction is **−0.35 to −0.51**.

## The reading

> The mean-pooled and last-token directions are **the same geometric section**,
> read in two local frames. The statistical cosine (0.62–0.76) drifts because the
> state cloud rotates along the sequence; relative to that moving frame the frame
> direction is constant. The two-site split was a **pooling/coordinate artifact**,
> not two objects.

This is the first place where **geometry resolves a split that statistics created**:
"navigational directions of an implied frame structure" — the frame is a fixed
direction in the transported frame, and mean vs last are two readings of it.

## Honest limits — what would still break this

- **The layer-axis probe showed cloud-functionals are generically covariant.** The
  shuffled null here (−0.35…−0.51) is more encouraging than the layer case, but a
  proper **cross-frame null** — does the *certainty* frame's mean-last also unify? —
  is still needed to claim negation-*specificity*. Until then, the safest statement
  is: negation's mean and last are the same section, and the transport is not
  identity; whether it is negation-specific is untested.
- Procrustes (state-cloud orientation) is one choice of connection; the "moving
  frame" may reflect the normalized residual stream / anisotropy.
- `mean-last = 1.00` partly includes `d_{L−1}` transported trivially; the cleaner
  evidence is `trans_j = 0.99` on every adjacent pair.
- Measurement / acceptance; interpretation.

## Re-run

```
python llm/tools/negation_position_transport.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_position_transport.py --models mistral-7b,pythia-1.4b
```
