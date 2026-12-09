# φ-alignment probe — the halves sit at φ⁻², but that is *separation*, not unification

`llm/tools/negation_phi_probe.py`; six architectures. Artifacts:
`neg_phi_<model>.json` and the merged `neg_phi_all.json`.

The claim under test: *a composition of certified parts is certified iff it follows
the golden ratio.* At one layer, build the specific half `v_mean` (mean-pooled,
certainty removed) and the causal half `v_last` (last token). Measure their
separation as `φ^Δ = cos(v_mean, v_last)` and their raw scale ratio `ρ = φ^γ`.
Then sweep a single φ-weighted object `v(w) = unit(v_last + w·v_mean)` for
`w ∈ {0, φ⁻², φ⁻¹, 1, φ, φ², ∞}` and ask whether **any** weight gives one object
that both **detects** (transfer ≥0.90, cross ≤0.60) and **steers** (held-out
decision crosses at the train crossover).

## The separation is consistently near φ⁻²

| model | cos | as φ^Δ | scale ρ | as φ^γ | single object BOTH? |
|---|---:|---:|---:|---:|---|
| Qwen2.5-1.5B-Instruct | +0.356 | φ⁻²·¹⁴ | 0.880 | φ⁻⁰·²⁷ | **yes, w=φ⁻¹** |
| Qwen2.5-1.5B (base) | +0.322 | φ⁻²·³⁶ | 0.808 | φ⁻⁰·⁴⁴ | no |
| Qwen2.5-Coder-1.5B | +0.405 | φ⁻¹·⁸⁸ | 0.984 | φ⁻⁰·⁰³ | no |
| TinyLlama-1.1B | +0.327 | φ⁻²·³² | 1.813 | φ⁺¹·²⁴ | no |
| Mistral-7B | +0.336 | φ⁻²·²⁷ | 1.879 | φ⁺¹·³¹ | no |
| Pythia-1.4B | +0.260 | φ⁻²·⁸⁰ | 1.290 | φ⁺⁰·⁵³ | no |

- **The angle clusters at φ⁻²–φ⁻³ (cos 0.26–0.41) on all six** — the two halves sit
  at a consistent golden-ish separation. This part of the intuition is real and
  reproducible.
- **The scale ratio is not φ** (0.81–1.88 = φ⁻⁰·⁴…φ⁺¹·³) — the match is angular,
  not a shared scale.

## Merging by φ does not make one certified object (1/6)

Only Qwen-Instruct yields a weight (w=φ⁻¹, cross 0.50) where one φ-weighted object
both detects and steers. On the other five the **merged object's specificity is
dragged to cross 1.00** by the last-token component: the causal half is entangled
with the other syntactic frames, and adding it into the detector re-imports that
entanglement.

Crucially, **Pythia** — which *passes* the two-site pipeline — has **no** φ-weight
that does both. Merging the halves spoils its specificity (cross 1.00). The
**separation** (specificity at the mean site, causality at the last token), not the
φ-merge, is what carries certification.

## The reading

> The two-site negation object **does follow the golden ratio** — its two halves sit
> at `cos ≈ φ⁻²·³`. But that φ⁻² is the angle of their **separation**, not a scale
> that unifies them. In the φ-lattice, φ *unifies*: `φ²∘φ³ = φ⁵` exactly, because
> the exponent adds (one lattice). Across two frames, φ⁻² *separates*: it measures
> how far apart the specific and causal directions are, and a separation cannot be
> scaled into an identity.
>
> So composition inherits certification when the parts share one lattice (the T2
> theorem, sealed). The two-site object deliberately puts the parts on two frames;
> the golden-ratio angle is the signature of that — and the reason a single
> φ-weighted object does not compose them.

Same constant, opposite role: **φ unifies within a lattice; φ⁻² separates across
frames.**

## Honest limits

- `cos` spans φ⁻¹·⁹–φ⁻²·⁸, not a single value; "near φ⁻²" is a band, not an equality.
- The single-object test uses mean-site detection + last-token steering on one
  shared direction; other merge geometries (projection, per-site weighting) are
  untested.
- 6 models, one layer each (`0.6·n`); the angle could be layer-dependent.
- Measurement / acceptance; the φ⁻² reading is interpretation, not a theorem.

## Re-run

```
python llm/tools/negation_phi_probe.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_phi_probe.py --models mistral-7b,pythia-1.4b
```
