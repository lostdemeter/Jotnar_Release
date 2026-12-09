# Why the second axis does not survive composition

`llm/tools/frame_compose_diag.py`; Mistral-7B-v0.2. Artifact: `diag_mistral-7b-v02.json`.

The controller found that composing `formality + sentiment` is one-sided: the formality
axis moves, the sentiment axis doesn't. Three candidate causes:

1. **weak realization** — sentiment's direction is just weak;
2. **site mismatch** — the axes steer best at different layers, but composition applies
   both at the primary axis's chosen layer;
3. **interference** — the two directions cancel.

The diagnostic estimates the directions at each layer, measures each axis on its **own**
probe set under baseline / alone / composed / null (unit and √2), and reports the
direction cosines. It also scores sentiment with a **narrow** and a **broad** lexicon (to
separate a real absence from a measurement gap).

## Deltas vs baseline on the sentiment probe set (α=0.5)

| condition | L16 narrow | L16 broad | L19 narrow | L19 broad |
|---|---:|---:|---:|---:|
| sentiment design — **alone** | +0.17 | **+0.21** | +0.12 | +0.00 |
| sentiment content — **alone** | +0.12 | **+0.21** | +0.08 | +0.04 |
| compose design (+formality) | −0.12 | **−0.12** | +0.04 | −0.08 |
| compose content (+formality) | −0.17 | −0.17 | +0.04 | −0.04 |
| null (unit) | −0.08 | −0.12 | +0.04 | −0.29 |
| null (√2) | +0.04 | −0.12 | +0.00 | −0.25 |

cos(v_formality, v_sentiment-design) = **+0.05 (L16)**, **+0.04 (L19)**.

## The diagnosis

- **Not geometry.** The directions are essentially **orthogonal** (cos ≈ 0.05), so there is
  no vector cancellation. Composing them is not subtracting them.
- **Not a weak realization.** Sentiment **alone** moves the marker at L16 (broad **+0.21**).
- **Not (mainly) the lexicon.** A broad scorer gives the same verdict as the narrow one
  (composed ≈ 0 / negative), so marker coverage was tested and **refuted** as the cause.
- **It is behavioral suppression at the shared site.** Adding the formality direction drives
  the output into a formal register that *carries less positive sentiment*; the sentiment
  vector is present but its marker does not rise. Composed sentiment is **below** baseline,
  not merely flat.
- **Plus site mismatch and thin headroom.** Formality is strongest at L16; sentiment-content
  steers better at L22 (3-layer sweep) and is ~0 at L19. The baseline sentiment on these
  probes is already **+0.50** (broad), so there is little room to move positive.

## Multi-site test (does the site matter?)

If the cause were mainly a shared-site conflict, injecting each axis at its **own** best
layer would rescue the second axis. It does **not** (Mistral, 12 samples, 4-prompt probes):

| composition | formality (probe) | sentiment (probe) | verdict |
|---|---|---|---|
| casual @ L16 + negative @ L22 | −0.19 / −0.31 (no) | +0.19 / −0.10 (no) | **refused** |
| formal @ L16 + positive @ L22 | **+1.38 / +0.31 (OK)** | +0.04 / +0.10 (no) | **one_sided** |

So **site mismatch was not the cause**: sentiment is suppressed even when it is injected at
L22 while formality sits at L16. The behavioral suppression is therefore **not site-separable**
— the formal register induced by the primary axis dominates the sentiment axis regardless of
where the second direction enters.

## Weight test (does strength overcome the suppression?)

Shared site, `formal + positive`, resolution gate (12 samples, 4-prompt probe):

| weight | formality (probe) | sentiment (probe) | sentiment (target) | verdict |
|---|---:|---:|---:|---|
| w1.0 | +1.35 (OK) | +0.00 (no) | +0.17 | one_sided |
| w2.0 | +1.44 (OK) | +0.31 (no) | +0.08 | one_sided |
| w3.0 | +1.42 (OK) | **+0.62 (OK)** | −0.17 (no) | **composed (probe)** |

- **Weight does overcome the suppression on the probe set**: at w=3 both axes pass the gate
  → `composed`.
- But the **target prompt still does not carry** (sentiment target −0.17): the knob works on
  the probe distribution, not on that specific prompt. Probe-valid ≠ target-valid again.
- So the second axis is suppressed by **competition** (the formal register consumes the
  capacity), and strength can win some back — at the cost of target transfer.

## What this implies

1. **Per-axis sites** was the natural fix, but the multi-site test **refutes it** as
   sufficient (suppression is not site-separable). **Weight** recovers two-sidedness on the
   probe set at w=3, but not target transfer. The principled next lever is a
   **context-estimated direction** (estimate the second axis on states already perturbed by
   the first).
2. **Measure on probes with headroom** (the review prompts are already positive).
3. **Weight matters**: a larger second-axis weight may overcome suppression — a knobs test
   (watch degeneration), not a resolution test.
4. The honest rule stands: a composition must be **re-gated**, and this pair is refused /
   one-sided for a *behavioral* reason, not a numerical one.

## Re-run

```
python llm/tools/frame_compose_diag.py --model mistral-7b-v02 --layers 16,19 --probes 3 --samples 8
```
