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

## Context-estimated direction (does aligning help?)

If the suppression were a misaligned second direction, estimating it on states already
perturbed by formality would fix it. It does not (Mistral, L16 + L22, 12 samples, 4 probes):

- **cos(v_s, v_sᶜ) = +0.992.** The formality perturbation barely changes the sentiment
  direction — the linear contrast is stable.

| composition | positive probe | positive target | verdict |
|---|---|---:|---|
| clean sentiment @ L22 | +0.04 / +0.04 (no) | −0.25 | one_sided |
| context-estimated @ L22 | +0.00 / +0.04 (no) | −0.25 | one_sided |

Context estimation is a **no-op**: the direction is already aligned, yet the output still
does not express sentiment. So the suppression is **not** a direction-alignment problem.

## Headroom test (is it just a ceiling?)

Neutral-baseline probe prompts (`"Describe the X:"`, baseline sentiment **+0.02**, vs
**+0.50** on the review probes):

| weight | positive probe | positive target | verdict |
|---|---:|---:|---|
| w1.0 | +0.13 / −0.02 (no) | −0.25 | one_sided |
| w3.0 | +0.23 / −0.02 (no) | +0.17 | one_sided |

- With plenty of headroom (baseline +0.02), the sentiment side still moves only
  **+0.13 / +0.23** — below the 0.5 bar. So **headroom is not the blocker**.
- On *review* probes at w3 it reached +0.62 — so the second axis expresses when the probes
  **cue evaluation**, but not on neutral descriptions. The formal register competes with it
  regardless of headroom.
- Conclusion: intrinsic **output-level competition / cue-dependence**, not a ceiling.

## What this implies

1. **The linear levers are all ruled out**: geometry (cos 0.05 — orthogonal), alignment
   (cos 0.992 — context-estimation is a no-op), site (multi-site no help), marker (broad
   scorer agrees), and headroom (neutral probes at baseline +0.02 still move the second axis
   only +0.13/+0.23). The failure is **output-level competition**: the formal register
   dominates the emitted text, and the model has limited bandwidth for two style features at
   once. A non-competing pair or decoding-time enforcement is the remaining path.
2. **Weight** recovers two-sidedness on the probe set at w=3, but not target transfer.
3. The honest options are: accept the boundary for this pair, try a pair whose output
   realizations don't compete, or use a decoding-time method that enforces both markers.
4. Always **re-gate** a composition: this pair is refused / one-sided for a *behavioral*
   reason, not a numerical one.

## Re-run

```
python llm/tools/frame_compose_diag.py --model mistral-7b-v02 --layers 16,19 --probes 3 --samples 8
python llm/tools/frame_context_direction.py --model mistral-7b-v02 --layer1 16 --layer2 22 \
    --goal1 formal --goal2 positive --weight 1.0
python llm/tools/frame_context_direction.py --model mistral-7b-v02 --layer1 16 --layer2 22 \
    --goal1 formal --goal2 positive --weight 3.0 --sent-probe-mode neutral --skip-context
```
