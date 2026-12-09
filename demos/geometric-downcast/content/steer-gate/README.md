# Steering gate — generation control needs the direction at the decoding site

`llm/tools/frame_steer_gate.py`; Qwen2.5-1.5B/7B, Mistral-7B-v0.2. Artifacts:
`steer_<model>.json`.

The program had two opposite results: minimal-pair ("content") directions move the
next-token **margin** but not the **emitted text** (negation-decode, sentiment
generation), while an instruction/realization contrast at the **decoding site** *is* a
generation switch (code/prose). This gate isolates which estimator controls free
generation, for a frame, against a random null.

Per frame, four directions, all injected at layer 0.6n on every decoding step:

| estimator | how | contrast |
|---|---|---|
| `content_last` | last-token hidden | minimal-pair sentences (content) |
| `content_mean` | masked mean over tokens | same pairs (the older battery pooling) |
| `design` | last-token hidden | two instruction styles cuing the same task, **shared suffix** |
| `null` | Gaussian unit vector | — |

Generate from **neutral** prompts (e.g. "Write a short review of the X:"), score a frame
marker (sentiment = polarity lexicon; formality = formal/casual lexicon − contractions).
**separation** = marker(+v) − marker(−v). A candidate passes if its separation is
sign-correct and **> 2× |null separation|**.

## Results (α = smallest; separation in marker units)

| frame | model | verdict | preferred | design | content-last | content-mean | null |
|---|---|---|---:|---:|---:|---:|---:|
| sentiment | Qwen-1.5B | both | content_last | +0.33 | **+1.23** | +0.10 | +0.10 |
| sentiment | Qwen-7B | both | content_last | +1.00 | **+1.73** | +0.40 | −0.13 |
| sentiment | Mistral-7B | both | design | **+0.77** | +0.47 | +0.23 | +0.00 |
| formality | Qwen-1.5B | design_control | design | **+2.80** | +1.12 | −0.50 | −0.68 |
| formality | Qwen-7B | both | design | **+2.20** | +1.35 | +0.20 | −0.52 |
| formality | Mistral-7B | both | design | **+1.50** | +1.00 | +0.43 | +0.05 |

(Same picture at α=1.0; see the JSON. Every real separation exceeds its null.)

## Spanning more frames (Qwen-1.5B): negation weak, certainty fails

| frame | α | design | content-last | content-mean | null | verdict |
|---|---:|---:|---:|---:|---:|---|
| negation | 0.5 | +0.17 | +0.26 | −0.08 | −0.06 | both (weak) |
| negation | 1.0 | +0.61 | −0.16 | −0.05 | +0.11 | design_control |
| certainty | 0.5 | +0.04 | −0.15 | −0.03 | −0.34 | none |
| certainty | 1.0 | +0.41 | −0.58 | −0.49 | −0.45 | none |

- **Negation is marginal.** It passes the null test (sep > 2×null) but the effect is small
  and the samples are fill-in-the-blank continuations (`"_______ next week"`), not clean
  control. Marked **(weak)** in the surface; not a usable knob at this layer.
- **Certainty fails.** No realization beats the null at either α — the gate returns
  `none`. A negative result, recorded rather than papered over.
- So the gate *spans* four frames, but only **sentiment and formality** are clean
  text-level knobs. The markers for negation/certainty (word counts over `"The X is"` /
  `"Is the X Y?"`) are the weak link; better prompts/markers are open work.

## The reading — a conditional law

1. **Estimate at the decoding site.** `content_mean` (the old battery pooling) is the
   *weakest* estimator on every frame/model at the smallest α (≈0 to +0.8) — **the earlier
   "content directions don't steer generation" negative was substantially a pooling
   artifact.** Last-token estimation recovers the effect (sentiment +1.23 on 1.5B vs +0.10
   mean-pooled). This is **cross-model**.

2. **Register/formality → the design direction wins on all three models** (1.5B +2.80 vs
   +1.12; 7B +2.20 vs +1.35; Mistral +1.50 vs +1.00). A *style/realization* feature is best
   steered by an *instruction-style* direction. **Cross-model robust.**

3. **Sentiment is model-dependent**: the content direction leads on Qwen (1.5B +1.23 vs
   +0.33; 7B +1.73 vs +1.00) but the design direction leads on Mistral (+0.77 vs +0.47).
   So for a *content* feature the winning realization must be **measured per model** —
   the per-model-index lesson (cf. register realizations being realization-dependent).

4. **Real, fluent text.** α=0.5 samples:
   - sentiment +content → *"this is an excellent product"*; −content → *"the restaurant
     was terrible"*.
   - formality +design → *"Dear Colleague, I am writing this email to inform you"*;
     −design → *"Hey, it's been a crazy quarter!"*.
   No repetition degeneration at α=0.5.

5. **α≈1.0 buys little and starts to degrade** (sentiment as word salad under −content on
   1.5B). Same saturation as the margin calibration.

So the generation-level object is *(direction, estimator/design)*, and — unlike the
universal neg/affirmation margin — **which estimator wins is not universal**: register is
design-robust, sentiment is design-vs-content per model. That is exactly the reason a
control surface has to be a **measured, per-model index**, not a clean geometry.

## Honest limits

- Acceptance-lane; one layer (0.6n), sampled generation (T=0.8) with a lexicon marker —
  the marker is coarse (sentiment words; a formal/casual lexicon + contractions).
- The **fluency** column (standalone token logprob) is recorded but **advisory**: it
  rewards boilerplate, so it is stylometrically biased and is *not* used to pass/fail.
  Degeneration is judged by repetition + sample inspection.
- The `design` contrast is an instruction, so it measures whether injected *instruction
  style* transfers to a neutral prompt — not a universal "style vector".
- Verdicts can move with α; use the smallest calibrated α (0.5).

## Re-run

```
python llm/tools/frame_steer_gate.py --model qwen25-1.5b-instruct --frames sentiment,formality
python llm/tools/frame_steer_gate.py --model qwen25-7b-instruct --frames sentiment,formality
python llm/tools/frame_steer_gate.py --model mistral-7b-v02 --frames sentiment,formality
```
