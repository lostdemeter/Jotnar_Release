# Decoding-time composition — best-of-N is high-variance (existence, not reliability)

`llm/tools/frame_decode_compose.py`, and the controller's `--method select`; Mistral-7B-v0.2.
Artifacts: `decode_mistral-7b-v02_formal_positive.json` (first draw),
`select64_mistral_formal_positive.json` (best-of-64).

Activation composition failed by **output-level competition** (one-sided). This acts at
decoding time:

- **bias** — per-step logit guidance toward the lagging marker.
- **select** — best-of-N: sample N continuations, score each by the **weaker** of the two goal
  margins, keep the best.

Gate: both markers must move toward their goals vs the unguided baseline (margin > 0.5),
non-degenerate. Goals: formal + positive.

## Results — and a correction

| run | N | formality probe | sentiment probe | verdict |
|---|---:|---:|---:|---|
| first draw | 24 | +0.81 | +0.62 | **composed** |
| rerun (different seed / joint probe) | 24 | +0.53 | −0.03 | one_sided |
| larger | 64 | +1.71 | +0.25 | one_sided |
| per-step logit bias | — | −0.19 | −0.25 | none |

**The `composed` result was a favorable draw.** With a different seed and the same joint probe
set, best-of-24 gives `one_sided`; best-of-64 also gives `one_sided` (it finds very formal
texts, formality +1.71, but sentiment stays ~+0.25). So best-of-N is **high-variance and does
not reliably compose**.

## The reading

- **A two-attribute output can appear in a draw** (existence), but **selection is not reliable
  control**: the verdict flips with the seed, and more candidates do not stabilize it — the
  joint high-formal/high-positive region is rare.
- **Per-step lexicon bias fails** (`none`): token-level signals are too local.
- So the earlier "the mechanism, not the model" claim is **weakened**: neither activation
  composition nor selection reliably yields both attributes; selection only *sometimes*
  surfaces one.

## Implications

- For **single-attribute** control, activation steering is cheap and works (the surface).
- For **two-attribute** control, activation composition is one-sided, per-token bias is none,
  and best-of-N is **high-variance** (existence only). Reliable two-attribute control needs a
  stronger joint mechanism (guided beam with a joint objective, or constrained decoding), and
  must be **re-gated across draws**, not trusted from one.
- This correction is the discipline working: a single favorable draw was not reported as a
  stable result.

## Honest limits

- Selection needs a scorer and can exploit the lexicon; fluency is only repetition-checked.
- One model, one pair (formal + positive); N ∈ {24, 64}.
- The verdict is seed- and probe-dependent; that is the point.

## Re-run

```
python llm/tools/frame_decode_compose.py --model mistral-7b-v02 --goal1 formal --goal2 positive \
    --probes 4 --samples 8 --best-of 24
python llm/tools/frame_navigate.py --model mistral-7b-v02 --frame formality --goal formal \
    --compose sentiment:positive --method select --best-of 64 \
    --prompt "Write a quick note to a friend about the budget:" --layers 0.6 --positions last \
    --realizations design_register --probes 4 --samples 12
```
