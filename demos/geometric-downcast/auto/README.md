# Autogated frame loop

`llm/auto/frame_loop.py` runs a **portfolio** of candidate frames through the
full pipeline and gates each one:

1. estimate the contrast direction on a train split;
2. battery on held-out pairs: transfer, content (same vs other residual cosine),
   specificity against the **other frames in the same group** (absolute cross +
   residual cross after removing the group's shared first direction);
3. causal steering on held-out pairs: inject α·v at the last prefix token and
   measure the next-token positive-vs-negative logit gap, with a
   **Gaussian-random null**;
4. decide accept/refuse with explicit reasons;
5. propose the next data/protocol change that addresses each refusal.

## Anti-Goodhart guardrails

An open loop that optimises the gate will pass it by degenerate means — that is
exactly how the v1 templates passed transfer 1.0 while being confounded. So:

- the direction is train-only; every metric is held out;
- **specificity is computed within a frame group**, with controls excluded, so the
  shared direction is not estimated from unrelated v1 templates;
- acceptance is **conjunctive**: transfer ∧ content ∧ specificity ∧ causal shift
  above a Gaussian null;
- a **label-shuffled** control (`v2_label_shuffled`: flip pos/neg on half the
  pairs) must fail transfer, or the whole gate aborts as non-discriminative.

## Audit: does it reproduce our manual decisions?

The portfolio includes cases with known verdicts. The loop reproduces **8/8**:

| condition | expected | verdict | why |
|---|---|---|---|
| v2_sentiment | accept | **accept** | transfer 1.00, content 0.96, residual cross 0.40, causal shift +1.77 (sign 1.00), null +0.42 |
| v2_formality | refuse | refuse | content 0.82 < 0.90; residual cross 1.00 |
| v2_politeness | refuse | refuse | content 0.67 < 0.90; residual cross 1.00; causal −0.06 |
| v2_label_shuffled | refuse | refuse | transfer 0.40 (the control works) |
| v1_sentiment | refuse | refuse | residual cross 1.00 (shared/template) |
| v1_formality | refuse | refuse | residual cross 1.00; causal untestable (no shared prefix) |
| v1_tense | refuse | refuse | residual cross 1.00 |
| v1_number | refuse | refuse | residual cross 1.00 |

`gate_discriminative=True`: the label-shuffled control transfers at 0.40, well
below the 0.90 acceptance bar.

## Refusals → proposals (the iteration step)

Each refusal carries a reason and a concrete next move, e.g.:

- **content < 0.90** → "keep content words fixed and vary only the marker
  (minimal-edit pairs)";
- **not specific** → "vary the marker slot/lexicon so no fixed template
  dominates";
- **causal sign low** → "make the factor predict a continuation, or move the
  injection site";
- **causal untestable** → "redesign prompts so the factor is the next token";
- **null too large** → "the effect is not distinguishable from a random
  direction".

This is the automatable part of the loop: run, gate, report why, propose the next
change. The data change itself is still a deliberate step — the loop will happily
refuse a bad change and say why.

## What it does *not* do

- It does not invent new scientific questions; the portfolio is declared by hand.
- It cannot certify that a *pass* is interesting — only that it satisfies the
  pre-registered criteria. Acceptance here is an acceptance-lane measurement, not
  a certificate.
- It does not auto-apply proposals (that would be the point where Goodharting
  enters). A `--apply` step should re-run the same audit controls.

## `--apply`: closing the loop

`--apply <frame>` materialises the proposal for a refused frame and re-runs the
same portfolio **with the mandatory controls** (label-shuffle + Gaussian null).
This is the iteration step: change the data as proposed, re-gate, report the new
blocker.

| applied | content | residual cross | causal shift / sign | null | verdict |
|---|---:|---:|---:|---:|---|
| sentiment (varied markers) | 0.96 | 0.00 | +2.21 / 1.00 | −0.52 | **accept** |
| formality (fixed clause, varied register tail) | 0.94 | 1.00 | +1.28 / 1.00 | +0.29 | refuse: not specific |
| politeness (fixed clause, varied tail) | 0.94 | 0.00 | +1.11 / 0.83 | +0.24 | refuse: causal sign 0.83 |

The content fix **worked** for formality and politeness (0.82→0.94, 0.67→0.94).
The loop then reports the *next* blocker rather than manufacturing a pass:
formality is not specific (the register tail drags the other factors); politeness
is specific and content-preserving but its causal sign is just under 0.90.

## Cross-layer and cross-model validation

The accepted-frame portfolio (`--apply sentiment`) was re-run across layers and
models. The sentiment frame is accepted **everywhere**; the controls hold
(4/4 audit each time).

| model | layer | v2 sentiment | applied sentiment |
|---|---:|---|---|
| Qwen2.5-1.5B-Instruct | 10 | accept (res 0.20, +1.37, sign 1.00) | accept (0.00, +1.28, 0.92) |
| Qwen2.5-1.5B-Instruct | 14 | accept (0.40, +1.79, 1.00) | accept (0.00, +2.21, 1.00) |
| Qwen2.5-1.5B-Instruct | 18 | accept (0.20, +2.36, 1.00) | accept (0.00, +2.48, 1.00) |
| Qwen2.5-1.5B-Instruct | 22 | accept (0.20, +2.16, 1.00) | accept (0.00, +3.92, 1.00) |
| Qwen2.5-1.5B (base) | 14 | accept (0.40, +1.69, 1.00) | accept (0.00, +2.02, 1.00) |
| Qwen2-7B-Instruct | 14 | accept (0.40, +1.66, 1.00) | accept (0.20, +1.50, 1.00) |

So the v2 sentiment frame is not an artifact of instruction tuning (base matches
Instruct) or of scale (7B matches 1.5B), and it holds at every layer 10–22.
Formality/politeness remain refused at every model/layer.

## Re-run

```
python llm/auto/frame_loop.py --out target/frame-loop
python llm/auto/frame_loop.py --apply sentiment --out target/frame-loop
python llm/auto/frame_loop.py --apply sentiment --layer 18 --out target/crossval
python llm/auto/frame_loop.py --apply sentiment --model Qwen/Qwen2-7B-Instruct --out target/crossval
```

Artifacts: `frame_loop_*.json` (audit + applies), `crossval/` (model/layer runs).
