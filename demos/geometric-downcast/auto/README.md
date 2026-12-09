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

## Re-run

```
python llm/auto/frame_loop.py --out target/frame-loop
```

Artifact: `frame_loop_c04392544cc34ba9.json` (spec hash, per-condition evidence,
reasons, proposals).
