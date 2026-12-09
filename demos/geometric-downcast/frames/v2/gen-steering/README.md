# Generation-level steering — a negative

`llm/tools/qwen_generation_steering.py`. Estimate v_sent on the train minimal
pairs (mean-pooled, layer 14), then generate continuations under no steering,
±α·v and a Gaussian null, injecting at every decoding step. Score with a
sentiment lexicon.

Prompts: `"Overall, the {noun} was"` for 16 nouns; 8 tokens.

## Result

Baseline sampled (8 samples @ T=0.8): mean polarity **+0.99**, positive fraction
0.77, negative-word fraction 0.03 — the model has a strong positive prior.

| α | +v mean | −v mean | null mean | Δ(+v − −v) |
|---:|---:|---:|---:|---:|
| 0.5 | +0.92 | +0.98 | +0.90 | **−0.06** |
| 1.0 | +0.84 | +0.98 | +0.55 | **−0.15** |

Greedy at α=0.5: +v mean +1.19, −v +1.00 (small right-direction difference;
negative-word fraction 0.00 vs 0.06).

## What it says

**The logit-gap causal effect does not translate into a reliable generation
knob.** Sampling shows no shift (at α=1.0 it is slightly *wrong*); greedy shows
only a small effect. So the earlier "causal" claim is **local** (it moves the
next-token distribution) but **not global** (it does not control free-running
generation at this scale/site).

This is consistent with the micro-LLM: steering the readout flips the cell at a
threshold α, but generation has feedback and a strong prior. A causal direction
at a readout site is not automatically a text-level control.

## Honest limits

- Coarse lexicon, one prompt template, 1.5B, layer 14, greedy + T=0.8 sampling.
- A sentiment classifier or a larger steering sweep could find an effect; this
  run does not.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/qwen_generation_steering.py --layer 14 --samples 8 --out target/gen-steer
```
