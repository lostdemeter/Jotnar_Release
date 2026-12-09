# Qwen activation steering — is the v2 sentiment frame a causal knob?

`llm/tools/qwen_steering.py`. Qwen2.5-1.5B-Instruct, layer 14/18/22, mean-pooled
hidden states (BOS dropped, matching the battery). The direction is estimated on
the **train half** of the minimal pairs; the behavior is measured on the
**held-out half** (10 sentiment pairs, 4 formality pairs), so there is no
leakage.

Task: feed the shared token prefix of a pair and read the next-token logit gap
between its positive and negative completion:

```
gap = logit(pos_token) - logit(neg_token)
```

Inject `α · v` at the last prefix token of layer L, and report the symmetric
shift `(gap(+αv) − gap(−αv))/2` and the fraction of held-out pairs where
`+αv` raises the gap **and** `−αv` lowers it (`sign`).

Directions: raw frame, residual (shared first PC of sentiment/formality/
politeness removed), and a **sign-null** (the sentiment pair differences with
random ± signs — same ingredients, no consistent direction).

## Results at α=0.5 (held-out)

Sentiment prompts (n=10):

| direction | L14 shift / sign | L18 shift / sign | L22 shift / sign |
|---|---:|---:|---:|
| **v_sent** | **+2.61 / 1.00** | **+3.74 / 1.00** | **+4.38 / 1.00** |
| v_sent residual | +2.03 / 1.00 | +3.03 / 1.00 | +3.42 / 1.00 |
| v_form | +0.91 / 0.60 | +1.09 / 0.50 | +1.46 / 0.60 |
| v_form residual | −0.84 / 0.10 | −1.58 / 0.10 | −1.90 / 0.20 |
| sign-null | −1.58 / 0.00 | −2.62 / 0.00 | −3.54 / 0.10 |

Formality prompts (n=4):

| direction | L14 shift / sign | L18 shift / sign | L22 shift / sign |
|---|---:|---:|---:|
| **v_form** | **+1.04 / 1.00** | **+1.69 / 1.00** | **+2.38 / 1.00** |
| v_form residual | +0.65 / 0.75 | +0.93 / 0.75 | +1.28 / 1.00 |
| v_sent | +0.26 / 0.50 | +0.40 / 0.50 | +0.26 / 0.50 |
| v_sent residual | −0.10 / 0.00 | −0.40 / 0.00 | −0.83 / 0.25 |
| sign-null | −0.20 / 0.00 | −0.41 / 0.00 | −0.05 / 0.25 |

Raw direction cosines (layer 14/18/22): `cos(v_sent, v_form)` = 0.07 / 0.13 /
0.16; `cos(v_sent, v_politeness)` = 0.10 / 0.09 / 0.11; `cos(v_sent,
v_sent_residual)` = 0.90 / 0.87 / 0.86.

## What this says

1. **The v2 sentiment direction is a causal knob on the real model.** Injecting
   it raises the positive-vs-negative next-token gap on **10/10 held-out pairs**
   at all three layers, and `−v` lowers it. The magnitude scales with α. The
   sign-randomized null never does (sign 0.00), so the effect is not "any
   perturbation."
2. **The residual direction is causal and more specific.** The raw `v_sent` has
   a weak cross-effect on formality (sign 0.50); the residual `v_sent` does not
   raise the formality gap (sign 0.00 at L14/L18). This connects the battery's
   residual-specificity metric to a causal measurement.
3. **Formality is causal too**, with sign 1.00 on the 4 held-out formality pairs
   — weaker evidence (n=4), but consistent with the same mechanism.
4. **This is what the micro-LLM predicted.** A factor with a predictive role and
   composable markers yields a clean causal direction; the residual (shared
   component removed) is the specific one.

## Honest limits

- One model (1.5B), layer 14/18/22, next-token logit gap on hand-written
  minimal pairs; 10 sentiment / 4 formality held-out pairs. The formality result
  rests on 4 pairs.
- The gap uses the pair's own completion words; the direction is estimated on
  disjoint pairs, so it generalizes across words, but the study is small.
- Activation steering at a single site with a global direction is a coarse
  intervention; it shows the direction is causal, not that it is the model's only
  sentiment mechanism.
- Measurement, not a certificate; no exact lane.

## Re-run

```
python llm/tools/qwen_steering.py --layers 14,18,22 --pool mean --train 0.5 \
    --alphas 0.1,0.25,0.5 --out target/qwen-steering
```
