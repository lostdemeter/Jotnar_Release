# Weight sensitivity — Qwen2.5-1.5B

How much does a weight perturbation change the model? This is the precondition
for any merge, prune, or edit study: if a plausible edit cannot be measured,
its effect cannot be claimed.

## Method

- Subject: Qwen2.5-1.5B-Instruct, f16 streams (conversion fidelity in
  `FIDELITY.md`: KL ~1e-6 against fp32 HF).
- Perturbation: additive Gaussian noise with std = `eps × RMS(stream)`,
  applied in place to the chosen scope, seed 0, then restored from a
  sha256-verified backup.
- Measurement: the f32 `LOGITS` probe on 8 fixed prompts, comparing the
  unperturbed and perturbed next-token distributions.
- Metrics: top-1 agreement, top-5 overlap, max/mean absolute logit
  difference, KL(base ‖ perturbed).
- Architecture is untouched: every stream keeps its shape, so the graph hash
  is unchanged. The only variable is weight magnitude.

## Head (233,373,696 parameters)

| eps (RMS) | top-1 | top-5 | max abs | mean abs | KL |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 1.00 | 1.00 | 3.49e-2 | 4.78e-3 | 6.83e-6 |
| 0.003 | 1.00 | 1.00 | 1.03e-1 | 1.43e-2 | 6.05e-5 |
| 0.01 | 1.00 | 1.00 | 3.47e-1 | 4.77e-2 | 6.71e-4 |
| 0.03 | 1.00 | 0.97 | 1.04 | 1.43e-1 | 5.92e-3 |
| 0.1 | 1.00 | 0.97 | 3.47 | 4.77e-1 | 6.32e-2 |

## One middle layer (L14: WQKV, WGU, WDOWN, WO; 46,792,704 parameters)

| eps | top-1 | top-5 | max abs | mean abs | KL |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 1.00 | 1.00 | 3.43e-2 | 3.15e-3 | 1.33e-6 |
| 0.003 | 1.00 | 1.00 | 6.26e-2 | 5.28e-3 | 3.47e-6 |
| 0.01 | 1.00 | 1.00 | 2.19e-1 | 1.55e-2 | 2.42e-5 |
| 0.03 | 1.00 | 0.97 | 6.30e-1 | 4.61e-2 | 2.06e-4 |
| 0.1 | 1.00 | 0.93 | 2.23 | 1.50e-1 | 2.83e-3 |

## All f16 weight matrices (113 streams, 1,543,569,408 parameters)

| eps | top-1 | top-5 | max abs | mean abs | KL |
|---:|---:|---:|---:|---:|---:|
| 0.001 | 1.00 | 1.00 | 1.54e-1 | 1.80e-2 | 3.01e-5 |
| 0.01 | 1.00 | 0.97 | 1.54 | 1.60e-1 | 3.09e-3 |
| 0.1 | 1.00 | 0.83 | 10.4 | 9.84e-1 | 1.34e-1 |

## What it says

1. **KL is the detector; top-1 is a plateau.** Top-1 on these eight prompts
   never moves, even with 10 % RMS noise across every weight. Top-5 and KL do.
   Any study that scores edits by top-1 alone will conclude "no effect" for
   changes that are plainly present.
2. **The measurement floor is one layer at ~0.1 % RMS.** That point has
   KL 1.3e-6, the same order as conversion fidelity (1.06e-6). Below it, an
   edit is indistinguishable from rounding.
3. **Effect scales with affected parameters.** At eps = 0.01:
   one layer 2.4e-5, head 6.7e-4, all weights 3.1e-3. A plausible
   merge/LoRA-scale edit (≈1 % RMS) is detectable by KL and, across all
   weights, already visible in top-5 (0.97) — but not in top-1.
4. **Architecture is not the variable.** Shapes are fixed, the graph hash is
   unchanged; everything above is a pure weight-magnitude effect.

## Implication for the study

A merge or task vector should be judged by KL to its parents plus task scores,
not by top-1. The sensitivity curve provides the scale: differences below
~1e-5 KL are not interpretable; a full-model 1 % perturbation lands around
3e-3 KL, so an edit of that size is measurable but mild. For behavior, the
16-task suite is the necessary complement — the logit curve cannot tell
whether a model still follows instructions.

## Reproduce

```sh
python llm/tools/model_sensitivity.py WORK --snap SNAPSHOT \
  --scope head|layer:14|all --eps 0.001,0.003,0.01,0.03,0.1
```

The tool backs up the scope to `<work>/.sensitivity_backup`, restores it in a
`finally` block, verifies sha256, and `--restore` recovers from an interrupted
run.
