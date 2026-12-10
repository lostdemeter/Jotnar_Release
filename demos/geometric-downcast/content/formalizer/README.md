# Formalizer training — interpolation improves, extrapolation collapses

`llm/tools/frame_formalizer_train.py`. Artifacts: `formalizer_<model>.json`,
`formalizer_base_<model>.json`, raw logs `log_*.txt`.

The pipeline's residual is formalization, so this trains exactly that: `question → expression`,
graded by executing the expression. No `peft` in the environment, so LoRA is hand-rolled (rank-16
update on q/k/v/o, 4.36M trainable parameters, backbone frozen), loss on the completion only.

## Data and splits

- **12 training templates** (rate, percent, discount, area, perimeter, unit rate, work, recipe,
  average, fraction, reading rate, consecutive integers), parameter-sampled: 4800 train examples.
- **held-out parameters** (400), same templates — interpolation.
- **held-out templates** (100), 2 templates never trained at all (reverse percent, rise-then-fall)
  — extrapolation.
- the 20-item hard battery from `../schema-pipeline/` — transfer.

## Result

| split | base (adapter = identity) | after 600 steps, lr 2e-4 | delta |
|---|---:|---:|---:|
| held-out parameters | 0.41 | **0.58** | **+0.17** |
| held-out templates | **0.29** | **0.00** | **−0.29** |
| hard battery | 0.40 | 0.35 | −0.05 |

Training loss reached **7 × 10⁻⁷** — it fit the training set exactly.

**Interpolation improved; extrapolation went to zero.** The adapter learned the twelve templates
and overwrote the base model's (weak but real) ability to formalize the two unseen ones. With 4.4M
parameters and a loss of zero on 12 templates, this is the memorization regime, not the skill.

## The failure that came before

The first attempt used `lr = 1e-3`. Loss went **0.56 → 2.11** and held-out accuracy was **0.00** —
divergence, not a finding. The log is kept as `log_lr1e-3_failed.txt`. The recorded run uses
`lr = 2e-4` with cosine decay, and evaluates the base model first so every number is attributable.

## What this establishes

1. **A narrow corpus trains the surface, not the skill.** More steps would not help; coverage
   would. 12 templates is a memorization task and the held-out-template split says so in one number.
2. **Fine-tuning can be worse than nothing.** The adapter took unseen-template formalization from
   0.29 to 0.00. Any "trained formalizer" claim has to report a held-out-template number, or it is
   reporting fit.
3. **Execution grading makes this cheap to see.** No judge, no annotation: generate, execute,
   compare. The two splits differ only in the data, so the attribution is clean.

## Caveats

- One model (Qwen-1.5B), one seed, 600 steps, one rank. The direction of the effect is clear; the
  exact numbers are not tight.
- The synthetic templates are simple and the parameter ranges are narrow; a broader generator would
  move the base numbers as well as the trained ones.
- Held-out-template accuracy for the base model (0.29) is itself low, so the ceiling on "transfer"
  here is small — but 0.29 → 0.00 is still a loss, not noise (100 items, 29 vs 0).

## Reproduce

```
python llm/tools/frame_formalizer_train.py --model qwen25-1.5b-instruct --eval-only
python llm/tools/frame_formalizer_train.py --model qwen25-1.5b-instruct --steps 600 --lr 2e-4
```
