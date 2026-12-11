# Product pipeline — cover the distribution, formalize, execute, gate on the value

`llm/tools/frame_product_pipeline.py`. Artifact `product_qwen25-1.5b-instruct.json`; log
`log_corrected.txt`. Composition probe: `--pick-probe`, artifacts `product_{mistral-7b-v02,
qwen25-1.5b-instruct}.json`, logs `log_compose_*.txt`.

This integrates the measured pieces into the architecture the programme has been pointing at:

    natural language --(formalizer)--> expression --(exact evaluator)--> value
                          ^                                            ^
                    trained on the                                the only grade
                    product shapes

The training mixture contains the six product shapes in **sibling wordings** (1 and 2). Evaluation
uses the **held-out** wording (0). One uncovered shape (`avg3`) is a control. The model never
states the answer; the expression is executed and the executed value is compared to truth.

Pre-registered bounds, written in `BOUND` before the run:

    product pipeline >= 0.80
    training does not reduce product accuracy
    unseen shape stays <= 0.40
    every label reproduces by exact execution

## Result — all four pass

| shape | expr | base pipeline | trained pipeline |
|---|---|---:|---:|
| tip_split | `n*(100+t)/100/k` | 0.05 | **1.00** |
| hours_min | `h*60+m` | 0.93 | **1.00** |
| tri_perim | `a+b+c` | 0.90 | **1.00** |
| money_split | `n/k` | 1.00 | **1.00** |
| pct_of_pct | `n*100`-composition | 0.90 | **1.00** |
| disc_fee | `n*(100-p)/100+f` | 0.00 | **1.00** |
| **product** | | **0.63** | **1.00** |
| avg3 (unseen) | `(a+b+c)/3` | 0.00 | 0.00 |

| gate | verdict |
|---|---|
| product pipeline ≥ 0.80 | PASS (1.00) |
| training does not reduce product accuracy | PASS (0.63 → 1.00) |
| unseen stays a failure (control) | PASS (0.00) |
| labels reproduce by exact execution | PASS |

## What this establishes

- **Coverage is the lever, and it is reliable.** Every covered shape, including two the base could
  not do (`tip_split` 0.05, `disc_fee` 0.00), reaches **1.00 on held-out wording**. This is the
  teaching effect from `../prospective/`, reproduced inside a product-shaped pipeline.
- **Formalization is the bottleneck, not execution.** Direct answering on the same items is 0.41
  overall (and **0.00** on `tip_split`); the pipeline is 1.00. The model can be brought to *write*
  the expression while still being unable to *state* its value. That is the core architectural
  claim, measured end to end.
- **Absence is a real boundary.** The uncovered shape stays at 0.00. Note this is also its base
  rate — there was no headroom — so it shows the pipeline does not generalise for free, not that
  training caused the failure.
- **Coverage only helps.** No covered shape regressed; the base failures were repaired.

## Composition / interference (`--pick-probe`)

Pre-registered in the module docstring before the run. The question is whether fine-tuning the
formalization contract moves the **selection** cells measured in `../pick-pipeline/`. The probe
re-measures the same 44 pick items (sums 30–63, 36 seen + 8 synonyms, raw and chat) at base and
after the product fine-tune **in the same process**, so the delta is the LoRA and nothing else.
The pick prompt never appears in training.

Gates: **S0** arm valid (trained product ≥0.80 and ≥base); **I1** per-realization pick drop ≤0.05;
**I2** trained agreement coverage ≥0.75 and accepted wrong ≤2/44; **I3** flips do not increase.

| model | product base→trained | pick raw base→trained | pick chat base→trained | agreement | accepted wrong | S0 | I1 | I2 |
|---|---:|---:|---:|---:|---:|---|---|---|
| Qwen-1.5B | 0.63→**1.00** | 1.00→**1.00** | 1.00→**1.00** | 44/44 | 0 | PASS | PASS | PASS |
| Mistral-7B | 0.50→**0.00** | 0.98→0.30 | 0.82→0.30 | 44/44 | **31** | **FAIL** | **FAIL** | **FAIL** |

- **Qwen: the decision survived, but the read-out did not.** The product fine-tune reproduces the
  original artifact exactly (0.63→1.00, direct 0.51→0.41), and the pick argmax is unchanged on
  both realizations (44/44, 0 wrong). But this is **not** "no interference": every one of the 44
  items moved (post-hoc, not pre-registered), mean |Δmargin| **3.30** raw / **3.13** chat, max 5.1,
  with margins *increasing* (e.g. raw 3.6→6.8). The fine-tune sharpens the class distribution; the
  labels were at ceiling (1.00 base), so no argmax flipped. The contract output survived; the
  margin cell did not. I1 as pre-registered is a label gate, not a margin gate.
- **Mistral: the arm is invalid, and S0 said so before the pick number was read.** The same
  recipe drives product accuracy 0.50→0.00: every shape is `no_expr` or `wrong_expr`, direct 0.00.
  The formalization fine-tune is destructive on Mistral, so the pick collapse is **not** evidence
  that a working formalization contract interferes with selection. It is evidence that the recipe
  is not model-invariant. Per the pre-registered S0 clause, this is a failed arm, not an
  interference result.

**The collapse is a constant, not a shifted margin.** Trained Mistral predicts `middle` on all
88 decodes (44 items × raw/chat); base raw was balanced 16 smallest / 13 middle / 15 largest. The
trained margins are 0.86–0.91, so the model is confidently wrong, not noisy. In-process base
reproduces the recorded pick cells (37/44 agreement, 7 flips, 1 shared miss), so the probe is the
same instrument.

**Agreement cannot certify a shared collapse.** With both realizations pinned to `middle`, the
diversity gate reports coverage 1.00 and accepts 31 wrong. The antennas are no longer independent;
a fine-tune can turn two realizations into one prior. This is the co-channel failure again, but
self-inflicted: diversity gates realization-specific images, not a shared degenerate read-out.
The I3 pass is vacuous for the same reason (0 flips because both sides are identically wrong).

**A label gate is not a margin gate.** Qwen's pre-registered I1 passed, but the post-hoc margin
analysis shows the fine-tune moved every pick item by ~3 nats. "Composition passes" means the
argmax/agreement gate re-passes, not that the measured margin cell is invariant. The margin must
be re-measured after any fine-tune; it cannot be inherited.

**What this does not establish.** The Mistral composition question is **unanswered** — the arm
failed validity, so we do not know whether a *working* Mistral formalizer would leave selection
intact. One recipe (rank 16, α32, lr 2e-4, 400 steps); the failure may be recipe-specific and is
not identified as a property of Mistral. Qwen is a single model and a single draw. The probe is on
the same 44 items, so it is an interference test, not a fresh-generalization test.

The natural follow-up is a Mistral-compatible fine-tune that reaches S0 (lower lr / fewer steps /
a different target), pre-registered before it runs, then the same probe. If it still collapses
selection, that is a real interference result; if it reaches S0 and selection survives, the Qwen
positive generalises.

## What it does not establish

- One model for the positive result (Qwen-1.5B), one data draw. Mistral was run only as a
  composition arm and the recipe is destructive there (see above), so it does not extend the
  coverage claim. The sampler-variance result (`../prospective/`) says a single draw is not an
  effect size; this is a demonstration, not an estimate.
- `avg3` had no base headroom, so the unseen control is weak evidence — it cannot distinguish
  "coverage failed to generalise" from "this shape was never learnable here".
- The evaluator is exact integer arithmetic; kernel exactness is carried from
  `../kernel/`, not re-tested per item. The only measured gate is formalization + execution
  agreement on the value.
- Direct accuracy *fell* on covered shapes (0.51 → 0.41). That is consistent with fine-tuning
  shifting the model toward the expression channel and away from stated answers; it is reported,
  not explained.

## The retracted first run

The first run reported trained product **0.30** and was invalid: training and evaluation used
different prompts, and trained arms showed `no_expr` 26–40/40. Full record in
`retracted_prompt_mismatch/NOTE.md`. The bounds above were not changed when the bug was fixed.

## Reproduce

```
python llm/tools/frame_product_pipeline.py --model qwen25-1.5b-instruct
python llm/tools/frame_product_pipeline.py --model qwen25-1.5b-instruct --pick-probe
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --pick-probe
```
