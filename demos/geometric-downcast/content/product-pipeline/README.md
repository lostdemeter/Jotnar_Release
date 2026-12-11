# Product pipeline — cover the distribution, formalize, execute, gate on the value

`llm/tools/frame_product_pipeline.py`. Artifact `product_qwen25-1.5b-instruct.json`; log
`log_corrected.txt`.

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

## What it does not establish

- One model (Qwen-1.5B), one data draw. The sampler-variance result (`../prospective/`) says a
  single draw is not an effect size; this is a demonstration, not an estimate.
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
```
