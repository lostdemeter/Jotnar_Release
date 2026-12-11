# Product pipeline — cover the distribution, formalize, execute, gate on the value

`llm/tools/frame_product_pipeline.py`. Artifact `product_qwen25-1.5b-instruct.json`; log
`log_corrected.txt`. Composition probe: `--pick-probe`, artifacts `product_{mistral-7b-v02,
qwen25-1.5b-instruct}.json`, `product_mistral-7b-v02_m1.json`; logs `log_compose_*.txt`.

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

| model / arm | product base→trained | pick raw base→trained | pick chat base→trained | agreement | accepted wrong | S0 |
|---|---:|---:|---:|---:|---:|---|
| Qwen-1.5B (M0) | 0.63→**1.00** | 1.00→**1.00** | 1.00→**1.00** | 44/44 | 0 | PASS |
| Mistral-7B M0 (lr 2e-4) | 0.50→**0.00** | 0.98→0.30 | 0.82→0.30 | 44/44 | **31** | **FAIL** |
| Mistral-7B M1 (lr 5e-5) | 0.50→**1.00** | 0.98→**1.00** | 0.82→**0.98** | 43/44 | 0 | PASS |

- **Qwen (M0): the decision survived, but the read-out did not.** The product fine-tune reproduces
  the original artifact exactly (0.63→1.00, direct 0.51→0.41), and the pick argmax is unchanged on
  both realizations (44/44, 0 wrong). But this is **not** "no interference": every one of the 44
  items moved (post-hoc, not pre-registered), mean |Δmargin| **3.30** raw / **3.13** chat, max 5.1,
  with margins *increasing* (e.g. raw 3.6→6.8). The fine-tune sharpens the class distribution; the
  labels were at ceiling (1.00 base), so no argmax flipped. I1 as pre-registered is a label gate,
  not a margin gate.
- **Mistral M0 (lr 2e-4): the arm is invalid, and S0 said so before the pick number was read.**
  The recipe drives product 0.50→0.00: every shape is `no_expr` or `wrong_expr`, direct 0.00. The
  formalization fine-tune is destructive, so the pick collapse is **not** evidence that a working
  formalization contract interferes with selection. It is evidence that this recipe is not
  model-invariant.
- **Mistral M1 (lr 5e-5): the arm is valid, and selection survives and improves.** Same contract,
  same probe, same gates; only the update is milder (rank 8, α16, lr 5e-5, 200 steps). Product
  0.50→1.00 (all six shapes), pick raw 0.98→1.00, chat 0.82→**0.98**, agreement 43/44, accepted
  wrong **0**. So a *working* formalizer does not damage selection; here it repairs it.

**What M1 repaired.** The seven base chat errors are gone except one. Six upper-referent flips and
the shared `highest` miss (S=51, both `smallest`) are corrected; the residual is `maximum` at S=48
(raw `largest`, chat `smallest`, chat margin **0.31**), which agreement refuses. Upper-family chat
AUC goes 0.52→**1.00** (raw is all-correct, so its AUC is undefined). Chat synonym accuracy goes
4/8→7/8. This is zero-shot transfer: the pick prompt never appears in the product mixture. It is
also n=1 on the repaired and residual items; do not read it as a stable rate.

**P3 as pre-registered is not supported; shift magnitude is not a damage proxy.** M1's post-hoc
shift is mean |Δmargin| **3.87** raw / **3.13** chat (max 8.13), larger than the ~3.3 Qwen baseline
the prediction named. Within Mistral it is smaller than the hot arm's **5.73** raw / **7.56** chat,
so the milder recipe does perturb less — but a 3–4 nat shift still accompanies *better* output. The
absolute margin cell moves under any real fine-tune; the informative cell is the ordering (upper
AUC), not the value. "Margin changed" ≠ "interference." The margin must be re-measured after any
fine-tune; it cannot be inherited.

**The M0 collapse still teaches the agreement lesson.** Trained M0 predicts `middle` on all 88
decodes (base raw was 16/13/15 balanced), margins 0.86–0.91, and the diversity gate reports 44/44
coverage with 31 accepted wrong. Two realizations can collapse to one prior; agreement cannot
certify a shared degenerate read-out. The I3 pass is vacuous for the same reason.

**What this does not establish.** M1 is a single pre-registered repair chosen after M0 failed, not
a hyperparameter grid; the S0 threshold did not move. One Mistral run, one draw; the `highest`
repair and the residual `maximum` flip are n=1. Qwen's pick was at ceiling, so its survival is weak
evidence. The probe is on the same 44 items, so this is an interference test, not a
fresh-generalization test; the improved chat selection is not confirmed on fresh sums. The reverse
direction (pick training → product) is untested.

The natural next check is a fresh-sum confirmation of M1's improved chat selection, with the same
agreement gate, before any of these pick numbers is treated as a rate rather than a run.

## What it does not establish

- Two models now reach the product bound (Qwen-1.5B M0, Mistral-7B M1), but each is one recipe and
  one data draw; M1 was chosen after M0 failed, so it is a repair, not a searched optimum. The
  sampler-variance result (`../prospective/`) says a single draw is not an effect size; this is a
  demonstration, not an estimate.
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
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --pick-probe \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag m1
```
