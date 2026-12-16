# Product pipeline — cover the distribution, formalize, execute, gate on the value

`llm/tools/frame_product_pipeline.py`. Artifact `product_qwen25-1.5b-instruct.json`; log
`log_corrected.txt`. Composition probe: `--pick-probe`, artifacts `product_{mistral-7b-v02,
qwen25-1.5b-instruct}.json`, `product_mistral-7b-v02_m1.json`,
`product_mistral-7b-v02_m1confirm.json`, `product_mistral-7b-v02_reverse.json`,
`product_mistral-7b-v02_reverse-chat.json`; logs
`log_compose_*.txt`.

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

**Fresh-sum confirmation (`compose-interference-v3`).** Pre-registered before the run: retrain M1
from scratch and probe sums 102–135, disjoint from the pick block (30–63) and the diversity block
(66–99). The retrain reproduces the original block (chat 0.98, 43/44, agreement 43/44), so the
comparison is clean.

| block | base raw / chat | trained raw / chat | agreement | accepted wrong | upper chat AUC |
|---|---|---:|---:|---:|---:|
| 30–63 (original) | 0.98 / 0.82 | 1.00 / 0.98 | 0.98 | 0 | 1.00 |
| 102–135 (fresh) | 0.98 / 0.86 | 1.00 / 0.98 | 0.98 | 0 | 1.00 |

- **The chat improvement is stable.** Fresh base 38/44 → trained 43/44 (+0.114), against +0.159 on
  the original; raw is 43/44 → 44/44 on both. The absolute trained chat is the same on both blocks.
- **The same residual word survives, and the repair generalises.** `maximum` is the one refused
  chat item on both blocks (S=48 original, S=120 fresh; chat `smallest`/`middle`, margins
  0.31/0.19). `highest` is repaired on both (S=51, S=123), and upper-synonym chat is 7/8 on fresh.
- **The margin shift does not track damage.** Fresh shift is 3.38 raw / 4.26 chat, with *better*
  output. Third block, same conclusion: shift magnitude is not a damage proxy; the ordering is the
  cell.

D1–D6 all pass; P1–P3 confirmed.

## Reverse arm — selection training damages formalization (`--reverse-pick`)

Pre-registered in the module docstring before the run. The forward arm trained the formalization
contract and probed selection; this trains **selection** and probes formalization. Training is the
36 seen pick items (sums 30–63 × smallest/middle/largest), raw pick prompt + class token, with the
M1 recipe (rank 8, α16, lr 5e-5, 200 steps, batch 8, seed 0). The product prompt never appears in
training. The pick probe is enabled automatically because its pre-training cells are the
arm-validity baseline.

Gates: **R0** arm valid (trained pick chat_seen ≥0.97); **R1** product not damaged (≥ base −0.05);
**R2** avg3 stays ≤0.40; **R3** labels reproduce by exact execution on the product sets. The
product-teaching bound (0.80) is reported, not gated: selection training is not expected to teach
formalization.

| | base | trained | delta |
|---|---:|---:|---:|
| pick raw (44) | 0.98 | 0.95 | −0.02 |
| pick chat (44) | 0.82 | **0.95** | **+0.14** |
| pick seen chat | 0.89 | **1.00** | +0.11 |
| pick synonym raw / chat | 0.88 / 0.50 | 0.75 / 0.75 | − / + |
| pick agreement / accepted wrong | 0.84 / 1 | **1.00 / 2** | |
| **product (240)** | **0.50** | **0.20** | **−0.30** |
| product ok / no_expr / wrong_expr | 119 / 53 / 68 | 47 / 130 / 63 | |

- **R0 passes: the arm is valid.** The training takes: chat_seen on the 36 training items goes
  0.89→1.00, and raw stays 1.00. So R1 is not "nothing happened."
- **R1 fails, by a wide margin: product 0.50→0.20.** Selection training damages formalization, and
  the drop is **format-level**, not value-level: `no_expr` 53→130 while `wrong_expr` is roughly
  flat (68→63). The model stops emitting `print(<expr>)` after math prompts and drifts toward
  bare-prose answers, consistent with the pick format (a class word after a prose question)
  dominating the update.
- **It is redistribution, not uniform destruction.** `hours_min` improves 0.55→0.88
  (`wrong_expr` 18→0); `money_split` falls 1.00→0.15 and `tip_split`/`tri_perim` fall to 0.00
  (all `no_expr`).
- **The pick gain and the product loss are the same event.** Chat pick rises 0.82→0.95 while raw
  dips 0.98→0.95; agreement rises 0.84→1.00 because the chat realization is pulled onto the raw
  one. That convergence is *not* correctness: the two realizations now agree on all 44 items and
  are both wrong on two — `minimum` (S=36) and `maximum` (S=48) both read as `middle`, margins
  1.75/4.12 and 2.19/5.12. This is a second, smaller instance of the M0 lesson: agreement 1.00
  cannot certify a shared wrong read-out.

**Chat-site variant (`compose-reverse-chat-v1`).** Pre-registered test of the site hypothesis: same
36 items, same bare class token, same M1 recipe, but the training prompt is the chat template
instead of the raw prefix. R0/R0b pass (chat 0.82→0.98 on the 44 items, seen 1.00/1.00, raw pick
unchanged 0.98), so the arm is valid. R1 **fails again**, but the mechanism flips:

| site | product | ok / no_expr / wrong_expr (240) |
|---|---:|---|
| raw | 0.50→0.20 | 119/53/68 → 47/130/63 |
| chat | 0.50→**0.36** | 119/53/68 → **86/16/138** |

The chat-site update preserves the expression format (`no_expr` 53→16) but shifts values
(`wrong_expr` 68→138). It is strongly redistributive: `tri_perim` 0.38→**0.97**, `pct_of_pct`
0.68→0.07, `tip_split` 0.38→0.00 (all `wrong_expr`, not `no_expr`). The unseen control is partially
breached: `avg3` 0.00→**0.125** (5/40), under the 0.40 gate but no longer zero. On the pick side
chat 0.82→0.98, raw unchanged, agreement 0.84→1.00, accepted wrong 1; the shared error is now only
`minimum`→`middle` (margins 10.13/20.31), and `maximum` is repaired.

**Dose curve (`compose-reverse-dose-v1`, `--checkpoint-steps`).** Both reverse arms fail R1 at 36
items / 200 steps (loss→0.0000). The dose curve asks whether the common factor is update *size*
rather than site: it trains the chat-site selection contract once (same 36 items, bare class token,
M1 recipe, seed 0) and evaluates the product pipeline and the pick probe at steps 0, 25, 50, 100 and
the endpoint 200 **on the same run**. Predictions P1/P1b/P2/P3 were pre-registered in the module
docstring before the run; no threshold moved.

| step | product | ok / no_expr / wrong_expr | pick chat / seen | agree / wrong | unseen |
|---:|---:|---|---:|---:|---:|
| 0 (base) | 0.50 | 119 / 53 / 68 | 0.82 / 0.89 | 0.84 / 1 | 0.00 |
| 25 | 0.38 | 92 / 19 / 129 | 0.98 / 1.00 | 1.00 / 1 | 0.62 |
| 50 | 0.38 | 91 / 17 / 132 | 0.98 / 1.00 | 1.00 / 1 | 0.07 |
| 100 | 0.35 | 83 / 23 / 134 | 0.98 / 1.00 | 1.00 / 1 | 0.03 |
| 200 | 0.34 | 81 / 25 / 134 | 0.98 / 1.00 | 1.00 / 1 | 0.05 |

- **P1 passes.** The channel split moves with dose, and it moves *early*: `no_expr` 53→19 and
  `wrong_expr` 68→129 by step 25, then essentially plateaus. Site selects the channel; dose selects
  how far it shifts, and almost all of the shift happens in the first 25 steps.
- **P1b passes (as stated).** Aggregate product is not monotone per shape: `tri_perim`
  0.38→0.90→1.00→0.97→0.95, while `hours_min` 0.55→0.28 and `money_split` 1.00→0.72 fall. The
  aggregate 0.50→0.38→0.38→0.35→0.34 is redistribution, not uniform erosion.
- **P2 fails: there is no safe point.** By step 25 pick chat is already 0.98 and product is already
  0.38, below the 0.446 R1 floor. `dose_safe_points = []` — no checkpoint satisfies R0
  (chat_seen ≥0.97) + R0b (raw_seen ≥0.95) + R1 (product ≥ base−0.05) simultaneously. Selection
  uptake and product damage co-occur at the earliest checkpoint measured, so the common factor is
  the 36-item update itself, not a length of 200 that a smaller dose could avoid.
- **P3 fails on counts.** The 200-step endpoint does not reproduce `compose-reverse-chat-v1`
  exactly: product 0.34 vs 0.36, `no_expr` 25 vs 16, `wrong_expr` 134 vs 138. Pick chat (0.98),
  seen (1.00) and agreement (1.00) do match. The checkpoint evaluations run inside the training loop
  (eval/train mode toggles and intermediate decodes), so the endpoint is not identical to the
  standalone run; treat the curve as indicative of shape, not exact per-item counts. The qualitative
  result (R1 fails, value-level channel at the chat site) is unchanged.
- **The unseen control is not clean.** `avg3` is non-monotone across the curve: 0.00 → **0.62** at
  step 25 → 0.07/0.03/0.05. It clears the R2 ≤0.40 gate only at the endpoint; the 0.62 transient is a
  real breach at an intermediate dose. R2 passing at 200 must not be read as "the control was never
  breached."

**Replay (`compose-reverse-replay-v1`): replay is selective teaching, not protection.** The dose
curve left no safe point, so the next variable is the *training mixture*: `--replay-frac` draws that
fraction of each batch from the product formalization mixture (sibling wordings 1/2) and the rest
from the 36 pick items, with pick still at the chat site and the M1 recipe. The pre-registered
confound is that replay trains the product task, so a high product score can be *teaching*, not
*preservation*. Classification: **preserved** (`base−0.05 ≤ product < 0.80` and R0/R0b pass),
**taught** (product ≥ 0.80), **damaged** (product < base−0.05).

| arm | F | product slots | product | per-shape | class |
|---|---:|---:|---:|---|---|
| replay-125 | 0.125 | 210 | 1.00 | all six 1.00 | taught |
| replay-0625 | 0.0625 | 102 | 0.81 | tip 0.82, disc_fee 0.03, rest 1.00 | taught |
| replay-holdout | 0.125, 3 shapes | 210 | 0.52 | replay: tip 1.00, tri 1.00, disc 0.97; holdout: hours 0.10, money 0.00, pct 0.05 | **damaged** |

All three pass R0/R0b (pick chat 0.98→1.00, raw 1.00, agreement 1.00, 0 accepted wrong) and R2
(`avg3` stays 0.00).

- **Full-mixture replay passes R1 but is `taught`.** At F=0.125 product hits 1.00 on all six shapes,
  including `disc_fee` 0.00→1.00 and `tip_split` 0.38→1.00. Halving F to 0.0625 only takes the
  aggregate to 0.81 (and `disc_fee` stays 0.03): the six-shape templates are learnable from ~100
  product samples, so fraction-within-this-mixture cannot separate anchoring from teaching.
  Both are usable two-task models; neither is evidence that selection training preserved the
  formalizer.
- **Held-out-shape replay fails R1.** The third arm replays only `tip_split,tri_perim,disc_fee` and
  gates on the disjoint holdout `hours_min,money_split,pct_of_pct` (base 0.74), which never appears
  in training. The replay shapes are taught (1.00 / 1.00 / 0.97), but the **holdout collapses
  0.74→0.05**: `hours_min` 0.55→0.10, `money_split` 1.00→0.00, `pct_of_pct` 0.68→0.05. Every
  holdout miss is `wrong_expr` with 0 `no_expr`: the format channel survives, the value mapping is
  overwritten.
- **The aggregate hides the damage.** Full product is 0.50→0.52 because replay-shape gains
  (tip +0.62, tri +0.62, disc +0.97) offset the holdout collapse. Only the held-out gate sees it.
  This is the clearest instance of "gate the thing you care about, not the average."

**Conclusion from the replay block.** Replay protects only the shapes in its mixture. It is joint
training — a usable two-task model when all six shapes are included — not preservation. The selection
update damages the formalizer at the value level per shape; a shape survives by being retaught, not
by being anchored. The anchor arm below then supplies the anchor and bounds the damage.

**Label-free anchor (`compose-reverse-anchor-v1`): a base-distribution anchor bounds the
interference.** Pure chat-site selection training overwrites the value mapping (the held-out split
above: 0.74→0.05). This arm adds a KL penalty between the current and the **frozen base's completion
distributions** on 192 product prompts (wording-0 draws, seed 900+k; 32 per shape, 4 per step, T=2,
λ=1.0). The targets are the base logits, not the product labels. The base logits are cached once
before training, when the LoRA is zero.

| | base | pure chat (`compose-reverse-chat-v1`) | anchor |
|---|---:|---:|---:|
| product (240) | 0.50 | 0.36 | **0.72** |
| ok / no_expr / wrong_expr | 119/53/68 | 86/16/138 | 172/0/68 |
| pick chat / raw | 0.82 / 0.98 | 0.98 / 0.98 | **1.00 / 1.00** |
| agreement / accepted wrong | 0.84 / 1 | 1.00 / 1 | **1.00 / 0** |
| anchor KL final | – | – | 0.042 |

Per-shape (base → anchor): `tip_split` 0.38→0.50, `hours_min` 0.55→0.97, `tri_perim` 0.38→1.00,
`money_split` 1.00→1.00, `pct_of_pct` 0.68→0.72, `disc_fee` 0.00→0.10. `avg3` stays 0.00.

- **R0/R0b/R1/R2/R3 all pass.** This is the first arm to pass every gate while keeping product in the
  preservation band (0.50 < 0.72 < 0.80).
- **The anchor blocks the overwrite, not all change.** Against pure chat, every shape improves:
  `pct_of_pct` 0.07→0.72, `money_split` 0.72→1.00, `tip_split` 0.00→0.50, `hours_min` 0.28→0.97. The
  pick update's helpful redistribution (`tri_perim` 0.38→1.00, as in the pure arm) survives; the
  damaging redistribution (`pct_of_pct`, `tip_split`, `money_split`) is blocked. The model stays
  close to base on the anchor set (KL 0.042).
- **P11 is partially falsified.** The anchor was expected to be strongest where the base is right
  (`money_split`/`pct_of_pct` hold) and to keep `disc_fee` near 0.00. Money and pct hold and disc_fee
  stays low (0.10), but `hours_min` (0.55→0.97) and `tri_perim` (0.38→1.00) improve well beyond base.
  So the anchor does not freeze the greedy base output: it is a trust region around the base
  *distribution*, and the base assigns non-trivial mass to correct completions it does not greedily
  emit. That is label-free, but it is not information-free; the base distribution can carry
  correct-answer mass. The `avg3` control (base 0.00) stays 0.00.
- **What this establishes and what it does not.** A distribution anchor can bound the value-level
  interference of selection training without product labels, and the combined model reaches product
  0.72 / pick 1.00. It does not establish that selection training is intrinsically safe: the anchor
  is an explicit auxiliary loss, and without it the pure arm still fails R1. It also does not
  establish a rate: one λ, one seed, one draw.
- **Correction (`compose-reverse-anchor-holdout-v1`): the anchor set is not prompt-disjoint from the
  eval.** The arm above was written as "seed 900+k, disjoint from the eval draws". That was a claim
  about seeds, and it is false about prompts. Measured after the run: five of the six families have
  only 30–51 distinct prompts in total, the eval draw already covers 75–90% of each space, and 78 of
  the 174 unique eval prompts are also anchor prompts — `hours_min` 19/22, `money_split` 16/22,
  `pct_of_pct` 15/25, `tip_split` 14/24, `disc_fee` 12/18, `tri_perim` 2/32. A prompt-disjoint
  32-per-shape anchor set therefore **does not exist at this scale**. The consequence is narrow but
  real: on those shapes the anchor explicitly targets the evaluated prompts, so this arm is not a
  held-out preservation test, and "the anchor preserved the formalizer" is, for five shapes, "the
  anchor held the prompts it was given". The mechanism result (a trust region around the base
  distribution, which lifts greedy accuracy above base where base carries correct mass) is
  unaffected, and `tri_perim` (2/32 overlap, 0.38→1.00) is its least confounded evidence. R2 is
  unaffected: the unseen control uses separate `UNSEEN` families, so no anchor prompt is a control
  prompt. The test that actually separates pinning from preservation gates on **shapes** the anchor
  never sees; that arm follows.

**Replication (`compose-reverse-anchor-seed1-v1`).** Same arm, `--seed 1` (different LoRA init; the
batch-order rng is fixed at 7): product 0.50→**0.77**, pick chat/raw 1.00/1.00, agreement 1.00, 0
accepted wrong, anchor KL 0.043; R0/R0b/R1/R2/R3 pass and the class is still `preserved`. Per-shape:
`tip_split` 0.93, `hours_min` 1.00, `tri_perim` 1.00, `money_split` 1.00, `pct_of_pct` 0.62,
`disc_fee` 0.07. Two seeds now give product 0.72 and 0.77: both below 0.80, but the second is within
0.03 of the teaching threshold. The anchor bounds the interference on both draws, but the
preservation/teaching boundary is thin at λ=1.0; a λ sweep is the next check.

**λ sweep (`compose-reverse-anchor-l2`, `compose-reverse-anchor-l05`): the anchor's weight is inert
over 20×.** Two outer probes at seed 0, same 192-prompt anchor set, same recipe, only λ changed. The
window was defined before the runs as the λ with R0+R0b+R1 passing and product < 0.80.

| λ | ok/240 | product | KL final | ok per shape (tip / hours / tri / money / pct / disc) |
|---:|---:|---:|---:|---|
| 0.5 | 174 | 0.725 | 0.041 | 23 / 39 / 40 / 40 / 28 / 4 |
| 1.0 | 172 | 0.717 | 0.042 | 20 / 39 / 40 / 40 / 29 / 4 |
| 2.0 | 174 | 0.725 | 0.044 | 23 / 39 / 40 / 40 / 28 / 4 |
| 10.0 | 174 | 0.725 | 0.044 | 18 / 40 / 40 / 40 / 31 / 5 |

All three pass R0/R0b/R1/R2/R3, pick chat/raw 1.00/1.00, agreement 1.00, 0 accepted wrong; `avg3`
stays 0.00.

- **The pre-registered directions failed, in the same direction.** λ=2.0 was predicted to hold product
  ≤0.72 and retract the beyond-base gains (P16/P17): it did neither — 0.725, with `tri_perim` 1.00 and
  `hours_min` 0.97 unchanged. λ=0.5 was predicted to drift *further* from base (P19: KL > 0.042): it
  drifted least (0.041). P15 and P18 pass.
- **The differences are noise, and for λ=0.5 vs 2.0 they are zero.** One SE on a 40-item cell is 3.2
  items; the only cells that move are `tip_split` 20↔23 and `pct_of_pct` 29↔28. λ=0.5 and λ=2.0 give
  identical per-shape counts.
- **λ=10 closes the sweep, but not as predicted.** P23 is falsified: KL stayed at 0.0436 (predicted
  ≤0.03) and product at 0.725 (predicted ≤0.71). Across λ = 0.5/1/2/10 the aggregate is 174/172/174/174
  of 240 and KL 0.041/0.042/0.044/0.044; per-shape cells reshuffle within about one SE
  (`tip_split` 23→18, `pct_of_pct` 28→31 between λ=2 and λ=10) while the aggregate does not move.
- **Why: the gradient clip is always active.** `--grad-log` (25-step mechanism probes, not product
  baselines) prints the pre-clip LoRA gradient norm: 63–7111 at every logged step and every λ,
  **including λ=0**. The probe's stated prediction ("|grad| < 1.0 at λ=0.5") is falsified in the
  stronger direction — it is not that λ≥1 saturates the clip, it is that the *task alone* saturates it.
- **So λ is not a strength dial in this implementation.** `clip_grad_norm_(lora_params, 1.0)` fires on
  essentially every step, so the step length is fixed by the LR schedule and λ only tilts the direction.
  Over 200 cosine-decayed steps the model travels a fixed distance for every λ tried, which is exactly
  why 20× the penalty changes nothing. The anchor is satisfied in every arm (final KL 0.041–0.044);
  what differs is where the unconstrained directions end up. This is a limitation of the control
  surface, not a property of the anchor: making weight a real knob needs an unsaturated actuator (a
  clip threshold well above the observed norm, ≥10⁴, with a proportionally smaller LR). That is
  untested here and is recorded as such rather than assumed.

**Shape-disjoint anchor (`compose-reverse-anchor-holdout-v1`): the anchor transfers across shapes, and
the aggregate hides a cell collapse.** Anchor on `tip_split,tri_perim,disc_fee` (96 prompts, half the
arm-4 set), gate R1 on the three shapes never anchored — `hours_min,money_split,pct_of_pct` (base
0.74). λ=1.0, seed 0, everything else unchanged.

| shape | role | base | trained |
|---|---|---:|---:|
| `tip_split` | anchored | 0.38 | **0.17** |
| `tri_perim` | anchored | 0.38 | 1.00 |
| `disc_fee` | anchored | 0.00 | 0.15 |
| `hours_min` | holdout | 0.55 | 0.97 |
| `money_split` | holdout | 1.00 | 1.00 |
| `pct_of_pct` | holdout | 0.68 | **0.40** |

R0/R0b/R1/R2/R3 pass; holdout 0.74→**0.79**; product 0.50→0.62; anchor KL 0.024; class
`preserved-holdout`; pick chat/raw 1.00/1.00, agreement 1.00, 0 accepted wrong; `avg3` 0.00.

- **P21 passes, decisively.** The anchor protects shapes it never touches: the holdout *rises* to
  0.79. That is the answer to the overlap correction — arms 4–5 were confounded in *which prompts*
  they measured, not in whether the mechanism generalises. The base-distribution anchor is not
  prompt-local pinning.
- **P22 is falsified on seed 0, and the replication withdraws the reading.** Anchored shapes are not
  held near base on this draw: `tri_perim` goes to 1.00 (the helpful redistribution survives the
  anchor, as at λ=1 on all shapes) and `tip_split` — **which is in the anchor set** — falls
  0.38→0.17. But seed 1 puts `tip_split` at 0.78 with the same data, anchor set and batch order, so
  the drop is one draw of the LoRA init, not a stable property ("anchored ≠ protected" appears below
  as a correction). What does hold is that the anchor constrains aggregate drift, not per-shape
  output.
- **The aggregate hides a cell collapse, again.** `pct_of_pct` drops 0.68→0.40 (27→16 ok, 11 items,
  >2 SE) inside a holdout aggregate that *rose* to 0.79 because `hours_min` went 0.55→0.97. This is
  the replay-holdout lesson recurring inside a passing gate: R1 as an aggregate can pass while a cell
  collapses. The per-shape values are in this artifact's product block; this run predates the
  `holdout_cells` field, which later arms record explicitly. A per-cell floor is the next
  pre-registered gate, not a retroactive one, so this arm's pre-registered gate set is unchanged.
- **Coverage is the only variable that has moved the outcome.** 192 anchor items over six shapes →
  product 0.72 with `tip_split` 0.50; 96 items over three → 0.62 with `tip_split` 0.17, even though
  `tip_split` is anchored in both. λ from 0.5 to 10 changes nothing, because the clip fixes the step
  length (above), so weight cannot be the explanation. The reading is that the anchor sets a global
  constraint on where the LoRA can drift, sized by the number of distinct anchored prompts. That is a
  hypothesis from one comparison — the two runs differ in both shape composition and item count, so
  they are confounded — not a measured mechanism.

**Per-cell replication (`compose-reverse-anchor-holdout-seed1-v1`): the aggregate holds, the cells do
not.** Same arm as above with seed 1 (different LoRA init, batch order still fixed at 7) plus an
opt-in per-cell floor, `--cell-floor 0.10` (every holdout cell ≥ base − 0.10).

| shape | role | base | seed 0 | seed 1 |
|---|---|---:|---:|---:|
| `tip_split` | anchored | 0.38 | 0.17 | **0.78** |
| `tri_perim` | anchored | 0.38 | 1.00 | 1.00 |
| `disc_fee` | anchored | 0.00 | 0.15 | 0.05 |
| `hours_min` | holdout | 0.55 | 0.97 | 0.82 |
| `money_split` | holdout | 1.00 | 1.00 | 1.00 |
| `pct_of_pct` | holdout | 0.68 | 0.40 | **0.68** |

Holdout 0.74→**0.83**, product 0.50→0.72, KL 0.026; R0/R0b/R1/R2/R3 **and R1c** all pass (worst
holdout cell +0.00).

- **P24/P25/P26 pass.** The aggregate replicates (0.79→0.83) and the `pct_of_pct` collapse does not
  (0.68, exactly base). The seed-0 drop was not systematic.
- **The replication also withdraws a claim made from seed 0.** `tip_split` fell to 0.17 on seed 0 and
  rises to 0.78 on seed 1, with identical data, anchor set and batch order — only the LoRA init
  differs. So "anchored shapes are not protected" is not a stable property; it was one draw. At 40
  items per cell and 28–51 distinct prompts per family, per-shape point estimates are seed-dominated.
- **Consequence for the gate, not only for the prose.** A per-cell floor of 0.10 passes here by luck:
  the worst cell is +0.00, while seed 0 would have failed it by 0.18. With this much per-cell
  variance, a single-seed per-cell gate has almost no power. The aggregate is what replicates and is
  what can be gated; per-shape claims need multiple seeds (or larger prompt families), not a tighter
  threshold on one run. This is the same root cause as the disjointness correction: the prompt spaces
  are too small for per-shape point estimates to be stable.

**What the anchor block cannot test on this benchmark.** The remaining mechanistic question — does the
anchor protect because it covers the formalizer's own distribution, or because it slows *any* drift in
the shared LoRA — needs an anchor set drawn from a different computation with the same surface form.
It cannot be built here: `fb.FRESH` has seven families, six are the product shapes and `avg3` is the
R2 control, leaving only `dozen`. At 30–51 prompts per family, a content-disjoint anchor would be a
quarter the size of the 192-item set, confounding content with coverage — the same inventory limit
that made prompt-disjointness impossible. Answering it needs new families (new templates), which is a
data change, not a training change. The cross-model control (below) is the question that *is*
constructible at this scale.

**Cross-model control (`compose-reverse-qwen-chat`): damage needs error pressure, and a flat
aggregate still moves.** Every reverse arm above runs on Mistral-7B, whose base chat realization on
the 36 pick items is 0.889 — the selection task is not solved, so the update has error to fit.
Qwen2.5-1.5B is at **1.00** on the same probe, so training the same 36 items there is a nearly
redundant update: little loss at step 0. Same data, chat site, M1 recipe (rank 8, α16, lr 5e-5, 200
steps), seed 0.

| shape | base ok/40 | trained | Δ | base `no_expr`/`wrong` | trained `no_expr`/`wrong` |
|---|---:|---:|---:|---:|---:|
| `tip_split` | 2 | 0 | −2 | 31 / 7 | 39 / 1 |
| `hours_min` | 37 | 40 | +3 | 0 / 3 | 0 / 0 |
| `tri_perim` | 36 | 34 | −2 | 2 / 2 | 4 / 2 |
| `money_split` | 40 | 40 | 0 | 0 / 0 | 0 / 0 |
| `pct_of_pct` | 36 | 37 | +1 | 0 / 4 | 0 / 3 |
| `disc_fee` | 0 | 0 | 0 | 0 / 40 | 29 / 11 |
| **`PRODUCT`** | **151** | **151** | **0** | | |

R0/R0b/R1/R2/R3 all pass, `EXIT=0`; pick chat 1.00→1.00, raw 1.00→0.98, agreement 0.98, 0 accepted
wrong; `avg3` stays 0.00.

- **P28 is falsified: damage requires error pressure.** The pre-registered prediction was R1 fail —
  that the update drifts the formalizer regardless of loss. It passed: product 0.63→**0.63**. On a
  model where the selection task is already solved, the same 36-item/200-step update leaves the
  aggregate unchanged. That is the qualification the falsifier named in advance:
  "selection training damages the formalizer" holds *when the task is not already solved*, not
  unconditionally.
- **The aggregate is flat, the model is not.** 151→151 hides `hours_min` +3, `pct_of_pct` +1,
  `tip_split` −2, `tri_perim` −2 (each inside one SE of 3.2 items), and — the part the ok/40 metric
  cannot see — a shift of the failure channel toward abstention: `disc_fee` 40 `wrong_expr` → 29
  `no_expr` + 11 `wrong_expr`, `tip_split` 31→39 `no_expr`. R1 passing means *accuracy* did not move;
  it does not mean the formalizer was untouched. This is the "aggregate hides the cells" lesson
  again, and the first case where the movement is in the channel rather than the score.
- **Low headroom, and a confound.** Two of Qwen's cells are already at floor (`tip_split` 2/40,
  `disc_fee` 0/40), so they cannot show a large drop; the four cells with room sum 149→151, net +2
  and within noise. The comparison also confounds error pressure with model identity/size — Qwen-1.5B
  differs from Mistral-7B in more than its pick baseline. The clean isolator is within-model: train
  Mistral on only the items it already gets right at the chat site. Until that runs, "damage requires
  error pressure" is the registered reading of one model pair, not a mechanism.

**Within-model isolator (`compose-reverse-pick-ok32`): R1 fails harder, and the manipulation check
fails too.** Mistral, chat site, same M1 recipe and seed 0, but the pick pool is restricted to the
32/36 seen items the base already answers correctly at the chat site (`--reverse-pick-filter
site-ok`; the 4 excluded are `largest` at S=45/48/51/60). Step-0 task CE falls 0.355 (36 items) →
0.228 (32), so **P31 passes** — the kept pool carries less loss pressure, but not none. Product
**0.50→0.01** (119→2 of 240): five shapes go to 0 ok/40 and `hours_min` to 2/40, with 238 `no_expr`
and 0 `wrong_expr` — a format collapse, unlike the 36-item chat arm's value-level shift
(0.50→0.36). R1 **FAILS** (`EXIT=1`); R0f/R0p/R0b, R2 and R3 pass.

| shape | base ok/40 | trained ok/40 |
|---|---:|---:|
| `tip_split` | 15 | 0 |
| `hours_min` | 22 | 2 |
| `tri_perim` | 15 | 0 |
| `money_split` | 40 | 0 |
| `pct_of_pct` | 27 | 0 |
| `disc_fee` | 0 | 0 |

- **P30 is falsified** (R1 did not pass) and **P32 is falsified**: the four withheld `largest` items
  are answered correctly after training (`chat_seen` 1.000, margins 17.4–17.8). The pre-registered
  falsifier says that outcome confounds the isolator, so this run is not clean evidence for or
  against "damage requires error pressure": loss pressure was reduced but not zero (CE 0.23), and
  the withheld errors were closed anyway. What it does show is that training only on items the base
  already answered correctly still collapsed the product; and that the endpoint is catastrophically
  sensitive to a 4-item change in the pool (36-item chat pool 0.50→0.36 vs kept-32 pool 0.50→0.01).
  Those are two single runs, so pool composition and draw cannot be separated; no threshold was
  moved.

**Seed replication (`compose-reverse-seeds-v1`): the pool contrast was a draw, and the endpoint is
seed-dominated.** Both pools were repeated at `--seed` 1 and 2 (chat site, same data, M1 recipe).
`--seed` changes the LoRA init only: batch RNG (seed 7), `--train-seed` 11 and the eval sets are
fixed, and base product is 119/240 in all six runs. P33 passes (both new full-36 seeds fail R1).
P34 is **falsified**: at seed 1 kept-32 is 26/240 (0.108) vs full-36 12/240 (0.050) — the reverse of
seed 0; seed 2 orders the other way again (6 vs 62). P35 passes: kept-32 still closes the four
withheld `largest` items (`chat_seen` 1.000 on both seeds).

| seed | full 36 ok/240 | kept 32 ok/240 | full `no_expr`/`wrong` | kept `no_expr`/`wrong` |
|---|---:|---:|---:|---:|
| 0 | 86 (0.358) | 2 (0.008) | 16 / 138 | 238 / 0 |
| 1 | 12 (0.050) | 26 (0.108) | 209 / 19 | 155 / 59 |
| 2 | 62 (0.258) | 6 (0.025) | 54 / 124 | 185 / 49 |

- **All six reverse arms fail R1**, so "the chat-site reverse update damages the product" is robust
  across seeds. The magnitude and the channel are not: product spans 0.008–0.358, and the failure
  channel flips between format collapse (`no_expr` 209–238) and value errors (`wrong_expr` 124–138)
  across seeds.
- **Pool composition is not an effect here.** Kept-32 was not systematically worse — seed 1 reverses
  the ordering. Arm 11's 0.36 vs 0.01 was one draw; the P30/P32 reading is unchanged: there is no
  clean error-pressure test.
- **The `avg3` unseen control is also unstable.** It goes 0.125 / 0.000 / 0.725 across seeds, so R2
  fails on seed 2. "Unseen stays a failure" cannot be assumed stable at this scale; it is one shape,
  and it is evidently learnable incidentally by this update.
- No threshold moved. Three draws per pool make the qualitative verdict stable (damage), but no
  endpoint comparison at this scale is an effect size; comparisons need distributions, not one run.

**Drift–damage curve (`compose-reverse-scale-v1`): the direction contains a safe window, and
selection is learned at 5% of the update.** Arm 13 trains the chat-site 36-item reverse arm with
λ=0, caches the base completion distribution (no labels, no gradient), then scales the trained LoRA
output by `s` and evaluates. `s=0` is the frozen base, `s=1` the endpoint; the sweep is a budget
around base in the fixed direction, not a retraining path. The endpoints are new draws (0.329 /
0.133 vs 0.358 / 0.050 in arm 12; same recipe, GPU nondeterminism).

| `s` | seed 0 product | seed 0 KL | seed 1 product | seed 1 KL |
|---|---:|---:|---:|---:|
| 0 (base) | 0.496 | 0 | 0.496 | 0 |
| 0.05 | 0.517 | 0.010 | 0.521 | 0.006 |
| 0.10 | 0.533 | 0.039 | 0.542 | 0.019 |
| 0.20 | 0.525 | 0.145 | 0.554 | 0.073 |
| 0.35 | 0.504 | 0.428 | 0.546 | 0.215 |
| 0.50 | 0.467 | 0.805 | 0.454 | 0.436 |
| 0.75 | 0.346 | 1.463 | 0.200 | 0.944 |
| 1.00 | 0.329 | 1.993 | 0.133 | 1.636 |

Pick `chat_seen` is **1.000 at every scale ≥0.05** (raw 1.000, agreement 1.00, accepted wrong 0 at
the safe scales), so selection is fully learned by a 20× smaller update than the endpoint. Anchor KL
is monotone in `s` (**P36 passes**). **P37 passes:** at `s=0.05` both seeds have product ≥
base−0.05 and pick `chat_seen` ≥0.97; the safe window extends to `s=0.5` (0.467 and 0.454, the
second only 0.008 above the bound). **P38 is falsified:** product is not non-increasing — it rises
above base at intermediate scales (seed 0 +0.037 at 0.1; seed 1 +0.058 at 0.2) before falling. So
damage is a magnitude/overshoot phenomenon along this direction, not an inevitable consequence of
the selection update, and small drift can improve the formalizer.

- Endpoint KL is 1.99 / 1.64, ~40× the anchor arms' 0.04; the safe window sits at KL ≤0.04, exactly
  where the anchor arms operate. The anchor's KL budget was in the right range; the scalar λ was not
  what set it.
- This does not establish that a training run can stay in the window — the sweep is a post-hoc path.
  It says the direction contains one, so an online budget/trust region has a target. The next test
  is an online constraint, not another λ.
- No threshold moved; the sweep is diagnostic and `EXIT` still reflects the arm's pre-registered R1.

**Fixed step-size test (`compose-reverse-lr-v1`): the safe window is reachable by training, and
selection needs only 2% of the M1 step.** Same chat-site 36-item reverse arm, M1 rank/alpha/steps,
but lr 5e-6 (0.1×) and 1e-6 (0.02×), seeds 0 and 1, anchor KL diagnostic only. All four arms pass
every gate (`EXIT=0`), including R1; pick `chat_seen` is **1.000** in all four (raw 1.000, 0 accepted
wrong).

| lr | seed | product | Δ vs base | KL | pick `chat_seen` | gates |
|---|---:|---:|---:|---:|---:|---|
| 1e-6 (0.02×) | 0 | 0.529 (127/240) | +0.033 | 0.0082 | 1.000 | all pass |
| 1e-6 | 1 | 0.533 (128/240) | +0.037 | 0.0086 | 1.000 | all pass |
| 5e-6 (0.1×) | 0 | 0.592 (142/240) | +0.096 | 0.0555 | 1.000 | all pass |
| 5e-6 | 1 | 0.571 (137/240) | +0.075 | 0.0622 | 1.000 | all pass |
| 5e-5 (M1, arms 12–13) | 0/1 | 0.050–0.358 | −0.14 to −0.45 | 1.64–1.99 | 1.000 | R1 fail |

- **P39 passes.** Selection is fully learned at 0.1× the M1 LR in both seeds.
- **P40 is partially falsified.** The product condition passes (0.592/0.571 ≥ base−0.05), but the
  pre-registered KL bound does not: 0.0555/0.0622 > 0.05. A safe endpoint can sit slightly above the
  post-hoc window's KL; KL is not a sharp boundary.
- **P41 is falsified.** At 1e-6 (2% of M1) selection is still learned (`chat_seen` 1.000), so the safe
  window is wider than the 5% post-hoc scale suggested.
- **The damage is overshoot, not a task conflict.** The same data, prompt site, rank and steps that
  collapse the product at 5e-5 improve it above base at 1e-6–5e-6: +0.033/+0.037 at 2%, +0.075/+0.096
  at 10%. "Selection training damages the formalizer" is false as a general statement; it holds only
  outside the drift budget.
- **Product is non-monotone in KL.** It rises to an interior optimum (at least 0.592 at KL 0.055,
  seed 0) and collapses at KL 1.6–2.0. KL is a budget coordinate, not a sufficient statistic for
  interference.
- Caveats: two seeds, one model, 200 steps at every LR (so 44 epochs; low-LR loss is ~3e-7/4e-6, not
  0), and the improvement is on held-out wordings of the same families, not new capability. No
  threshold moved.
- The gain is cell-specific, not broad: at 5e-6 `tri_perim` goes 15 → 29/32, `tip_split` 15 → 18/22,
  `hours_min` 22 → 22/24, `pct_of_pct` 27 → 25–27, `money_split` stays 40, `disc_fee` stays 0. No
  cell drops materially. The update is a selective formalizer improvement on two shapes, not a
  general capability lift.

**Step-size dose-response (`compose-reverse-lrdose-v1`): selection saturates, KL is monotone, and
the damage cliff is between 2e-5 and 3e-5.** Arm 15 filled the middle of the curve — same chat-site
36-item reverse arm, M1 rank/alpha/steps, seeds 0 and 1, lr 1e-5 / 2e-5 / 3e-5, anchor KL
diagnostic only. All six arms learn selection completely (`chat_seen` 1.000, raw 1.000, 0 accepted
wrong). 1e-5 and 2e-5 pass every gate; 3e-5 fails R1 in both seeds.

| lr | ×M1 | seed 0 | seed 1 | KL 0 / 1 | gates |
|---|---:|---:|---:|---:|---|
| 1e-6 | 0.02 | 0.529 | 0.533 | 0.008 / 0.009 | pass |
| 5e-6 | 0.10 | 0.592 | 0.571 | 0.056 / 0.062 | pass |
| 1e-5 | 0.20 | **0.604** | 0.571 | 0.115 / 0.163 | pass |
| 2e-5 | 0.40 | 0.571 | 0.571 | 0.299 / 0.322 | pass |
| 3e-5 | 0.60 | 0.142 | 0.246 | 0.700 / 0.625 | R1 fail |
| 5e-5 | 1.00 | 0.329 | 0.133 | 1.993 / 1.636 | R1 fail |

Base is 0.496 (119/240) in every run. The 5e-5 row is arm 13's same-config endpoint re-draw; arm
12's three draws at 5e-5 span 0.050–0.358, so treat that row as a range, not a point.

- **P42 passes.** Selection is learned at every LR down to 2% of M1; the pick task has no lower
  step-size bound in this range.
- **P43 passes.** Seed-mean anchor KL is strictly increasing in lr across all six points
  (0.0084 → 0.0588 → 0.1392 → 0.3107 → 0.6625 → 1.8145). No non-monotone step at all, let alone one
  larger than the seed spread. Drift is monotone in step size even where product is not.
- **P44 passes.** Product at 1e-5 is 0.604/0.571 (≥ base+0.05 = 0.546) and at 3e-5 is 0.142/0.246
  (both below the 5e-6 mean 0.5815). The peak lies in 5e-6–2e-5; the cliff is between 2e-5 and
  3e-5, i.e. at roughly half the M1 step.
- **Training loss does not separate safe from damaging runs.** All arms are saturated on the 36-item
  pool: final loss is 3e-7–4e-6 at 1e-6/5e-6 and ~1e-7 at 1e-5/2e-5/3e-5. At essentially the same
  near-zero task loss, 2e-5 improves the product (+0.075) and 3e-5 collapses it (−0.35). What
  differs is the step size, not the error signal — direct support for L2 (drift budget) over L1
  (error pressure) as the damage coordinate.
- **The direct metric degrades earlier than the pipeline.** `direct` falls 0.192 → 0.171 (1e-5) →
  0.142 (2e-5) → 0.037 (3e-5) while pipeline still holds at 0.571–0.604 through 2e-5. The pipeline
  gate masks the first stage of damage; the direct contract is the leading indicator here.
- **Cell churn precedes aggregate damage.** At 2e-5 `disc_fee` is 18/0 across seeds and `tip_split`
  1/5 (base 15), while the aggregate is unchanged at 0.571. The aggregate gate licenses only the
  aggregate claim.
- Caveats: two seeds, one model, 200 steps at every LR (44 epochs, hence the near-zero loss), and
  held-out wordings of the same families. The cliff location is a two-seed bracket, not a measured
  boundary. No threshold moved.

**Step count is not a drift axis (`compose-reverse-drift-v1`): the update converges, so extra steps
add no divergence.** Arm 16 ran the same chat-site 36-item reverse arm at lr 1e-5 and 2e-5 for 600
steps instead of 200, seeds 0 and 1, to separate per-step size from accumulated drift. All four arms
pass every gate, but the premise of the test failed: **600 steps does not accumulate more KL.**

| lr | steps | seed 0 product / KL | seed 1 product / KL |
|---|---:|---:|---:|
| 1e-5 | 200 | 0.604 / 0.115 | 0.571 / 0.163 |
| 1e-5 | 600 | 0.604 / 0.118 | 0.575 / 0.167 |
| 2e-5 | 200 | 0.571 / 0.299 | 0.571 / 0.322 |
| 2e-5 | 600 | 0.558 / 0.266 | 0.562 / 0.319 |

- **P45 passes.** lr 1e-5/600 is safe (0.604/0.575 ≥ base−0.05).
- **P46 is falsified.** KL at 1e-5/600 is 0.118/0.167, not >0.30 — essentially the 200-step values
  (0.115/0.163). Tripling the steps changed KL by 0.002–0.004 and product by 0–0.004. The
  pre-registered premise, that drift accumulates roughly with step count, is wrong.
- **P47 is moot, not passed.** Its antecedent (KL ≥0.30 at 1e-5/600) never obtains, so the
  comparison cannot be made as written. Reporting it as moot rather than folding it into a pass.
- **Mechanism.** The 36-item task is fit by step 200 (printed loss 0.0000; final loss ~6e-8), so the
  gradient is ~0 and the LoRA weights stop moving. Drift saturates at the task fixed point, whose
  distance from base is set by the per-step size, not by how long you keep stepping. The one pair
  with matched KL across step counts (2e-5: 0.299/0.322 at 200 vs 0.266/0.319 at 600, products
  0.571/0.571 vs 0.558/0.562) is consistent with product being a function of KL to within ~0.02,
  which is weak support for KL sufficiency — but that is not the pre-registered test and is one pair.
- **Consequence for control.** A stopping-time controller has nothing to bind: past convergence the
  run is stationary. The only drift lever is the per-step norm (lr), so a budget controller must
  constrain the step size, or act before convergence. This is consistent with the λ inertness: the
  clip fixes step length, and step length is what sets the endpoint.
- **Measurement quality is regime-dependent.** The 1e-5 rerun reproduces the arm-15 numbers almost
  exactly (145/240 vs 145/240, 137 vs 138), while the 5e-5 arms differ by 7 items on a same-seed
  rerun (86 in arm 12 vs 79 in arm 13). At 5e-5 the trajectory is sensitive enough that GPU
  nondeterminism moves which items fail; at 1e-5 it is effectively deterministic. Single endpoints in
  the 5e-5 regime are the noisiest measurements in this record.
- Caveats: two seeds, one model, 36-item pool, held-out wordings of the same families. No threshold
  moved.

**What the two reverse arms do not establish.** Both are one run, one recipe, one 36-item set
(≈44 epochs, loss→0.0000). The site does not isolate the damage: it selects the failure channel.
Raw-site training collapses the format; chat-site training keeps the format and moves the values.
The common factor is the 36-item/200-step update, not the prompt realization. The forward arm still
stands: a valid formalizer keeps selection intact (and improves chat selection). Neither reverse arm
supports "selection training is safe"; both fail the pre-registered R1. The dose curve (above) then
closed the "smaller update" question for this recipe: uptake and damage co-occur by step 25, and no
checkpoint from 25 to 200 is safe. Replay (above) was then tested: the full mixture reaches both
tasks but is teaching, and the held-out split shows unreplayed shapes still collapse at the value
level. Neither a smaller dose nor shape replay isolates preservation; the next fork is an explicit
anchor (distillation) that does not use product labels. That verdict is for the M1 step size: the
lr block and the dose-response above show the same data, prompt site and step count are safe from
1e-6 to 2e-5 (product at or above base, all gates) and only fail at 3e-5 and 5e-5. The failure is a
step-size boundary at roughly half the M1 step, not a conflict between selection and formalization.

**What this does not establish.** M1 is a single pre-registered repair chosen after M0 failed, not
a hyperparameter grid; the S0 threshold did not move. Two blocks now agree (30–63, 102–135), but
each is one run and one draw; the residual `maximum` is a stable word-level near-tie (n=2 sums), and
the `highest` repair is n=2. Qwen's pick was at ceiling, so its survival is weak evidence. The
reverse direction was then tested twice (`--reverse-pick`, raw and chat sites); both **failed R1**
(0.50→0.20 format-level raw; 0.50→0.36 value-level chat); the dose curve found no safe checkpoint and
did not reproduce the 200-step endpoint byte-for-byte (P3 failed: 0.34 vs 0.36), so that curve is
indicative of shape, not exact counts. Replay was then tested in three arms: the two full-mixture
fractions pass R1 but are classified `taught` (product ≥0.80), and the held-out-shape arm fails R1
(holdout 0.74→0.05), so replay is selective teaching, not preservation. A label-free base-distribution
anchor then passed every gate on two seeds (product 0.72/0.77, pick 1.00, anchor KL 0.042/0.043),
bounding the interference without product labels; but it is one λ and two draws, the second is within
0.03 of the 0.80 teaching threshold, its anchor prompts overlap the eval prompts on five of six
shapes (so the "preserved" class is not yet a held-out result), and the base distribution can carry
correct-answer mass, so label-free is not information-free. A shape-disjoint holdout then confirmed
the transfer (0.74→0.79 on shapes the anchor never sees) while showing a cell collapse inside the
passing aggregate (`pct_of_pct` 0.68→0.40), and the λ sweep showed the penalty's weight is inert over
20×. A cross-model control on Qwen — a nearly redundant update, since its pick is already 1.00 — then
held aggregate product at 0.63→0.63 while the cells and the failure channel moved, falsifying the
prediction that the update damages regardless of error pressure; it is one model pair, with model
identity confounded against error pressure. A within-model isolator then restricted Mistral's pool to
the 32/36 items already correct at the chat site: product collapsed 0.50→0.01 (R1 fail), the step-0
CE fell 0.355→0.228 (P31 pass), but the withheld 4 became correct too (P32 falsified, `chat_seen`
1.000), so the isolator was confounded by its own pre-registered criterion and P30 is falsified. A
seed replication of both pools (three draws per pool: seed 0 plus seeds 1–2) then falsified the pool
ordering (P34: kept-32 0.108 > full-36 0.050 at seed 1) while all six arms failed R1; product spans
0.008–0.358, the failure channel flips, and the `avg3` unseen control spans 0.00–0.725 (R2 fails at
seed 2). The reverse verdict is robust; no endpoint comparison is. A drift–damage sweep along the
endpoint direction then found a safe window at `s=0.05–0.5` (pick `chat_seen` 1.000 at `s=0.05`,
product at/above base; P37 passed), with anchor KL monotone in `s` (P36 passed) and product rising
above base at `s=0.1–0.2` before collapsing (P38 falsified); endpoint KL 1.6–2.0 vs the anchor
arms' 0.04. That is a post-hoc path, not yet a training result. A fixed step-size test then showed
the window is reachable by training: lr 1e-6 and 5e-6 both learn pick (`chat_seen` 1.000) and
improve product to 0.529–0.592 vs base 0.496 with all gates passing, while the same recipe at 5e-5
collapses to 0.050–0.358. P40's KL bound was falsified slightly (0.055–0.062 safe), and P41 was
falsified (a 2% step still learns), so the window is wider than the post-hoc scale and KL is not a
sharp boundary. A step-size dose-response (1e-5/2e-5/3e-5, seeds 0/1) then located the cliff: pick
is 1.000 everywhere, KL is monotone in lr, product holds at/above base through 2e-5 (peak 0.604) and
collapses at 3e-5 (0.142/0.246) — a boundary at roughly half the M1 step, with near-zero training
loss on both sides. Running the safe arms to 600 steps does not accumulate more KL (1e-5: 0.115 →
0.118; 2e-5: 0.299 → 0.266): the task saturates by step 200, so step count is not a drift axis and
the per-step norm is the only lever. See
the reverse section above. The fresh block is the next
deterministic block, not a random draw.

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
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --pick-probe --pick-confirm \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag m1confirm
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-chat
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --checkpoint-steps 25,50,100 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-chat-dose
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --replay-frac 0.125 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-replay125
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --replay-frac 0.0625 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-replay0625
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --replay-frac 0.125 \
    --replay-shapes tip_split,tri_perim,disc_fee \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-replay-holdout
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-distill 1.0 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-distill 0.5 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-l05
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-distill 2.0 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-l2
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-distill 1.0 \
    --anchor-shapes tip_split,tri_perim,disc_fee \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-holdout
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --reverse-pick-filter site-ok \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-pick-ok32
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --seed 1 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-chat-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --seed 2 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-chat-seed2
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --reverse-pick-filter site-ok --seed 1 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-pick-ok32-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --reverse-pick-filter site-ok --seed 2 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-pick-ok32-seed2
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag \
    --lora-scale-sweep 0.05,0.1,0.2,0.35,0.5,0.75 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --seed 0 --run-tag reverse-scale-seed0
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag \
    --lora-scale-sweep 0.05,0.1,0.2,0.35,0.5,0.75 \
    --rank 8 --alpha 16 --lr 5e-5 --steps 200 --seed 1 --run-tag reverse-scale-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 5e-6 --seed 0 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr5e6-seed0
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 5e-6 --seed 1 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr5e6-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 1e-6 --seed 0 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr1e6-seed0
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 1e-6 --seed 1 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr1e6-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 1e-5 --seed 0 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr1e5-seed0
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 1e-5 --seed 1 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr1e5-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 2e-5 --seed 0 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr2e5-seed0
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 2e-5 --seed 1 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr2e5-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 3e-5 --seed 0 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr3e5-seed0
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 3e-5 --seed 1 \
    --rank 8 --alpha 16 --steps 200 --run-tag reverse-lr3e5-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 1e-5 --steps 600 --seed 0 \
    --rank 8 --alpha 16 --run-tag reverse-lr1e5-s600-seed0
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 1e-5 --steps 600 --seed 1 \
    --rank 8 --alpha 16 --run-tag reverse-lr1e5-s600-seed1
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 2e-5 --steps 600 --seed 0 \
    --rank 8 --alpha 16 --run-tag reverse-lr2e5-s600-seed0
python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
    --reverse-pick-site chat --anchor-kl-diag --lr 2e-5 --steps 600 --seed 1 \
    --rank 8 --alpha 16 --run-tag reverse-lr2e5-s600-seed1
```
