#!/usr/bin/env python3
"""Product pipeline: cover the shape distribution, formalize, execute, gate on the value.

This integrates the three measured pieces into one run:

  * coverage   the training mixture contains the shapes the product is expected to handle,
               in sibling wordings; the evaluated wording is held out.
  * formalize  the LLM emits `print(<expr>)`; it never states the answer.
  * execute    the emitted expression is evaluated exactly; the value is the only grade.

The test set is the distribution the recipe targets: six shapes, held-out wording each.
One shape the base model cannot do (`tip_split`, 0.05 in the prospective screen) is included to
show coverage *teaching*, not just preservation. `avg3` is included as an uncovered control
(base 0.00): absence is the default failure.

Lanes:
  * formalization  acceptance, measured (accuracy with a declared bound)
  * execution      exact integer arithmetic; every miss is classified as formalization.
                   Kernel exactness is carried from `frame_kernel_certify.py`, not re-tested here.

    python llm/tools/frame_product_pipeline.py --model qwen25-1.5b-instruct

--------------------------------------------------------------------------------------------------
COMPOSITION / INTERFERENCE PROBE (--pick-probe). PRE-REGISTERED IN SOURCE BEFORE THE RUN.

Question: do the selection cells move when the model is fine-tuned on the formalization contract?
The pick pipeline measures selection (referent -> class) on an unfinetuned model. A composed system
must hold both contracts in one model. This trains on the product formalization mixture (the exact
recipe above: same shapes, sibling wordings 1/2, n_train 2400, steps 400, rank 16, alpha 32,
lr 2e-4, seed 0, train_seed 11) and re-measures the pick cells on the same 44 items in the same
process. The pick prompt never appears in training, so the probe is zero-shot.

Pick probe: sums 30..63 (12 sums) -> 36 seen + 8 held-out synonyms = 44 items; raw and chat forced
decode, same first-token scoring and ANS_CUE as `frame_pick_diversity.py`. Measured: 44-item
accuracy per realization, seen/holdout split, per-family margin, upper-family AUC, and the
cross-realization agreement cells (coverage, accepted wrong).

Gates (must be able to fail):
  S0  arm valid: trained product pipeline >= 0.80 and >= base. If this fails the arm is invalid,
      not an interference result.
  I1  per-realization pick accuracy drop <= 0.05 absolute vs base (44-item).
  I2  trained diversity agreement: coverage >= 0.75 and accepted wrong <= 2/44.
  I3  cross-realization flips (raw-ok/chat-bad) do not increase: trained <= base + 1.

Predictions (derived, not blind: the base pick numbers are already recorded):
  P1  product training does not collapse selection (I1), on both realizations.
  P2  the Mistral chat upper-referent flips persist or shift, but agreement still refuses them (I2).
  P3  the Qwen-1.5B control is stable (same I1/I2 bounds).
  Falsification: I1 fails -> the contracts are not independent; composition needs joint training
  and a re-gate, not a sum of child verdicts.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --pick-probe
    python llm/tools/frame_product_pipeline.py --model qwen25-1.5b-instruct --pick-probe

--------------------------------------------------------------------------------------------------
M1 — CONSERVATIVE MISTRAL ARM. PRE-REGISTERED IN SOURCE BEFORE THE RUN.

The first composition arm used the Qwen recipe unchanged (rank 16, alpha 32, lr 2e-4, 400 steps).
It passed S0 on Qwen and failed it on Mistral (product 0.50 -> 0.00), so the Mistral interference
question was left open. This arm keeps the contract and the probe fixed and only makes the update
milder: rank 8, alpha 16 (same scale 2), lr 5e-5, 200 steps, n_train 2400, batch 8, seed 0,
train_seed 11. Everything else is identical, including the pick probe and the 44 items.

The S0 and I1-I3 gates are unchanged (0.80, 0.05, coverage 0.75 / wrong 2, flips +1). S0 is
evaluated on the same six-shape held-out-wording sets. This is a recipe change to repair an invalid
arm, not a threshold change: S0 can still fail, and if it does the arm is invalid again and the
recipe-invariance finding stands with no interference claim. If S0 passes, the pick probe decides:
selection survives (decision and margin) or it collapses.

Predictions (not blind; the first arm's numbers are known):
  P1  the milder recipe preserves format better: product >= 0.50 (no collapse), but it may not
      reach 0.80; S0 is the test.
  P2  if S0 passes, the pick argmax survives on the lower/middle referents and may still flip on
      the upper family (the base chat failures).
  P3  if the fine-tune is genuinely mild, the post-hoc margin shift is smaller than the first
      arm's ~3.3 nats; that is measured, not gated.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --pick-probe \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag m1

--------------------------------------------------------------------------------------------------
FRESH-SUM CONFIRMATION OF M1 (--pick-confirm). PRE-REGISTERED IN SOURCE BEFORE THE RUN.

M1 improved Mistral chat pick 0.82 -> 0.98 on the same 44 items (sums 30-63) used to measure the
base. That is a paired before/after on one item set, not a rate. This retrains M1 from scratch
(same seed 0 / train_seed 11) and probes a disjoint fresh block, 102..135 (12 sums, 36 seen + 8
synonyms), which no prior run has used (30-63 was the pick block; 66-99 was diversity). The
original block is probed too, as a retrain sanity check.

Gates (same instrument, new items; must be able to fail):
  D1  fresh trained raw >= 0.95          (original 1.00, allow a 0.05 drop)
  D2  fresh trained chat >= 0.93         (original 0.98, allow a 0.05 drop)
  D3  fresh chat improvement >= 0.10     (trained minus base on the same fresh block)
  D4  fresh agreement coverage >= 0.75 and accepted wrong <= 2/44
  D5  fresh upper-family chat AUC >= 0.80, or all upper correct (AUC undefined)
  D6  retrain sanity: original block chat >= 0.93

Predictions:
  P1  the chat improvement is stable: D1-D3 pass.
  P2  the residual near-tie recurs at most once; agreement keeps accepted wrong <= 2 (D4).
  P3  the upper synonym family improves: fresh upper-synonym chat >= 6/8.
  Falsification: D1/D2/D3 fail -> the M1 improvement was item-specific; D4 fails -> agreement no
  longer contains the residual.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --pick-probe --pick-confirm \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag m1confirm

--------------------------------------------------------------------------------------------------
REVERSE COMPOSITION ARM (--reverse-pick). PRE-REGISTERED IN SOURCE BEFORE THE RUN.

The forward arm trained the formalization contract and probed selection. This trains the selection
contract and probes formalization: does pick training damage the product pipeline? It is the literal
reverse, not the same experiment.

Training data: the 36 seen pick items (sums 30-63 x smallest/middle/largest), raw pick prompt +
class token. Same LoRA recipe as M1: rank 8, alpha 16, lr 5e-5, 200 steps, batch 8, seed 0. The
pick prompt is the only training signal; the product prompt never appears in training.

R0 is bound to the chat realization, not raw. The recorded base model already scores 1.000 raw on
the 36 training items, so a raw-only bound ("raw_seen >= 0.95") cannot fail and does not gate
anything. The base chat realization on the same items is 0.889 (32/36), and the probe is
deterministic (greedy first-token), so a zero-update model reproduces 0.889 exactly. R0 therefore
asks the intervention to move the weaker realization on the very items it trained on. This is a
pre-run refinement in the stricter direction (raw at ceiling -> chat with headroom); no threshold
was moved to pass, and the run had not been launched.

Gates (must be able to fail):
  R0  arm valid: trained pick chat_seen >= 0.97     (base 0.889; raw_seen 1.000 is reported, not
      binding). A zero-update model stays at 0.889 and fails.
  R1  product not damaged: trained product >= base product - 0.05.
  R2  unseen control: trained avg3 <= 0.40.
  R3  labels reproduce by exact execution on the product eval sets.
The product-teaching bound (>=0.80) is NOT a gate here: selection training is not expected to teach
formalization. Report it; do not pass/fail on it.

Predictions:
  P1  R0 passes: training on the raw pick prompts lifts the chat realization on those items.
  P2  R1 passes: selection training does not damage formalization.
  P3  pick synonyms may drop (overfitting to the 36 seen); reported, not gated.
  Falsification: R0 fails -> uptake on the measured realization is not demonstrated, so R1 is not
  interpretable as interference (the update may have landed without a competence gain). R1 fails ->
  selection training damages formalization and the reverse is not the inverse. If the R1 drop is
  format-level (`no_expr`), the model is emitting class-like prose after math prompts; if it is
  value-level (`wrong_expr`), the expression channel moved.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse

--------------------------------------------------------------------------------------------------
REVERSE ARM, CHAT SITE (--reverse-pick --reverse-pick-site chat). PRE-REGISTERED BEFORE THE RUN.

The raw-site reverse arm failed R1: training selection on the raw pick prompt (36 seen items, bare
class token, M1 recipe) drove the product pipeline 0.496 -> 0.196, mostly format-level (`no_expr`
53 -> 130, `wrong_expr` flat 68 -> 63). The next question is causal: is the damage a property of
selection training as such, or of training it on the *raw prose channel* that the product pipeline
also uses?

This arm changes exactly one variable: the training prompt's realization. Same 36 items, same bare
class token, same M1 recipe (rank 8, alpha 16, lr 5e-5, 200 steps, batch 8, seed 0). The prompt is
rendered through the model's chat template (`fc.render(tok, fc.pick_user(q), True)`) instead of the
raw completion prefix. The product eval is unchanged and still raw, so R1 asks whether the raw
formalizer is spared when selection is trained at the chat site.

Tokenization matches the instrument: `probe_pick` scores the chat prompt after
`tok(prompt, add_special_tokens=True)`. Because the chat template already carries `<s>`, that is a
double BOS. Training uses the same call so the context is the probe's context, not a re-tokenized
lookalike. (The raw-site arm used add_special_tokens=False; that asymmetry is in the record.)

Gates (must be able to fail):
  R0   arm valid: trained pick chat_seen >= 0.97  (base 0.889; zero-update model stays 0.889)
  R0b  raw floor: trained pick raw_seen >= 0.95   (base 1.000; catches raw-channel damage)
  R1   product not damaged: trained product >= base product - 0.05.
  R2   unseen control: trained avg3 <= 0.40.
  R3   labels reproduce by exact execution on the product eval sets.
The product-teaching bound (>=0.80) is still reported, not gated.

Predictions:
  P1  R0/R0b pass: the chat-site update lands on the chat realization and leaves raw pick intact.
  P2  R1 passes: the raw product channel is spared. If so, the collapse is site-specific, not a
      global property of selection training.
  P3  chat synonyms may drop (overfitting to the 36 seen items in the trained site); reported.
  Falsification: R1 fails -> the collapse is not site-local; the bare-class objective damages the
  raw formalizer even when trained through the chat template, so the cause is the task/target format
  or the dose, not the raw prose site. If R0 fails -> the chat-site arm is invalid (no demonstrated
  uptake) and R1 is not interpretable.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-chat

--------------------------------------------------------------------------------------------------
DOSE CURVE ON THE CHAT-SITE REVERSE ARM (--checkpoint-steps). PRE-REGISTERED BEFORE THE RUN.

The raw-site and chat-site reverse arms both fail R1 at 36 items / 200 steps (loss -> 0). The sites
change the failure channel (raw: format collapse; chat: value shift), not whether there is damage.
This arm asks whether the common factor is the update size. It trains the chat-site selection
contract once (same 36 items, bare class token, M1 recipe, seed 0) and evaluates the product
pipeline and the pick probe at early checkpoints on the same run.

Checkpoints: base (step 0), 25, 50, 100, and the endpoint 200. A "safe point" is a checkpoint s
with: pick chat_seen(s) >= 0.97 (R0), pick raw_seen(s) >= 0.95 (R0b), and product(s) >= base - 0.05
(R1). The endpoint gates R0/R0b/R1/R2/R3 are unchanged.

Predictions:
  P1  the failure channel shifts with dose: no_expr falls and wrong_expr rises as steps increase.
  P1b aggregate product is not assumed monotone; per-shape redistribution can raise it (tri_perim
      improved to 0.97 at the endpoint).
  P2  there is a safe point: pick uptake crosses R0 before product crosses the R1 floor, so some
      checkpoint satisfies R0/R0b/R1 simultaneously.
  P3  the 200-step endpoint reproduces compose-reverse-chat-v1 exactly (same seed, deterministic
      eval): product 0.36, no_expr 16, wrong_expr 138, pick chat 0.98.
  Falsification: P2 fails -> damage precedes uptake at this data size; the common factor is the
  36-item update and no dose at this recipe is safe, so the next fork is replay/coverage. P1 fails
  (the channel split does not move monotonically) -> the damage is not a simple dose effect.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --checkpoint-steps 25,50,100 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-chat-dose

--------------------------------------------------------------------------------------------------
REPLAY ARM (--reverse-pick --replay-frac). PRE-REGISTERED BEFORE THE RUN.

The dose curve found no safe point: at 36 items the pick uptake and the product damage co-occur by
step 25, so a smaller update does not separate them. The next variable is the *training mixture*,
not the update size: mix a small fraction of the product formalization data into the selection
update (replay), so the formalizer is anchored while selection is learned.

At each step a slot is drawn from the product mixture with probability F and from the 36 pick items
otherwise; F is fixed for the run. Product items are the same sibling wordings 1/2 used by the
forward arm; evaluation is still the held-out wording 0. Pick is trained at the chat site (the site
whose damage channel is value-level, not format-level), M1 recipe, seed 0.

The confound is pre-registered. Replay trains the product task, so a high product score can be
*teaching*, not *preservation*. Classification of the trained arm:
  preserved  base - 0.05 <= product < 0.80 and R0/R0b pass: pick rose and the formalizer held
             without being retaught.
  taught     product >= 0.80: the mixed update taught formalization; this is a usable two-task
             model, but it is not evidence that selection training preserved the formalizer.
  damaged    product < base - 0.05: replay at this fraction did not protect the formalizer.
R0/R0b/R1/R2/R3 are unchanged. R1 still decides damage; the classification decides what the arm is
allowed to claim.

Predictions (arm 1, F = 0.125, one product slot per 8 on average):
  P1  R0/R0b pass: the pick slots still converge (pick converged by step 25 in the pure arm).
  P2  product stays in the preservation band [base - 0.05, 0.80): a light replay anchors the format
      without reteaching the shapes.
  P3  the failure channel stays format-preserving: if residual damage remains it is value-level
      (`wrong_expr`), not `no_expr`.
  Falsification: product >= 0.80 -> F is too high to separate anchoring from teaching; drop F.
  Product < base - 0.05 -> F is too low; raise F. Either result is a dose answer, not a success.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --replay-frac 0.125 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-replay125

Arm 2 (F = 0.0625), triggered by arm 1. F = 0.125 passed R0/R0b/R1/R2/R3 but drove product to 1.00
on all six shapes (class "taught"), so the product gain is teaching, not preservation; avg3 stayed
0.00, so it is shape-specific. Halve F:
  P4  the pick slots still converge by 200 steps (pick converged by step 25 in the pure arm).
  P5  product falls below 0.80 if ~210 product samples were above the teaching threshold and ~105
      are below it. If it stays "taught", the six-shape template is learnable from very few
      samples and the fraction cannot separate anchoring from teaching; the next fork is a
      held-out-shape replay split (replay some shapes, test preservation on the rest).
  Falsification: a second "taught" outcome rejects fraction-within-this-mixture as the separator;
      do not keep shrinking F, change the evaluation to held-out shapes.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --replay-frac 0.0625 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-replay0625

Arm 3 (held-out-shape split, triggered if arm 2 is also "taught"). If the six-shape template is
learnable from very few samples, shrinking F cannot separate anchoring from teaching. Change the
*evaluation*: replay only the shapes that need teaching and gate preservation on the shapes that
are already partly learned, which are never in the mixture.
  replay shapes  tip_split (0.38), tri_perim (0.38), disc_fee (0.00)      -- the failures
  holdout shapes hours_min (0.55), money_split (1.00), pct_of_pct (0.68)  -- base aggregate 0.74
  F = 0.125 (the arm-1 fraction), same chat-site pick, M1 recipe, 200 steps.
R1 is evaluated on the holdout aggregate, not the full product: no product item from those three
shapes appears in training, so an improvement there cannot be direct teaching.
  P6  R0/R0b pass.
  P7  holdout aggregate stays >= 0.69 (base 0.74 - 0.05).
  P8  the replay shapes are taught up (expected; reported, not gated).
  Falsification: holdout < 0.69 -> replay does not protect unreplayed shapes; the update damages
  the formalizer even when other shapes are trained, so replay is not protection. Holdout >= 0.69
  -> anchoring generalises across shapes and the interference is bounded by the mixture, not by
  the selection task.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --replay-frac 0.125 \
        --replay-shapes tip_split,tri_perim,disc_fee \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-replay-holdout

Arm 4 (label-free anchor, --anchor-distill). The replay block showed that labels on a shape teach
it and shapes absent from the mixture are overwritten at the value level. This arm asks whether a
soft anchor to the frozen base's completion distribution — which uses NO product labels — prevents
that overwrite. Training is the same chat-site selection contract (F=0, M1 recipe) plus a KL
penalty between the current and base completion distributions on a fixed product anchor set. The
base logits are cached once before training (LoRA is zero, so the wrapped model equals the base);
anchor items are wording-0 draws with seed 900+k, disjoint from the eval (100+k) and unseen (500+k)
draws.

Design: all six shapes in the anchor, 32 items per shape, 4 items per step, temperature 2,
lambda = 1.0, seed 0.
  P9   R0/R0b pass: the pick slots still converge against the anchor.
  P10  R1 passes and product stays in the preservation band [base-0.05, 0.80): the anchor holds the
       base behaviour without teaching. Compare arm 1 (labels on all six shapes -> product 1.00,
       taught): same coverage, different target.
  P11  per-shape: the anchor is strongest where the base is already right (money 1.00, pct 0.68,
       hours 0.55); disc_fee (base 0.00) stays near 0.00 rather than jumping.
  Falsification: R1 fails -> KL at lambda=1.0 does not bind the value mapping; raise lambda.
  Product >= 0.80 -> the anchor is teaching, not preserving (unexpected without labels); report
  before claiming preservation. R0 fails -> the anchor overpowers selection; lower lambda.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-distill 1.0 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor

Arm 5 (anchor replication, --seed 1). The anchor result (product 0.72, pick 1.00, class preserved)
is one seed and one draw, and 0.72 sits close to the 0.80 teaching threshold. Retrain with seed 1
(different LoRA init; the batch-order rng stays fixed at 7) and the same lambda=1.0.
  P12  R0/R0b pass: pick chat_seen >= 0.97.
  P13  R1 passes: product >= base - 0.05.
  P14  the class stays "preserved" (product < 0.80). If product >= 0.80, the preservation claim is
       not robust at lambda=1.0 and the anchor is partially teaching.
  Falsification: R1 fails -> the anchor result is seed-dependent; R0 fails -> the anchor/selection
  balance is unstable.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-distill 1.0 --seed 1 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-seed1

Arm 6 (anchor lambda sweep). Two seeds at lambda=1.0 give product 0.72 (seed 0) and 0.77 (seed 1),
both class "preserved" but the second within 0.03 of the 0.80 teaching line. That is one lambda; the
*width* of the feasible window is unmeasured. Sweep outward from 1.0 at seed 0 (so each point is
comparable to the seed-0 lambda=1.0 arm), changing nothing else: same 192 anchor items (wording 0,
seed 900+k), T=2, 32 items/shape, 4 items/step, M1 recipe, chat-site pick, 200 steps.

The window is defined before the runs: the set of lambda with R0 + R0b + R1 all passing and product
< 0.80 (below the teaching line). A single point is a point; the sweep is what turns "the anchor
works" into "the anchor works over this range, and here is where it stops".

lambda = 2.0 (stronger anchor, the upper probe):
  P15  R0/R0b pass: selection still converges under the stronger anchor.
  P16  R1 passes and product <= 0.72: a stronger anchor holds the base harder, so the product should
       not rise above the lambda=1.0 seed-0 value (0.72), and should sit closer to base (0.50).
  P17  the beyond-base gains shrink: tri_perim < 1.00 and hours_min < 0.97, with final anchor KL
       <= 0.042. These are exactly the two shapes that improved past the greedy base at lambda=1.0,
       so a stronger pull toward the base distribution should retract them.
  Falsification: R0 fails -> lambda=1.0 is at (or past) the upper feasible bound; the window's upper
       edge is <= 1.0 and the result is a narrow band, not a plateau. Report that as the finding.
  Falsification: product >= 0.80 at lambda=2.0 -> the anchor is not monotone in lambda; report and do
       not interpret the sweep as a window until the direction is explained.

lambda = 0.5 (weaker anchor, the lower probe):
  P18  R0/R0b pass; product >= 0.72, and possibly >= 0.80. A weaker anchor lets more of the pick
       update's redistribution survive, and at lambda=1.0 that redistribution was already teaching
       on four shapes (tip 0.50, hours 0.97, tri 1.00, pct 0.72), so less anchor should push product
       toward the teaching side of the line.
  P19  final anchor KL > 0.042: weaker pull, larger drift from base.
  Falsification: R1 fails at lambda=0.5 -> lambda=1.0 is near the lower protective bound, and the
       window's lower edge is >= 0.5.
  Falsification: product < 0.72 at lambda=0.5 -> non-monotone; report before interpreting.

Both probes are pre-registered here, before either runs, so the sweep is not an adaptive search for a
passing point: the threshold (0.80) and the gate set are unchanged from arms 4-5, and only lambda is
varied. Neither probe may be used to move R1, R0, or the teaching line.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-distill 2.0 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-l2
    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-distill 0.5 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-l05

Arm 7 (disjoint-by-shape anchor). MEASURED BEFORE THE ARM; this corrects the record for arms 4-5.

The anchor sets of arms 4-5 were declared "disjoint from the eval draws" on the strength of the seed
convention (anchor seed 900+k, eval 100+k). Measured afterwards, that is false: five of the six
families have only 30-51 distinct prompts in total, the eval draw already covers 75-90% of each
space, and 78 of the 174 unique eval prompts are also anchor prompts (hours_min 19/22, money_split
16/22, pct_of_pct 15/25, tip_split 14/24, disc_fee 12/18, tri_perim 2/32). A prompt-disjoint
32-items/shape anchor set therefore does not exist at this scale. Consequence: arms 4-5 are measured
partly on prompts the anchor explicitly targets, so they are not a held-out preservation test. The
mechanism result (a trust region around the base distribution) is unaffected; the "held-out" word
was. The least confounded evidence is tri_perim (2/32 overlap, 0.38->1.00). R2 is unaffected: the
unseen control uses separate UNSEEN families, so no anchor prompt is a control prompt.

Disjointness that does exist at this scale is by *shape*. Anchor on three shapes, gate R1 on the
other three, which are never in the anchor set by construction. No labels are used anywhere.
  anchor shapes   tip_split (0.38), tri_perim (0.38), disc_fee (0.00)      -- the failures
  holdout shapes  hours_min (0.55), money_split (1.00), pct_of_pct (0.68)  -- base aggregate 0.74
  lambda 1.0 (the arm-4 value), T=2, 32 items/shape, 4/step, M1 recipe, seed 0.
  P20  R0/R0b pass: selection still converges.
  P21  R1 passes on the holdout aggregate (>= 0.69): the anchor protects shapes it never touches,
       so it is a trust region, not prompt-level pinning. This is the decisive prediction.
  P22  the anchored shapes stay far from teaching: each <= 0.60 (base 0.38/0.38/0.00), and disc_fee
       <= 0.20. The replay arm with labels drove these same three to 0.97-1.00, so this separates a
       distribution anchor from teaching directly.
  Falsification: holdout < 0.69 -> the anchor holds only prompts it explicitly targets; arms 4-5
       then reduce to "the anchor pins the evaluated problems", not preservation.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-distill 1.0 \
        --anchor-shapes tip_split,tri_perim,disc_fee \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-holdout

Arm 8 (lambda=10 diagnostic), TRIGGERED BY ARM 6's UPPER PROBE AND PRE-REGISTERED BEFORE ITS RUN.

lambda=2.0 did not behave as a stronger anchor: product 0.7167 -> 0.7250 (tip +3 items, pct -1, the
rest 0; one SE on a 40-item cell is 3.2 items) and final KL 0.0422 -> 0.0436. P16 and P17 both
failed. Two different causes predict that same plateau, and they have opposite consequences:

  (a) floor   the anchor is already near its achievable minimum KL (~0.04) at lambda=1, so more
              weight buys almost nothing. lambda is a live dial whose useful range is exhausted.
  (b) schedule  the cosine LR is ~0 late in training, so the model stops where it stopped, and the
              anchor's weight never gets to act. lambda is not the lever; the schedule is.
  (c) coverage  what binds is which prompts are anchored, not how hard. lambda is not a lever at all.

lambda=10 is the cheapest separator of (a) from (b)/(c): a 10x penalty must lower KL if weight is
live. Primary prediction:
  P23  KL_final <= 0.03 and product <= 0.71 (>= 5 items below the lambda=2.0 run, beyond one SE).
  Falsification: KL stays ~0.044 and product ~0.72 -> weight is not the mechanism. Do not treat
       lambda as a tunable knob; the anchor's effect is set by coverage and the schedule, and the
       right next variable is the shape-disjoint holdout (arm 7), not lambda.
  Partial: KL drops but product holds -> the anchor is thinning the completion distribution without
       restoring the greedy value; report the split rather than a single class.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-distill 10.0 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-l10

Arm 9 (per-cell floor replication, --cell-floor 0.10, seed 1). Arm 7 passed its pre-registered
aggregate gate (holdout 0.74 -> 0.79) while one holdout cell collapsed: pct_of_pct 0.68 -> 0.40 (11
items, >2 SE), masked by hours_min 0.55 -> 0.97. An aggregate R1 cannot distinguish "the anchor
preserves the holdout" from "the anchor redistributes within it". This arm repeats arm 7 exactly with
seed 1 and adds an opt-in per-cell floor, so the earlier arms keep their recorded gate sets.

Floor size: a 40-item cell at p ~ 0.5 has SE ~ 0.079, so 0.10 is ~1.3 SE - deliberately loose, sized
to catch the observed 0.28 collapse while tolerating one-cell sampling noise. The aggregate keeps the
0.05 bound.
  P24  R1 passes: holdout aggregate >= 0.69.
  P25  R1c passes: every holdout cell >= base - 0.10, i.e. hours_min >= 0.45, money_split >= 0.90,
       pct_of_pct >= 0.58. pct is the cell that failed.
  P26  class stays preserved-holdout (implied by R1).
  Falsification: pct < 0.58 again -> the collapse is systematic, the anchor redistributes within the
       holdout rather than preserving it, and "preserved-holdout" must be read as aggregate-only (the
       class needs a per-cell qualifier, or R1c becomes the class). P25 passing -> arm 7's pct drop
       is seed-level cell variance, and the aggregate class stands with a per-cell caveat.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-distill 1.0 \
        --anchor-shapes tip_split,tri_perim,disc_fee --cell-floor 0.10 --seed 1 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-anchor-holdout-seed1

Arm 10 (cross-model control, Qwen). Every reverse arm so far is Mistral-7B, where the base chat
realization on the 36 pick items is 0.889 - the selection task is not solved and the update has real
error to learn from. Qwen2.5-1.5B already scores 1.00 on the same probe, so training the 36 items
there is a *redundant* update: the loss is near zero at step 0. That makes it a clean test of what
drives the product damage - learning pressure (error) or the update direction itself (any consistent
drift).

R0 is vacuous as an uptake gate on Qwen (base is at ceiling), so it is reported as a floor ("pick does
not break") and is not read as arm validity; the informative quantity is R1.

  P27  R0 floor passes: pick stays 1.00, 0 accepted wrong.
  P28  R1 fails: product falls below base - 0.05. On Mistral the damage came mostly from the 32/36
       items that were already correct (low loss), so a near-zero-loss update should still drift:
       damage is a property of the update, not of error correction.
       Falsification: R1 passes -> damage requires error pressure; interference is a learning
       phenomenon and "selection training damages the formalizer" must be qualified by "when the
       task is not already solved". That is a substantial refinement, stated here rather than after.
  P29  if damage occurs, the channel is value-level (wrong_expr up, no_expr not up), as on Mistral.

Same 36 items, chat site, M1 recipe (rank 8, alpha 16, lr 5e-5, 200 steps), seed 0. The arm needs no
new data and no code change.

    python llm/tools/frame_product_pipeline.py --model qwen25-1.5b-instruct --reverse-pick \
        --reverse-pick-site chat --rank 8 --alpha 16 --lr 5e-5 --steps 200 \
        --run-tag reverse-qwen-chat

Arm 11 (within-model error-pressure isolator, --reverse-pick-filter site-ok). The Qwen control
(arm 10) falsified P28: on a model already at 1.00 pick the same 36-item update left product
0.63 -> 0.63, so the registered reading was "damage needs error pressure". But that compared two
models, so error pressure is confounded with model identity/size. This isolates it inside Mistral.

Pool: the 32 of the 36 seen pick items the base already answers correctly at the chat site. The
4 excluded are `largest` at S = 45, 48, 51, 60 (chat margins 0.38, 0.06, 0.00, 0.38). Same chat
site, same M1 recipe (rank 8, alpha 16, lr 5e-5, 200 steps), seed 0; nothing else changes.

Gate set, stated before the run because the pool deliberately removes the errors and so the old
R0 (chat_seen >= 0.97, uptake) cannot apply. R0 is reported, not gated. Arm validity is:
  R0f  pick at the training site does not collapse: chat_seen >= base chat_seen - 0.05 (0.839)
  R0p  the trained pool stays learned: chat accuracy on the 32 kept items >= 0.97
  R0b  pick raw_seen >= 0.95 (floor, unchanged)
  R1   product not damaged: >= base product - 0.05 (primary test, unchanged threshold)
  R2   unseen stays a failure (control); R3 labels reproduce by exact execution.
No threshold is moved: 0.05, 0.95 and the R2/R3 gates are the arm 1-10 values.

  P30  R1 passes: training on the near-zero-error subset leaves product undamaged (>= 0.45).
       Error pressure scales interference: with the 4 error items withheld the update should not
       reproduce the 0.50 -> 0.36 chat-site damage.
       Falsification: R1 fails -> the update direction alone damages Mistral; the Qwen
       difference was model identity/size, not error pressure. "Damage requires error pressure"
       is withdrawn as stated.
  P31  The kept 32 have lower mean task CE at step 0 than the full 36 (both recorded). Correct
       argmax is not zero loss; this checks the isolation actually removed loss pressure.
  P32  The excluded 4 remain wrong (trained chat_seen < 0.97, expected ~0.889): the filter
       removed the errors and training the correct items did not teach them.
       Falsification: chat_seen >= 0.97 -> the kept pool generalized to the excluded items; the
       "error-free pool" condition was not held and P30 is confounded.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --reverse-pick-filter site-ok \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-pick-ok32

Arm 12 (seed replication of the chat-site pool contrast, --seed). Arm 11 (kept-32 pool) collapsed
product 0.496 -> 0.008 on seed 0, while the full-36 chat arm gave 0.496 -> 0.358 on seed 0. Both
are one draw, and the anchor-holdout replication showed that per-shape endpoints at this scale can
be seed-dominated (`tip_split` 0.17 <-> 0.78 on LoRA init alone). This arm repeats both pools at
--seed 1 and 2: same data, chat site, M1 recipe (rank 8, alpha 16, lr 5e-5, 200 steps); `--seed`
changes the LoRA init, while the batch RNG (seed 7), `--train-seed` 11 and the eval sets stay
fixed. Seed 0 is the already-recorded pair (reverse-chat 0.358; reverse-pick-ok32 0.008).

Predictions, stated before the runs:
  P33  Both new full-36 seeds fail R1 (product < base - 0.05 = 0.446): the 0.50 -> 0.36 damage
       reproduces under LoRA init changes.
  P34  The pool ordering reproduces: at seed 1 and seed 2, kept-32 product < full-36 product
       (as at seed 0: 0.008 < 0.358). Falsification: the ordering flips in either seed -> pool
       composition is not separable from draw at this scale.
  P35  Kept-32 still closes the four withheld `largest` items: chat_seen >= 0.97 on seed 1 and
       seed 2 (P32 replicates; the pre-registered confound persists).

Report the seed 0,1,2 range per pool; no threshold is moved. New runs:
    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --seed 1 --rank 8 --alpha 16 --lr 5e-5 --steps 200 \
        --run-tag reverse-chat-seed1
    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --seed 2 --rank 8 --alpha 16 --lr 5e-5 --steps 200 \
        --run-tag reverse-chat-seed2
    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --reverse-pick-filter site-ok --seed 1 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-pick-ok32-seed1
    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --reverse-pick-filter site-ok --seed 2 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --run-tag reverse-pick-ok32-seed2

Arm 13 (drift-damage curve along the reverse update direction, --lora-scale-sweep + --anchor-kl-diag).
Arm 12 showed the chat-site reverse damage is robust but its magnitude (product 0.008-0.358) and
failure channel move with the draw, not with the pool. This asks a different question: at fixed
trained direction, is damage a function of drift magnitude? The chat-site 36-item reverse arm is
trained with no anchor loss (lambda 0); the anchor prompts are cached only to measure KL (no labels,
no gradient). At the endpoint the LoRA output is scaled by s and product, pick and anchor KL are
measured. s = 0 is the frozen base (base eval), s = 1 the trained endpoint. Scaling the LoRA output
is a trust-region budget around the base in that fixed direction, not a retraining path.

Diagnostic, not a new gate: EXIT still reflects the pre-registered reverse-arm gates (R1 is expected
to fail), and the scale curve is not used for gating.

  P36  Anchor KL increases monotonically with s (0 at s=0, endpoint KL at s=1).
  P37  A safe point exists at 0 < s < 1: product >= base - 0.05 AND pick chat_seen >= 0.97 AND
       pick raw_seen >= 0.95. Such a point means the direction contains a usable drift budget;
       its absence means damage precedes selection along this direction.
       Falsification: no safe scale in either seed -> this direction cannot be budgeted; a metric
       test must use a different direction or an online constraint.
  P38  Product is non-increasing in s (damage monotone in drift magnitude). Falsification: product
       rises above base at some intermediate s, or is non-monotone by > 0.05 -> damage is not a
       simple function of drift along this direction.

    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-kl-diag \
        --lora-scale-sweep 0.05,0.1,0.2,0.35,0.5,0.75 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --seed 0 --run-tag reverse-scale-seed0
    python llm/tools/frame_product_pipeline.py --model mistral-7b-v02 --reverse-pick \
        --reverse-pick-site chat --anchor-kl-diag \
        --lora-scale-sweep 0.05,0.1,0.2,0.35,0.5,0.75 \
        --rank 8 --alpha 16 --lr 5e-5 --steps 200 --seed 1 --run-tag reverse-scale-seed1

Arm 14 (fixed step-size scaling to reach the safe window, --lr). Arm 13 showed the trained direction
contains a safe window at 5-10% of the endpoint magnitude, with pick chat_seen already 1.000 at
s=0.05. This arm tests whether a training run at a proportionally smaller LR lands there: same
chat-site 36-item reverse arm, M1 rank/alpha/steps (rank 8, alpha 16, 200 steps), lr 5e-6 (0.1x) and
1e-6 (0.02x), seeds 0 and 1, with the anchor KL diagnostic (no anchor loss). If yes, the M1 damage is
a step-size/overshoot artifact; if no, the lower-LR trajectory differs and an online budget is
needed.

  P39  lr 5e-6: pick chat_seen >= 0.97 in both seeds (selection learned at 10% step).
  P40  lr 5e-6: product >= base - 0.05 in both seeds, and anchor KL <= 0.05.
  P41  lr 1e-6: pick chat_seen < 0.97 (selection not learned at 2% step).
       Falsification: it learns -> the safe window is wider than the 5% post-hoc scale suggested.

Report the lr 5e-6 / 1e-6 endpoints and KL; no threshold moved. These are ordinary arms, not
diagnostics: R1 is gated at the pre-registered 0.05 drop.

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

Arm 15 (step-size dose-response, --lr 1e-5/2e-5/3e-5). Arm 14 established a safe window and product
improvement at lr 1e-6/5e-6; 5e-5 collapses. This maps the middle: same chat-site 36-item reverse
arm, M1 rank/alpha/steps, seeds 0 and 1, lr 1e-5, 2e-5, 3e-5, anchor KL diagnostic only.

  P42  pick chat_seen >= 0.97 at all three LRs in both seeds: selection saturates below the damage
       threshold. Falsification: any arm < 0.97.
  P43  final anchor KL increases with lr across the measured points (1e-6, 5e-6, 1e-5, 2e-5, 3e-5,
       5e-5) by seed medians. Falsification: a non-monotone step larger than the seed spread.
  P44  Product is non-monotone: at 1e-5 product >= base + 0.05 in both seeds, and at 3e-5 product is
       below the 5e-6 mean (0.5815) in both seeds. The peak then lies between 5e-6 and 3e-5.
       Falsification: no LR exceeds base + 0.05, or 3e-5 does not decline from 5e-6.

Report the lr curve; no threshold moved. Ordinary arms, R1 gated at 0.05.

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

Arm 16 (step size vs accumulated drift, --steps 600). Arm 15 varied lr at fixed 200 steps, so it
cannot separate "per-step size sets damage" from "total accumulated drift sets damage". This arm
runs the same chat-site 36-item reverse arm at lr 1e-5 and 2e-5 for 600 steps (3x), seeds 0 and 1,
anchor KL diagnostic only. At 200 steps lr 1e-5 gives KL 0.115/0.163 and product 0.604/0.571; if
drift accumulates roughly with steps, 600 steps should push KL well above 0.30 while keeping the
low per-step norm. The 200-step points (1e-5/2e-5/3e-5) are already recorded, so the comparison is
product-vs-KL across (lr, steps) pairs.

  P45  lr 1e-5, 600 steps: product >= base - 0.05 in both seeds (a low per-step norm tolerates
       accumulated drift). Falsification: product fails R1 -> damage tracks total drift, not step.
  P46  lr 1e-5, 600 steps: anchor KL > 0.30 in both seeds (well above the 200-step 0.115/0.163),
       so the arm does accumulate large divergence while staying safe.
  P47  Product-vs-KL does not collapse: at KL >= 0.30, lr 1e-5/600 product exceeds lr 2e-5/200
       (0.571/0.571) by more than 0.05 in both seeds. Falsification: collapse within 0.05 -> KL is
       a sufficient budget coordinate and a KL-only controller is the right design.

Ordinary arms (R1 gated at 0.05). No threshold moved. Two seeds, one model.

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
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402
import frame_shape_mixture as sm  # noqa: E402
import frame_battery as fb  # noqa: E402
import frame_prospective as fpro  # noqa: E402
import frame_chat as fc  # noqa: E402
import frame_schema_offset as so  # noqa: E402

REPO = HERE.parents[1]

PRODUCT = ["tip_split", "hours_min", "tri_perim", "money_split", "pct_of_pct", "disc_fee"]
UNSEEN = ["avg3"]

SH = {**fb.FRESH, "tip_split": (fpro.tip, fpro.TIP_W)}

# pre-registered acceptance bounds (written before the run)
BOUND = {"pipeline_product_min": 0.80, "pipeline_unseen_max": 0.40}
REVERSE_BOUND = {"pick_chat_seen_min": 0.97, "pick_raw_seen_min": 0.95,
                 "product_drop_max": 0.05}

# composition/interference probe (pre-registered in the module docstring)
PICK_OFF = {"smallest": -1, "middle": 0, "largest": +1}
PICK_SYN = {w: o for w, o in so.SYN.items() if w not in PICK_OFF}
PICK_LABELS = ["smallest", "middle", "largest"]
PICK_SUMS = list(range(30, 64, 3))          # 30, 33, ..., 63 -> 12 sums
PICK_FRESH_SUMS = list(range(102, 136, 3))  # 102, ..., 135 -> 12 sums, unseen by any prior run
PICK_ANS_CUE = "The question asks for the "
PICK_UPPER = {"largest", "greatest", "biggest", "maximum", "highest"}
PICK_GATE = {"drop_max": 0.05, "coverage_min": 0.75, "accepted_wrong_max": 2}
CONFIRM_GATE = {"raw_min": 0.95, "chat_min": 0.93, "improvement_min": 0.10,
                "coverage_min": 0.75, "accepted_wrong_max": 2, "upper_auc_min": 0.80}


def make_family(shape, idx):
    fn, wordings = SH[shape]
    w = wordings[idx]

    def fam(r):
        for _ in range(200):
            q, e = fn(r, w)
            v = fcr.safe_eval(e)
            if v == int(v):
                return q, e
        raise RuntimeError(shape)

    return fam


def build(fams, n, seed):
    r = random.Random(seed)
    out = []
    while len(out) < n:
        q, e = r.choice(fams)(r)
        v = fcr.safe_eval(e)
        if v == int(v):
            out.append((q, e, int(v)))
    return out


def pick_q(S, w):
    return f"Three consecutive integers sum to {S}. What is the {w}?"


def pick_raw_prompt(S, w):
    return (pick_q(S, w) + "\nWhich of the three consecutive integers does the question ask "
            "for? Answer with exactly one of: smallest, middle, largest.\n" + PICK_ANS_CUE)


def pick_chat_prompt(tok, S, w):
    return fc.render(tok, fc.pick_user(pick_q(S, w)), True) + PICK_ANS_CUE


def probe_pick(model, tok, device, sums=None):
    """Zero-shot forced-pick probe on the selection contract.

    Mirrors `frame_pick_diversity.py` exactly: first-token scoring over both tokenizations of each
    class, ANS_CUE appended, same synonyms. `sums` defaults to the original 30-63 block; the fresh
    confirmation passes 102-135. Returns 44-item cells and the diversity cells. Selection is
    acceptance; the margin is reported, never treated as truth.
    """
    import torch

    sums = PICK_SUMS if sums is None else list(sums)

    lids = {}
    for w in PICK_LABELS:
        ids = []
        for variant in (" " + w, w):
            t = tok(variant, add_special_tokens=False)["input_ids"]
            if t and t[0] not in ids:
                ids.append(t[0])
        lids[w] = ids

    @torch.no_grad()
    def forced(prompt):
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
        o = model(input_ids=torch.tensor([ids], device=device))
        logp = torch.log_softmax(o.logits[0, -1].float(), dim=-1)
        scores = {w: max(float(logp[i]) for i in lids[w]) for w in PICK_LABELS}
        ranked = sorted(scores.values(), reverse=True)
        lab = max(scores, key=scores.get)
        return {"lab": lab, "margin": ranked[0] - ranked[1],
                "scores": {k: round(v, 3) for k, v in scores.items()}}

    items = [{"S": S, "w": w, "syn": False, "off": PICK_OFF[w]}
             for S in sums for w in PICK_LABELS]
    for i, w in enumerate(PICK_SYN):
        items.append({"S": sums[i % len(sums)], "w": w, "syn": True,
                      "off": PICK_SYN[w]})

    rows = []
    for it in items:
        S, w = it["S"], it["w"]
        truth = S // 3 + it["off"]
        r = forced(pick_raw_prompt(S, w))
        c = forced(pick_chat_prompt(tok, S, w))
        r["val"] = S // 3 + PICK_OFF[r["lab"]]
        c["val"] = S // 3 + PICK_OFF[c["lab"]]
        r["ok"], c["ok"] = r["val"] == truth, c["val"] == truth
        agree = r["lab"] == c["lab"]
        rows.append({**it, "truth": truth,
                     "raw": {**r, "ok": bool(r["ok"])},
                     "chat": {**c, "ok": bool(c["ok"])},
                     "agree": agree,
                     "accepted_ok": c["ok"] if agree else None})

    def acc(rs, key):
        return float(np.mean([r[key]["ok"] for r in rs])) if rs else 0.0

    def auc(rs, key):
        pos = [r[key]["margin"] for r in rs if r[key]["ok"]]
        neg = [r[key]["margin"] for r in rs if not r[key]["ok"]]
        if not pos or not neg:
            return None
        wins = 0.0
        for a in pos:
            for b in neg:
                wins += 1.0 if a > b else 0.5 if a == b else 0.0
        return wins / (len(pos) * len(neg))

    agree = [r for r in rows if r["agree"]]
    wrong = [r for r in agree if not r["accepted_ok"]]
    seen = [r for r in rows if not r["syn"]]
    syn = [r for r in rows if r["syn"]]
    upper = [r for r in rows if r["w"] in PICK_UPPER]

    return {
        "acc_raw": acc(rows, "raw"), "acc_chat": acc(rows, "chat"),
        "raw_seen": acc(seen, "raw"), "raw_syn": acc(syn, "raw"),
        "chat_seen": acc(seen, "chat"), "chat_syn": acc(syn, "chat"),
        "coverage": len(agree) / len(rows), "accepted_wrong": len(wrong),
        "accepted_wrong_rate": len(wrong) / len(agree) if agree else 0.0,
        "raw_ok_chat_bad": sum(1 for r in rows if r["raw"]["ok"] and not r["chat"]["ok"]),
        "raw_bad_chat_ok": sum(1 for r in rows if not r["raw"]["ok"] and r["chat"]["ok"]),
        "both_bad": sum(1 for r in rows if not r["raw"]["ok"] and not r["chat"]["ok"]),
        "upper_auc_raw": auc(upper, "raw"), "upper_auc_chat": auc(upper, "chat"),
        "upper_margin_raw": float(np.mean([r["raw"]["margin"] for r in upper])) if upper else None,
        "upper_margin_chat": float(np.mean([r["chat"]["margin"] for r in upper])) if upper else None,
        "upper_n": len(upper),
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seed", type=int, default=11)
    ap.add_argument("--pick-probe", action="store_true",
                    help="also probe the selection cells before and after the formalization fine-tune")
    ap.add_argument("--pick-confirm", action="store_true",
                    help="also probe the fresh 102-135 block (requires --pick-probe)")
    ap.add_argument("--reverse-pick", action="store_true",
                    help="train on the pick selection task and probe the product pipeline")
    ap.add_argument("--reverse-pick-site", choices=["raw", "chat"], default="raw",
                    help="prompt realization used to train the reverse arm (default raw)")
    ap.add_argument("--reverse-pick-filter", choices=["all", "site-ok"], default="all",
                    help="reverse arm only: restrict the 36-item pick pool to items the base "
                         "already answers correctly at --reverse-pick-site (site-ok; "
                         "error-pressure isolator). Default all (unchanged).")
    ap.add_argument("--checkpoint-steps", default="",
                    help="comma-separated training steps at which to eval product+pick (dose curve)")
    ap.add_argument("--replay-frac", type=float, default=0.0,
                    help="reverse arm only: fraction of each batch drawn from the product mixture "
                         "(replay; 0 = pure selection training)")
    ap.add_argument("--replay-shapes", default="",
                    help="reverse replay only: comma-separated PRODUCT shapes to put in the replay "
                         "mixture; the rest are the held-out preservation set (default: all)")
    ap.add_argument("--anchor-distill", type=float, default=0.0,
                    help="reverse arm only: weight of a KL anchor to the frozen base's completion "
                         "distribution on product prompts (0 = off; uses no product labels)")
    ap.add_argument("--anchor-kl-diag", action="store_true",
                    help="cache the base completion distribution and report anchor KL even when the "
                         "anchor is not trained on (diagnostic; no effect on the loss)")
    ap.add_argument("--lora-scale-sweep", default="",
                    help="diagnostic: comma-separated multipliers on the trained LoRA output; "
                         "evaluate product/pick/anchor KL at each after training (empty = off). "
                         "Not a gate; short-run scale curves are not product baselines")
    ap.add_argument("--anchor-shapes", default="",
                    help="comma-separated PRODUCT shapes in the distillation anchor set (default: all)")
    ap.add_argument("--anchor-items", type=int, default=32,
                    help="anchor items per shape (wording 0, seed 900+k, disjoint from eval seeds)")
    ap.add_argument("--anchor-batch", type=int, default=4,
                    help="anchor items per training step")
    ap.add_argument("--anchor-temp", type=float, default=2.0,
                    help="temperature for the KL anchor")
    ap.add_argument("--cell-floor", type=float, default=0.0,
                    help="anchor holdout only: also require every holdout cell >= base - this value "
                         "(0 = off, so earlier arms keep their pre-registered gate set)")
    ap.add_argument("--grad-log", type=int, default=0,
                    help="diagnostic: print step, task loss, anchor KL and pre-clip LoRA grad norm "
                         "every N steps (0 = off). Short runs with this on are NOT product baselines")
    ap.add_argument("--run-tag", default="",
                    help="suffix for the artifact name, e.g. m1, so arms do not overwrite each other")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "product-pipeline"))
    a = ap.parse_args()
    if (a.replay_frac > 0 or a.anchor_distill > 0) and not a.reverse_pick:
        a.reverse_pick = True  # replay and the anchor are defined on the selection arm
    if not (0.0 <= a.replay_frac < 1.0):
        ap.error("--replay-frac must be in [0, 1)")
    if a.reverse_pick:
        # the reverse arm needs the pre-training pick cells as its arm-validity baseline (R0)
        a.pick_probe = True
    if a.reverse_pick_filter != "all" and not a.reverse_pick:
        ap.error("--reverse-pick-filter requires --reverse-pick")
    replay_shapes = ([s.strip() for s in a.replay_shapes.split(",") if s.strip()]
                     if a.replay_shapes else list(PRODUCT))
    if a.replay_shapes:
        bad = [s for s in replay_shapes if s not in PRODUCT]
        if bad:
            ap.error(f"--replay-shapes: unknown shape(s) {bad}; choose from {PRODUCT}")
        if a.replay_frac <= 0:
            ap.error("--replay-shapes requires --replay-frac > 0")
    holdout_shapes = [t for t in PRODUCT if t not in replay_shapes]
    anchor_shapes = ([s.strip() for s in a.anchor_shapes.split(",") if s.strip()]
                     if a.anchor_shapes else list(PRODUCT))
    # Prompt disjointness is not available at this scale: five of six families have 30-51 distinct
    # prompts and the eval draw already covers 75-90% of each space, so an eval-disjoint anchor set
    # of 32/shape does not exist. Shape disjointness does exist: anchor on some shapes, gate R1 on
    # the rest, which are never in the anchor set by construction.
    anchor_holdout = ([t for t in PRODUCT if t not in anchor_shapes]
                      if (a.anchor_distill > 0 and a.anchor_shapes) else [])
    bad_anchor = [s for s in anchor_shapes if s not in PRODUCT]
    if bad_anchor:
        ap.error(f"--anchor-shapes: unknown shape(s) {bad_anchor}; choose from {PRODUCT}")
    if a.replay_frac > 0 and a.anchor_distill > 0:
        # Two different gating stories (labels on replay shapes vs a distribution on anchor
        # shapes); combining them would make R1's reference set ambiguous. Not defined yet.
        ap.error("--replay-frac and --anchor-distill are separate arms; do not combine")
    if a.anchor_distill < 0:
        ap.error("--anchor-distill must be >= 0")
    cps = sorted({int(x) for x in a.checkpoint_steps.split(",") if x.strip()})
    cps = [s for s in cps if 0 < s < a.steps]  # base (0) and endpoint (a.steps) are separate
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch.manual_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device)

    class LoRA(nn.Module):
        def __init__(self, base, r, alpha):
            super().__init__()
            self.base, self.scale = base, alpha / r
            self.mult = 1.0  # diagnostic: scales the LoRA output along a trained direction
            dev = base.weight.device
            self.lora_A = nn.Parameter(torch.zeros(base.in_features, r, dtype=torch.float32, device=dev))
            self.lora_B = nn.Parameter(torch.zeros(r, base.out_features, dtype=torch.float32, device=dev))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def forward(self, x):
            y = self.base(x)
            return y + ((x.float() @ self.lora_A @ self.lora_B) * (self.scale * self.mult)).to(y.dtype)

    lora_mods = []
    for layer in model.model.layers:
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            m = LoRA(getattr(layer.self_attn, nm), a.rank, a.alpha)
            setattr(layer.self_attn, nm, m)
            lora_mods.append(m)
    for p in model.parameters():
        p.requires_grad = False
    lora_params = [p for nm, p in model.named_parameters() if "lora_" in nm]
    for p in lora_params:
        p.requires_grad = True

    if a.reverse_pick:
        # reverse arm: the 36 seen pick items, raw prompt + class token. `e` carries the class word;
        # `q` carries the sum. With --replay-frac > 0 a fraction of each batch is drawn from the
        # product formalization mixture, so selection and formalization are trained together.
        train = [(S, w, S // 3 + PICK_OFF[w]) for S in PICK_SUMS for w in PICK_LABELS]
        pick_train = train
        prod_train = (build([make_family(t, i) for t in replay_shapes for i in (1, 2)],
                            a.n_train, a.train_seed)
                      if a.replay_frac > 0 else [])
    else:
        # speech: two sibling wordings per product shape in the mixture; wording 0 is held out
        train = build([make_family(t, i) for t in PRODUCT for i in (1, 2)], a.n_train, a.train_seed)
        pick_train, prod_train = [], []
    sets = {t: build([make_family(t, 0)], a.n_eval, 100 + k) for k, t in enumerate(PRODUCT)}
    unseen = {t: build([make_family(t, 0)], a.n_eval, 500 + k) for k, t in enumerate(UNSEEN)}
    anchor_items = []
    if a.anchor_distill > 0 or a.anchor_kl_diag:
        # Disjoint draw (seed 900+k) from the same wording-0 families as the eval, so the anchor
        # prompts are not the eval items. The targets are the base model's completion logits,
        # not the labels: no product answer is used.
        for k, t in enumerate(anchor_shapes):
            for q, e, v in build([make_family(t, 0)], a.anchor_items, 900 + k):
                anchor_items.append({"shape": t, "q": q, "e": e})

    class StopOn(StoppingCriteria):
        def __init__(self, plen, kind):
            self.plen, self.kind = plen, kind

        def __call__(self, ids, scores, **kw):
            return fcr._stop_rule(self.kind, tok.decode(ids[0, self.plen:], skip_special_tokens=True))

    def gen(prompt, kind, max_new):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               stopping_criteria=StoppingCriteriaList([StopOn(ids.shape[1], kind)]),
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    DIR_T = "{q}\nAnswer with only the number and nothing else:"

    def gen_code(q, max_new=32):
        # Must match the training prompt exactly: `...\nWrite one line of Python: print(`.
        ids = tok(sm.make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def eval_expr(txt):
        # The completion is `<expr>)`; parse_expr takes the shortest prefix ending at `)`.
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(txt)))))
        except Exception:
            return None

    def score(items):
        """Return per-item records. A miss is classified: no_expr / wrong_expr."""
        rows = []
        for q, e, v in items:
            code = gen_code(q)
            cval = eval_expr(code)
            direct = gen(DIR_T.format(q=q), "line", 16)
            dval, _ = fcr.extract(direct, "direct")
            if cval is None:
                cls = "no_expr"
            elif cval != v:
                cls = "wrong_expr"
            else:
                cls = "ok"
            rows.append({"q": q, "ans": v, "expr": e, "code": code, "code_val": cval,
                         "code_ok": cval == v, "cls": cls, "direct_val": dval,
                         "direct_ok": dval == v})
        return rows

    def summarize(tag, rows, quiet=False):
        acc = np.mean([r["code_ok"] for r in rows])
        dacc = np.mean([r["direct_ok"] for r in rows])
        cls = {c: sum(1 for r in rows if r["cls"] == c) for c in ("ok", "no_expr", "wrong_expr")}
        if not quiet:
            print(f"   {tag:<10} pipeline {acc:.2f}  direct {dacc:.2f}  "
                  f"[ok {cls['ok']} no_expr {cls['no_expr']} wrong_expr {cls['wrong_expr']}]",
                  flush=True)
        return {"pipeline": float(acc), "direct": float(dacc), **{f"n_{k}": v for k, v in cls.items()}}

    # cache scored rows so each item is generated once per pass
    score_cached = {}

    def eval_all_cached(tag, quiet=False):
        per = {}
        for t in PRODUCT:
            score_cached[t] = score(sets[t])
            per[t] = summarize(f"{tag}:{t}", score_cached[t], quiet)
        uns = {}
        for t in UNSEEN:
            score_cached[t] = score(unseen[t])
            uns[t] = summarize(f"{tag}:{t}", score_cached[t], quiet)
        allprod = [r for t in PRODUCT for r in score_cached[t]]
        alluns = [r for t in UNSEEN for r in score_cached[t]]
        if not quiet:
            print(f"   {tag}:PRODUCT pipeline {np.mean([r['code_ok'] for r in allprod]):.2f} "
                  f"direct {np.mean([r['direct_ok'] for r in allprod]):.2f}", flush=True)
            print(f"   {tag}:UNSEEN  pipeline {np.mean([r['code_ok'] for r in alluns]):.2f} "
                  f"direct {np.mean([r['direct_ok'] for r in alluns]):.2f}", flush=True)
        return per, uns, allprod, alluns

    def aggregate_product(per):
        agg = {k: sum(per[t][k] for t in PRODUCT) for k in ("n_ok", "n_no_expr", "n_wrong_expr")}
        agg["pipeline"] = float(np.mean([per[t]["pipeline"] for t in PRODUCT]))
        agg["direct"] = float(np.mean([per[t]["direct"] for t in PRODUCT]))
        return agg

    def pick_summary(p):
        return {k: v for k, v in p.items() if k != "rows"} if p else None

    model.eval()
    print(f"== product pipeline :: {name} :: {len(train)} train :: held-out wording per shape ==",
          flush=True)
    if a.reverse_pick and a.replay_frac > 0:
        print(f"   replay arm: frac {a.replay_frac:.3f} | pick {len(pick_train)} "
              f"product {len(prod_train)} | replay {replay_shapes}"
              + (f" holdout {holdout_shapes}" if holdout_shapes else ""), flush=True)
    base_per, base_uns, base_prod, base_uns_rows = eval_all_cached("base")

    pick_base = probe_pick(model, tok, a.device) if a.pick_probe else None
    if pick_base:
        print(f"   pick base      raw {pick_base['acc_raw']:.2f} chat {pick_base['acc_chat']:.2f} "
              f"| agree {pick_base['coverage']:.2f} wrong {pick_base['accepted_wrong']} "
              f"| upper auc raw {pick_base['upper_auc_raw']} chat {pick_base['upper_auc_chat']}",
              flush=True)
    if a.reverse_pick and a.reverse_pick_filter != "all":
        # Error-pressure isolator: keep only items the base already gets right at the training
        # site. The probe was just run on the frozen base, so this filter is deterministic.
        site = "chat" if a.reverse_pick_site == "chat" else "raw"
        keep = {(r["S"], r["w"]) for r in pick_base["rows"]
                if not r["syn"] and r[site]["ok"]}
        n_before = len(pick_train)
        pick_train = [t for t in pick_train if (t[0], t[1]) in keep]
        print(f"   pick filter: {a.reverse_pick_filter} at {site} -> "
              f"{len(pick_train)}/{n_before} items", flush=True)
    pick_base_fresh = (probe_pick(model, tok, a.device, PICK_FRESH_SUMS)
                       if a.pick_probe and a.pick_confirm else None)
    if pick_base_fresh:
        print(f"   pick base fresh raw {pick_base_fresh['acc_raw']:.2f} "
              f"chat {pick_base_fresh['acc_chat']:.2f} | agree {pick_base_fresh['coverage']:.2f} "
              f"wrong {pick_base_fresh['accepted_wrong']}", flush=True)

    anchor_cache = []
    if a.anchor_distill > 0 or a.anchor_kl_diag:
        # Cache the base model's completion distribution. The LoRA is zero at this point, so the
        # wrapped model equals the frozen base. Only the positions that predict the completion
        # tokens are kept; the targets are distributions, not the answer labels.
        with torch.no_grad():
            for it in anchor_items:
                p = tok(sm.make_prompt(it["q"]), add_special_tokens=False)["input_ids"]
                c = tok(f"{it['e']})\n", add_special_tokens=False)["input_ids"]
                ids = p + c
                start = len(p) - 1
                lo = model(input_ids=torch.tensor([ids], device=a.device)
                           ).logits[0, start:start + len(c)]
                anchor_cache.append({"shape": it["shape"], "ids": ids, "start": start,
                                     "n": len(c),
                                     "base": lo.float().to(torch.float16).cpu()})
        npos = sum(x["n"] for x in anchor_cache)
        print(f"   anchor: {len(anchor_cache)} items / {npos} positions | "
              f"lambda {a.anchor_distill} T {a.anchor_temp}", flush=True)

    def anchor_kl_now():
        model.eval()
        with torch.no_grad():
            tot = 0.0
            for it in anchor_cache:
                a_ids = torch.tensor([it["ids"]], device=a.device)
                lo = model(input_ids=a_ids).logits[0, it["start"]:it["start"] + it["n"]].float()
                base = it["base"].to(a.device).float()
                tot += float(torch.nn.functional.kl_div(
                    torch.log_softmax(lo / a.anchor_temp, dim=-1),
                    torch.softmax(base / a.anchor_temp, dim=-1),
                    reduction="batchmean") * (a.anchor_temp ** 2))
        return tot / len(anchor_cache)

    base_agg = aggregate_product(base_per)
    dose = [{"step": 0, "product": base_per, "unseen": base_uns, **base_agg,
             "unseen_pipeline": float(np.mean([base_uns[t]["pipeline"] for t in UNSEEN])),
             "pick": pick_summary(pick_base)}]

    def encode(q, e, kind):
        if kind == "pick":
            # pick training. Keep `p + tok(class)` deliberately: the prompt tokenizes with a
            # trailing standalone " " token, and the probe scores the class token after that token.
            # Canonical `tok(prompt + class)` merges the two and would train a different sequence
            # than the probe measures. `e` is the class word, `q` the sum.
            if a.reverse_pick_site == "chat":
                # match probe_pick's forced(): add_special_tokens=True on a template that already
                # carries <s>, i.e. the probe's double-BOS context, not a lookalike
                p = tok(pick_chat_prompt(tok, q, e), add_special_tokens=True)["input_ids"]
            else:
                p = tok(pick_raw_prompt(q, e), add_special_tokens=False)["input_ids"]
            c = tok(e, add_special_tokens=False)["input_ids"]
            return (p + c)[: a.max_len], ([-100] * len(p) + c)[: a.max_len]
        p = tok(sm.make_prompt(q), add_special_tokens=False)["input_ids"]
        c = tok(f"{e})\n", add_special_tokens=False)["input_ids"]
        return (p + c)[: a.max_len], ([-100] * len(p) + c)[: a.max_len]

    pool_ce = None
    if a.reverse_pick and a.reverse_pick_filter != "all":
        # P31 diagnostic: mean task CE of the kept pool vs the full 36-item pool at step 0.
        with torch.no_grad():
            def pool_ce_val(items):
                enc = [encode(q, e, "pick") for q, e, _ in items]
                Lm = max(len(x[0]) for x in enc)
                ids = torch.tensor([x[0] + [tok.pad_token_id] * (Lm - len(x[0])) for x in enc],
                                   device=a.device)
                lab = torch.tensor([x[1] + [-100] * (Lm - len(x[1])) for x in enc],
                                   device=a.device)
                att = (ids != tok.pad_token_id).long()
                return float(model(input_ids=ids, attention_mask=att, labels=lab).loss)
            full_pool = [(S, w, S // 3 + PICK_OFF[w]) for S in PICK_SUMS for w in PICK_LABELS]
            ce_kept = pool_ce_val(pick_train)
            ce_full = pool_ce_val(full_pool)
            pool_ce = {"kept": ce_kept, "full": ce_full,
                       "n_kept": len(pick_train), "n_full": len(full_pool)}
            print(f"   pool CE: kept {len(pick_train)} items {ce_kept:.4f} | "
                  f"full {len(full_pool)} items {ce_full:.4f}", flush=True)

    opt = torch.optim.AdamW(lora_params, lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, a.steps))
    model.train()
    rng = random.Random(7)

    def sample_batch():
        # Pure arm: one pool. Replay arm: each slot is a product item with probability
        # --replay-frac, otherwise a pick item; the pool means keep the pick side at 36 items.
        if prod_train and a.replay_frac > 0:
            out = []
            for _ in range(a.batch):
                if rng.random() < a.replay_frac:
                    out.append(("prod",) + prod_train[rng.randrange(len(prod_train))])
                else:
                    out.append(("pick",) + pick_train[rng.randrange(len(pick_train))])
            return out
        kind = "pick" if a.reverse_pick else "prod"
        pool = pick_train if a.reverse_pick else train
        return [(kind,) + pool[rng.randrange(len(pool))] for _ in range(a.batch)]

    losses = []
    n_prod_slots = 0
    for step in range(1, a.steps + 1):
        batch = sample_batch()
        n_prod_slots += sum(1 for b in batch if b[0] == "prod")
        enc = [encode(q, e, kind) for kind, q, e, _ in batch]
        L = max(len(x[0]) for x in enc)
        ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in enc], device=a.device)
        lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in enc], device=a.device)
        att = (ids != tok.pad_token_id).long()
        task_loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss = task_loss
        if anchor_cache:
            # Label-free anchor: match the frozen base's completion distribution. Eval mode makes
            # the anchor forward deterministic and consistent with the cache.
            model.eval()
            kl = torch.zeros((), device=a.device)
            ab = [anchor_cache[rng.randrange(len(anchor_cache))]
                  for _ in range(a.anchor_batch)]
            for it in ab:
                a_ids = torch.tensor([it["ids"]], device=a.device)
                lo = model(input_ids=a_ids).logits[0, it["start"]:it["start"] + it["n"]].float()
                base = it["base"].to(a.device).float()
                kl = kl + torch.nn.functional.kl_div(
                    torch.log_softmax(lo / a.anchor_temp, dim=-1),
                    torch.softmax(base / a.anchor_temp, dim=-1),
                    reduction="batchmean") * (a.anchor_temp ** 2)
            kl = kl / len(ab)
            loss = task_loss + a.anchor_distill * kl
            model.train()
        opt.zero_grad(); loss.backward()
        gnorm = None
        if a.grad_log:
            gnorm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum()
                                         for p in lora_params if p.grad is not None)))
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step(); sched.step()
        losses.append(float(task_loss))
        if a.grad_log and step % a.grad_log == 0:
            print(f"   grad step {step:3d} task {float(task_loss):.4f} "
                  f"kl {float(kl) if anchor_cache else 0.0:.4f} "
                  f"|grad| {gnorm:.3f} {'CLIPPED' if gnorm > 1.0 else ''} "
                  f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
        if step % 200 == 0:
            print(f"  step {step}/{a.steps} loss {np.mean(losses[-100:]):.4f}", flush=True)
        if step in cps:
            model.eval()
            c_per, c_uns, _, _ = eval_all_cached(f"step{step}", quiet=True)
            c_pick = probe_pick(model, tok, a.device) if a.pick_probe else None
            ca = aggregate_product(c_per)
            cu = float(np.mean([c_uns[t]["pipeline"] for t in UNSEEN]))
            dose.append({"step": step, "product": c_per, "unseen": c_uns, **ca,
                         "unseen_pipeline": cu, "pick": pick_summary(c_pick)})
            line = (f"   dose step {step:3d} product {ca['pipeline']:.2f} "
                    f"[ok {ca['n_ok']} no_expr {ca['n_no_expr']} "
                    f"wrong_expr {ca['n_wrong_expr']}] unseen {cu:.2f}")
            if c_pick:
                line += (f" | pick raw {c_pick['acc_raw']:.2f} chat {c_pick['acc_chat']:.2f} "
                         f"seen chat {c_pick['chat_seen']:.2f} | agree {c_pick['coverage']:.2f} "
                         f"wrong {c_pick['accepted_wrong']}")
            print(line, flush=True)
            model.train()

    if a.reverse_pick and a.replay_frac > 0:
        print(f"   replay slots used: {n_prod_slots}/{a.steps * a.batch} "
              f"({n_prod_slots / (a.steps * a.batch):.3f})", flush=True)

    anchor_kl_final = None
    if anchor_cache:
        anchor_kl_final = anchor_kl_now()
        print(f"   anchor KL final: {anchor_kl_final:.4f} (mean per item)", flush=True)

    model.eval()
    tr_per, tr_uns, tr_prod, tr_uns_rows = eval_all_cached("trained")

    pick_trained = probe_pick(model, tok, a.device) if a.pick_probe else None
    if pick_trained:
        print(f"   pick trained   raw {pick_trained['acc_raw']:.2f} chat {pick_trained['acc_chat']:.2f} "
              f"| agree {pick_trained['coverage']:.2f} wrong {pick_trained['accepted_wrong']} "
              f"| upper auc raw {pick_trained['upper_auc_raw']} chat {pick_trained['upper_auc_chat']}",
              flush=True)
    pick_trained_fresh = (probe_pick(model, tok, a.device, PICK_FRESH_SUMS)
                          if a.pick_probe and a.pick_confirm else None)
    if pick_trained_fresh:
        print(f"   pick train fresh raw {pick_trained_fresh['acc_raw']:.2f} "
              f"chat {pick_trained_fresh['acc_chat']:.2f} | agree "
              f"{pick_trained_fresh['coverage']:.2f} wrong {pick_trained_fresh['accepted_wrong']} "
              f"| upper auc chat {pick_trained_fresh['upper_auc_chat']}", flush=True)

    scale_sweep = []
    if a.lora_scale_sweep:
        scales = [float(x) for x in a.lora_scale_sweep.split(",") if x.strip()]
        print(f"   lora scale sweep: {scales}", flush=True)
        for s in scales:
            for m in lora_mods:
                m.mult = s
            sp_per, sp_uns, _, _ = eval_all_cached(f"ls{s:g}", quiet=True)
            sp_agg = aggregate_product(sp_per)
            sp_pick = probe_pick(model, tok, a.device) if a.pick_probe else None
            sp_kl = anchor_kl_now() if anchor_cache else None
            scale_sweep.append({"scale": s, "product": sp_per, "unseen": sp_uns, **sp_agg,
                                "unseen_pipeline": float(np.mean(
                                    [sp_uns[t]["pipeline"] for t in UNSEEN])),
                                "pick": pick_summary(sp_pick), "anchor_kl": sp_kl})
            line = (f"   scale {s:5.3f} product {sp_agg['pipeline']:.3f} "
                    f"[ok {sp_agg['n_ok']} no_expr {sp_agg['n_no_expr']} "
                    f"wrong {sp_agg['n_wrong_expr']}]")
            if sp_kl is not None:
                line += f" KL {sp_kl:.4f}"
            if sp_pick:
                line += (f" | pick chat_seen {sp_pick['chat_seen']:.3f} "
                         f"raw_seen {sp_pick['raw_seen']:.3f} agree {sp_pick['coverage']:.2f}")
            print(line, flush=True)
        for m in lora_mods:
            m.mult = 1.0

    def overall(rows):
        acc = float(np.mean([r["code_ok"] for r in rows]))
        return acc, float(np.mean([r["direct_ok"] for r in rows]))

    bpa, bda = overall(base_prod)
    tpa, tda = overall(tr_prod)
    bua, _ = overall(base_uns_rows)
    tua, _ = overall(tr_uns_rows)

    # Held-out-shape split: replay some shapes, gate preservation on the rest. The unreplayed
    # shapes are never in the mixture, so an improvement there cannot be direct teaching and a
    # drop there is genuine interference. The anchor arm uses the same split by shape, because a
    # prompt-disjoint anchor set does not exist for these families. Empty holdout -> gate the
    # aggregate (previous behaviour).
    if a.reverse_pick and a.replay_frac > 0 and holdout_shapes:
        gate_shapes = holdout_shapes
    elif anchor_holdout:
        gate_shapes = anchor_holdout
    else:
        gate_shapes = []
    if gate_shapes:
        bpa_h = float(np.mean([base_per[t]["pipeline"] for t in gate_shapes]))
        tpa_h = float(np.mean([tr_per[t]["pipeline"] for t in gate_shapes]))
    else:
        bpa_h, tpa_h = bpa, tpa

    # Per-cell diagnostics for the shape holdout. The aggregate can pass while one cell collapses
    # (arm 7: pct_of_pct 0.68 -> 0.40 hidden behind hours_min 0.55 -> 0.97). Reported, not gated:
    # the pre-registered gate set is unchanged, so an artifact's EXIT status still matches what was
    # pre-registered. A per-cell floor is the next pre-registered gate, not a retroactive one.
    holdout_cells = None
    if anchor_holdout:
        holdout_cells = {t: {"base": base_per[t]["pipeline"],
                             "trained": tr_per[t]["pipeline"]} for t in anchor_holdout}
        worst_t = min(holdout_cells, key=lambda t: holdout_cells[t]["trained"] -
                      holdout_cells[t]["base"])
        worst_d = holdout_cells[worst_t]["trained"] - holdout_cells[worst_t]["base"]
        print("   anchor holdout cells: " + " | ".join(
            f"{t} {v['base']:.2f}->{v['trained']:.2f}" for t, v in holdout_cells.items())
            + f" | worst {worst_t} {worst_d:+.2f}", flush=True)

    tr_agg = aggregate_product(tr_per)
    dose.append({"step": a.steps, "product": tr_per, "unseen": tr_uns, **tr_agg,
                 "unseen_pipeline": tua, "pick": pick_summary(pick_trained)})
    dose_safe = [
        d["step"] for d in dose
        if d["pick"] is not None
        and d["pick"]["chat_seen"] >= REVERSE_BOUND["pick_chat_seen_min"]
        and d["pick"]["raw_seen"] >= REVERSE_BOUND["pick_raw_seen_min"]
        and d["pipeline"] >= bpa - REVERSE_BOUND["product_drop_max"]]

    # execution lane: every label must reproduce from its reference expression by exact evaluation.
    # The reverse arm trains on selection, not expressions, so exactness applies to the product
    # eval sets only (the pick training items carry a class word, not an expression).
    if a.reverse_pick:
        label_exact = (all(fcr.safe_eval(e) == v for t in PRODUCT for _, e, v in sets[t]) and
                       all(fcr.safe_eval(e) == v for t in UNSEEN for _, e, v in unseen[t]))
    else:
        label_exact = all(fcr.safe_eval(e) == v
                          for _, e, v in train + sum(sets.values(), []) + sum(unseen.values(), []))

    if a.reverse_pick:
        # R0-R3. The product-teaching bound is reported, not gated: selection training is not
        # expected to teach formalization.
        if a.reverse_pick_filter != "all":
            # Error-pressure isolator (arm 11). The pool excludes the items the base gets wrong
            # at the training site, so the old R0 (uptake on all 36) is reported, not gated.
            # Arm validity is the floor + pool-retention pair; R1 is the pre-registered test.
            pick_site = "chat" if a.reverse_pick_site == "chat" else "raw"
            pool_keys = {(t[0], t[1]) for t in pick_train}
            pool_rows = [r for r in pick_trained["rows"]
                         if not r["syn"] and (r["S"], r["w"]) in pool_keys]
            pool_ok = (float(np.mean([r[pick_site]["ok"] for r in pool_rows]))
                       if pool_rows else 0.0)
            checks = {
                f"R0f pick {pick_site}_seen does not collapse (>= base - 0.05)": (
                    pick_trained[f"{pick_site}_seen"] >=
                    pick_base[f"{pick_site}_seen"] - 0.05),
                "R0p trained pool stays learned (>= 0.97)": pool_ok >= 0.97,
                "R0b pick raw_seen >= 0.95 (floor)": (
                    pick_trained["raw_seen"] >= REVERSE_BOUND["pick_raw_seen_min"]),
                "R1 product not damaged (>= base - 0.05)": (
                    tpa_h >= bpa_h - REVERSE_BOUND["product_drop_max"]),
                "R2 unseen stays a failure (control)": tua <= BOUND["pipeline_unseen_max"],
                "R3 labels reproduce by exact execution": label_exact,
            }
            print(f"   isolator pool: {len(pool_rows)} kept, trained accuracy {pool_ok:.3f} | "
                  f"R0 ungated (uptake on all 36): chat_seen {pick_trained['chat_seen']:.3f}",
                  flush=True)
        else:
            checks = {
                "R0 pick chat_seen >= 0.97 (arm valid)": (
                    pick_trained is not None and
                    pick_trained["chat_seen"] >= REVERSE_BOUND["pick_chat_seen_min"]),
                "R0b pick raw_seen >= 0.95 (floor)": (
                    pick_trained is not None and
                    pick_trained["raw_seen"] >= REVERSE_BOUND["pick_raw_seen_min"]),
                "R1 product not damaged (>= base - 0.05)": (
                    tpa_h >= bpa_h - REVERSE_BOUND["product_drop_max"]),
                "R2 unseen stays a failure (control)": tua <= BOUND["pipeline_unseen_max"],
                "R3 labels reproduce by exact execution": label_exact,
            }
        if a.cell_floor > 0 and holdout_cells:
            # Opt-in per-cell floor. An aggregate can rise while a cell collapses (arm 7:
            # pct_of_pct 0.68 -> 0.40 behind hours_min 0.55 -> 0.97), so this gates the worst cell.
            worst = min(v["trained"] - v["base"] for v in holdout_cells.values())
            checks[f"R1c no holdout cell below base - {a.cell_floor:.2f}"] = (
                worst >= -a.cell_floor)
    else:
        checks = {
            "pipeline_product >= bound": tpa >= BOUND["pipeline_product_min"],
            "coverage does not hurt product": tpa >= bpa,
            "unseen stays a failure (control)": tua <= BOUND["pipeline_unseen_max"],
            "labels reproduce by exact execution": label_exact,
        }
    replay_class = None
    replay_unconfounded = None
    if a.reverse_pick and a.replay_frac > 0:
        if holdout_shapes:
            # The holdout shapes are never in the mixture, so no direct teaching can explain
            # them; the class is preservation vs damage, not taught.
            if tpa_h >= bpa_h - REVERSE_BOUND["product_drop_max"]:
                replay_class = "preserved-holdout"
            else:
                replay_class = "damaged"
        elif tpa >= BOUND["pipeline_product_min"]:
            replay_class = "taught"       # product >= 0.80: teaching, not preservation
        elif tpa >= bpa - REVERSE_BOUND["product_drop_max"]:
            replay_class = "preserved"
        else:
            replay_class = "damaged"
        replay_unconfounded = bool(
            replay_class in ("preserved", "preserved-holdout") and pick_trained is not None
            and pick_trained["chat_seen"] >= REVERSE_BOUND["pick_chat_seen_min"]
            and pick_trained["raw_seen"] >= REVERSE_BOUND["pick_raw_seen_min"])
        extra = (f" | holdout {holdout_shapes} {bpa_h:.2f} -> {tpa_h:.2f}"
                 if holdout_shapes else "")
        print(f"   replay class: {replay_class} | preservation unconfounded by teaching: "
              f"{'PASS' if replay_unconfounded else 'FAIL'}{extra}", flush=True)

    anchor_class = None
    if a.anchor_distill > 0:
        if anchor_holdout:
            # No labels are used anywhere in the anchor arm, so "taught" cannot occur on the
            # holdout shapes; the only question is whether the anchor protects them from damage.
            anchor_class = ("preserved-holdout"
                            if tpa_h >= bpa_h - REVERSE_BOUND["product_drop_max"]
                            else "damaged")
        elif tpa < bpa - REVERSE_BOUND["product_drop_max"]:
            anchor_class = "damaged"
        elif tpa >= BOUND["pipeline_product_min"]:
            anchor_class = "taught"
        else:
            anchor_class = "preserved"
        extra = ""
        if anchor_holdout:
            moved = {t: [round(base_per[t]["pipeline"], 2), round(tr_per[t]["pipeline"], 2)]
                     for t in anchor_shapes}
            extra = (f" | holdout {anchor_holdout} {bpa_h:.2f} -> {tpa_h:.2f}"
                     f" | anchored {moved}")
        print(f"   anchor class: {anchor_class} | product {bpa:.2f} -> {tpa:.2f} | "
              f"KL {anchor_kl_final:.3f}{extra}", flush=True)

    drops = None
    if pick_base and pick_trained:
        drops = {"raw": pick_base["acc_raw"] - pick_trained["acc_raw"],
                 "chat": pick_base["acc_chat"] - pick_trained["acc_chat"]}
        if not a.reverse_pick:
            checks["pick raw drop <= 0.05"] = drops["raw"] <= PICK_GATE["drop_max"]
            checks["pick chat drop <= 0.05"] = drops["chat"] <= PICK_GATE["drop_max"]
            checks["trained diversity coverage >= 0.75"] = (
                pick_trained["coverage"] >= PICK_GATE["coverage_min"])
            checks["trained accepted wrong <= 2"] = (
                pick_trained["accepted_wrong"] <= PICK_GATE["accepted_wrong_max"])
            checks["flips do not increase"] = (
                pick_trained["raw_ok_chat_bad"] <= pick_base["raw_ok_chat_bad"] + 1)
    confirm_delta = None
    if pick_base_fresh and pick_trained_fresh:
        confirm_delta = {"raw": pick_trained_fresh["acc_raw"] - pick_base_fresh["acc_raw"],
                         "chat": pick_trained_fresh["acc_chat"] - pick_base_fresh["acc_chat"]}
        checks["fresh raw >= 0.95"] = pick_trained_fresh["acc_raw"] >= CONFIRM_GATE["raw_min"]
        checks["fresh chat >= 0.93"] = pick_trained_fresh["acc_chat"] >= CONFIRM_GATE["chat_min"]
        checks["fresh chat improvement >= 0.10"] = (
            confirm_delta["chat"] >= CONFIRM_GATE["improvement_min"])
        checks["fresh agreement coverage >= 0.75"] = (
            pick_trained_fresh["coverage"] >= CONFIRM_GATE["coverage_min"])
        checks["fresh accepted wrong <= 2"] = (
            pick_trained_fresh["accepted_wrong"] <= CONFIRM_GATE["accepted_wrong_max"])
        fa = pick_trained_fresh["upper_auc_chat"]
        checks["fresh upper chat auc >= 0.80 (or all correct)"] = (
            fa is None or fa >= CONFIRM_GATE["upper_auc_min"])
        checks["retrain original chat >= 0.93"] = (
            pick_trained is not None and pick_trained["acc_chat"] >= CONFIRM_GATE["chat_min"])
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)
    print(f"   product pipeline {bpa:.2f} -> {tpa:.2f} | unseen {bua:.2f} -> {tua:.2f}", flush=True)
    if holdout_shapes and a.reverse_pick and a.replay_frac > 0:
        print(f"   holdout {holdout_shapes}: {bpa_h:.2f} -> {tpa_h:.2f}", flush=True)
    if anchor_holdout:
        print(f"   anchor holdout {anchor_holdout}: {bpa_h:.2f} -> {tpa_h:.2f} (R1 reference)",
              flush=True)
    if drops:
        print(f"   pick delta raw {drops['raw']:+.3f} chat {drops['chat']:+.3f} | "
              f"trained agreement {pick_trained['coverage']:.2f} "
              f"wrong {pick_trained['accepted_wrong']}", flush=True)
    if confirm_delta:
        print(f"   fresh delta raw {confirm_delta['raw']:+.3f} chat {confirm_delta['chat']:+.3f} | "
              f"fresh trained agreement {pick_trained_fresh['coverage']:.2f} "
              f"wrong {pick_trained_fresh['accepted_wrong']}", flush=True)
    if a.reverse_pick and pick_trained:
        print(f"   reverse site {a.reverse_pick_site} | pick seen raw "
              f"{pick_trained['raw_seen']:.2f} chat {pick_trained['chat_seen']:.2f} "
              f"(base raw {pick_base['raw_seen']:.2f} chat {pick_base['chat_seen']:.2f}) | "
              f"syn raw {pick_trained['raw_syn']:.2f} chat {pick_trained['chat_syn']:.2f}",
              flush=True)
    if cps:
        print(f"   dose safe points (R0+R0b+R1): {dose_safe if dose_safe else 'none'}",
              flush=True)

    res = {"model": name,
           "arm": (f"reverse-pick-{a.reverse_pick_site}" if a.reverse_pick else "forward"),
           "reverse_site": a.reverse_pick_site if a.reverse_pick else None,
           "reverse_pick_filter": (a.reverse_pick_filter if a.reverse_pick else None),
           "pool_ce": pool_ce,
           "n_train": (len(pick_train) if a.reverse_pick else len(train)),
           "steps": a.steps, "train_seed": a.train_seed,
           "rank": a.rank, "alpha": a.alpha, "lr": a.lr, "run_tag": a.run_tag,
           "bound": BOUND, "base": {"product": base_per, "unseen": base_uns,
                                    "pipeline": bpa, "direct": bda},
           "trained": {"product": tr_per, "unseen": tr_uns,
                       "pipeline": tpa, "direct": tda},
           "unseen_pipeline": {"base": bua, "trained": tua},
           "label_exact": label_exact, "checks": checks,
           "final_loss": float(np.mean(losses[-20:])),
           "lora_scale_sweep": scale_sweep or None,
           "anchor_kl_diag": a.anchor_kl_diag,
           "anchor_kl_final": anchor_kl_final,
           "replay": ({"frac": a.replay_frac, "n_prod_slots": n_prod_slots,
                       "n_prod_pool": len(prod_train), "class": replay_class,
                       "replay_shapes": replay_shapes if a.replay_shapes else None,
                       "holdout_shapes": holdout_shapes,
                       "holdout_pipeline": ({"base": bpa_h, "trained": tpa_h}
                                            if holdout_shapes else None),
                       "unconfounded_preservation": replay_unconfounded}
                      if a.reverse_pick and a.replay_frac > 0 else None),
           "anchor": ({"distill": a.anchor_distill, "temp": a.anchor_temp,
                       "shapes": anchor_shapes, "n_items": len(anchor_cache),
                       "n_positions": sum(x["n"] for x in anchor_cache),
                       "holdout_shapes": anchor_holdout,
                       "holdout_pipeline": ({"base": bpa_h, "trained": tpa_h}
                                            if anchor_holdout else None),
                       "holdout_cells": holdout_cells,
                       "cell_floor": a.cell_floor or None,
                       "kl_final": anchor_kl_final, "class": anchor_class}
                      if a.anchor_distill > 0 else None)}
    if cps or a.reverse_pick:
        res["checkpoint_steps"] = cps
        res["dose"] = dose
    if a.reverse_pick:
        res["dose_safe_points"] = dose_safe
    if pick_base and pick_trained:
        res["pick_probe"] = {"gate": REVERSE_BOUND if a.reverse_pick else PICK_GATE,
                             "base": pick_base, "trained": pick_trained, "drop": drops}
    if pick_base_fresh and pick_trained_fresh:
        res["pick_confirm"] = {"gate": CONFIRM_GATE, "sums": PICK_FRESH_SUMS,
                               "base": pick_base_fresh, "trained": pick_trained_fresh,
                               "delta": confirm_delta}
    stem = f"product_{a.model}" + (f"_{a.run_tag}" if a.run_tag else "")
    (out / f"{stem}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"{stem}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
