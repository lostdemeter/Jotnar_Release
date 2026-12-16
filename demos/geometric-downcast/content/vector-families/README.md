# Vector and field families — the data foundation for L2 and L4

L2's second half (a type-aware metric beats a scalar) is untestable on the current actuator because
selection saturates at lr 1e-6: there is no contract that costs real learning, so there is no
task-progress tradeoff to measure. L4 needs families with per-cell power. Both want the same thing:
exact integer kernels that the base model neither already solves nor cannot solve at all.

The candidates are the primitives a 2D field theory is written in, so a later Maxwell-style test and
this foundation share machinery instead of being two piles.

| family | question | exact kernel |
|---|---|---|
| `dot2` | u · v | `a*c + b*d` |
| `det2` | determinant of 2×2 / z of u × v | `a*d - b*c` |
| `div2` | divergence of `F = (a*x+b*y, c*x+d*y)` | `a + d` |
| `curl2z` | z-component of curl of the same field | `c - b` |
| `grad2d` | gradient dotted with a vector, `V = a*x+b*y` | `a*c + b*d` |
| `ceil_ctrl` | hours and minutes to minutes (harness control) | `h*60 + m` |
| `det3` | determinant of a 3×3 (floor control) | six terms |

`grad2d` deliberately shares `dot2`'s kernel and expression. It differs only in surface, so the pair
measures whether the physics dressing is free at fixed kernel.

## v1 is INVALID and is not interpreted

The first run (`--draw probe`, expression contract only) failed its own pre-registered control:
`ceil_ctrl >= 0.95` came out at Mistral 0.60 and Qwen 0.883, and Mistral had 60/60 parse failures on
`div2`, `grad2d` and `det3`. Under P58 that makes the probe invalid, so the candidate accuracies
(`dot2` 0.333, `det2` 0.050, …) are **not** results. The artifacts are kept here:
`vecprobe_*_probe_*.json`, `vecprobe_*.txt`.

Raw-completion capture (`vecdiag_*.txt`) showed both causes were mine, not the models':

- **Mistral formalises symbolically instead of substituting.** It writes
  `u[0]*v[0] + u[1]*v[1]`, `divergence(F)`, `determinant(...)`, `directional_derivative(...)`. The
  exact evaluator cannot run any of those, so they scored as parse failures. The prompt had not
  forbidden variables or function calls.
- **`grad2d` was ambiguous.** "Directional derivative along (c, d)" conventionally means along the
  *unit* vector, so the normalised reading is correct and the kernel's unnormalised dot is not.
  Qwen tried to normalise — which is the right instinct. This was a defect in the question.
- **`det2` w2 invited "0".** For 2D vectors the z-component of the cross product was not stated as
  embedded in 3D, and Qwen answered 0. Partly a real conceptual error, partly provoked wording.

This is the control doing its job: the probe refused to produce a difficulty ranking from a broken
instrument, and the failure named the defect.

## v2 pre-registration

v2 keeps P55–P58 and their thresholds unchanged, repairs only the instrument, and adds P59 (withdrawn
below). It runs on a **fresh draw** (seeds 11000) that no earlier run had seen; the v1 draw (7000) is
retired and the `reserve` draw (9000) stays untouched for a later training arm.

- `expr` contract: "using only the given numbers (no variable names, no function calls)".
- `grad2d` asks for `grad V` dotted with the vector — same kernel, unambiguous.
- `det2` w2 states the 3D embedding with `z = 0`.
- both contracts run on the same items.

| prediction | claim | falsifier |
|---|---|---|
| P55 | some of {dot2, det2, div2, curl2z} has `acc_expr` in 0.10–0.90 on Mistral | all ≥ 0.95 or all ≤ 0.05 |
| P56 | `dot2` > `curl2z` and `dot2` > `div2` on both models | either operator ≥ `dot2` |
| P57 | \|`grad2d` − `dot2`\| ≥ 0.10 on at least one model | < 0.10 on both |
| P58 | `ceil_ctrl` ≥ 0.95 and `det3` ≤ 0.50, else INVALID | either control fails |
| ~~P59~~ | ~~every family with `acc_int` ≥ 0.50 has `acc_int − acc_expr` ≤ 0.30~~ | withdrawn: vacuous guard and wrong sign |
| P60 (v3) | some family with `acc_expr` ≥ 0.90 and int compliance ≥ 0.90 has `acc_expr − acc_int` ≥ 0.30 | none does |

P59 was the measurable form of the project's central division of labour, and it was the wrong
measurement: the v2 data shows the model formalising correctly and computing incorrectly, so P60
measures the computation penalty instead. v3 runs both contracts at the **chat site**, with the `expr`
prompt taken from the project's own `frame_chat.direct_user` seam ("one line of Python … no variables,
loops, or comprehensions") and a no-working instruction for `int`. The `int` contract is strict — the
whole completion must be the integer — with compliance reported, plus a non-gating `acc_lead` reading
(first line if it is a bare integer) so the penalty is visible under a contract the models actually
follow.

v3 reuses the v2 draw deliberately: site is the new factor, and pairing items across sites removes
item difficulty from the comparison. The cost is that v3's accuracies are not independent of v2's and
are not a fresh difficulty estimate.

## v2 results — Qwen has headroom, Mistral does not

Run on the fresh draw (seeds 11000), raw site, `expr` and `int` on the same items, 20 per
(family, wording).

| family | Qwen-7B `expr` | Mistral-7B `expr` | Mistral `expr` parse-fail |
|---|---:|---:|---:|
| `dot2` | 1.000 | 0.933 | 0.000 |
| `det2` | **0.683** | 0.450 | 0.350 |
| `div2` | **0.150** | 0.000 | 0.983 |
| `curl2z` | **0.317** | 0.017 | 0.667 |
| `grad2d` | 0.983 | 0.400 | 0.267 |
| `ceil_ctrl` | 0.983 | 0.467 | 0.033 |
| `det3` | 0.283 | 0.000 | 0.483 |

**Qwen-7B is VALID.** P55 passes with `det2` 0.683, `div2` 0.150 and `curl2z` 0.317 in band, P56
passes, P58 passes (controls 0.983 / 0.283), and **P57 is falsified**: `grad2d` 0.983 against `dot2`
1.000 is 0.017, not the ≥ 0.10 the prediction needed. At this scale the physics dressing is free when
the kernel is identical — the capability lives in the kernel, not the surface. That is a negative
result about surface sensitivity and it is recorded as one.

**Mistral-7B is INVALID**, by `ceil_ctrl` 0.467. Four families fail the parse-rate bound too
(`div2` 0.983, `curl2z` 0.667, `det3` 0.483, `det2` 0.350), so under the pre-registered rule they are
not interpreted. Note that `det2` is numerically in band at 0.450 and is still excluded — the
trust rule runs before the band rule, which is why `banded` is empty rather than `['det2']`.

The pattern inside Mistral is not "cannot write an expression". `dot2` parses at 1.000 and scores
0.933; `grad2d` w1/w2 reach 0.50/0.65. **Correction to an earlier reading of this table:** the first
pass through the dumps suggested Mistral was writing symbolic notation (`divergence(F)`) where
substituted arithmetic was wanted. A six-sample dump per family says otherwise. On `div2`, 5 of the 6
visible completions are **tuples** — `8, 7, 7, 3)`, `33, 22)`, `1, 1, 18, 18)` — and the sixth is a
four-coefficient sum, so the model is returning a vector of derivatives rather than the scalar
`a + d`. On `grad2d` w0, 3 of 6 return the **gradient vector** `(12, 14)` instead of `grad V · d`.
That is a wrong-object failure: the model answers a different question. It is a formalisation failure,
not a notation preference, and v3 tests whether the chat site fixes it. It does not.

**The per-wording spread is the finding, and it is larger than any model effect.**

| family | wording 0 | wording 1 | wording 2 |
|---|---:|---:|---:|
| `det2` | 1.00 | 1.00 | 0.05 |
| `curl2z` | 0.25 | 0.10 | 0.60 |
| `div2` | 0.40 | 0.00 | 0.05 |
| `dot2` | 1.00 | 1.00 | 1.00 |
| `grad2d` | 0.95 | 1.00 | 1.00 |

(Qwen-7B, `expr`.) The same exact kernel, the same items, the same model: accuracy ranges from 0.00
to 1.00 by wording alone. `det2` w2 is the 3D-embedding wording and it collapses to 0.05, which is a
parseable-but-wrong answer stream, not a parse failure. Any claim about "the model can do divergence"
is a claim about a *wording*, and an aggregate over wordings would have hidden this.

**The `int` lane shows the model formalises correctly and computes incorrectly.** Qwen-7B:
`dot2` `expr` 1.000 against `int` 0.283; `grad2d` 0.983 against 0.167. Meanwhile `ceil_ctrl` is
`int` 0.933. So the failure is in the arithmetic, not the formalisation — the model writes
`9*1+5*5` and then answers 56 when the value is 34. Mistral inverts the ordering on the control
(`ceil_ctrl` `int` 0.717 against `expr` 0.467), which is a site effect rather than a capability
ordering.

**P59 is withdrawn.** Its guard (`acc_int` ≥ 0.50) excluded every family, so it passed vacuously;
and its sign was wrong, because the interesting quantity is the computation penalty
`acc_expr − acc_int`, not a formalisation cost. Those `int` numbers also came from a parser that took
the first integer in the completion, which can grab an operand; v3 replaces it with a strict contract
and reports compliance. v3's P60 is the correctly-signed prediction.

## v3 results — the site hypothesis is falsified, and the computation penalty is large

v3 runs both contracts at the **chat site** (the `expr` prompt comes from `frame_chat.direct_user`; the
`int` prompt says "integer answer only, no working") on the same draw, so the two models and the two
sites are paired item-for-item.

| family | Qwen `expr` | Qwen `int` | Qwen penalty | Mistral `expr` | Mistral `int` compliance |
|---|---:|---:|---:|---:|---:|
| `dot2` | 1.000 | 0.133 | **+0.87** | 0.533 | 0.000 |
| `det2` | 0.683 | 0.133 | **+0.55** | 0.317 | 0.000 |
| `div2` | 0.233 | 0.333 | −0.10 | 0.033 | 0.000 |
| `curl2z` | 0.300 | 0.183 | +0.12 | 0.050 | 0.000 |
| `grad2d` | 0.950 | 0.133 | **+0.82** | 0.067 | 0.000 |
| `ceil_ctrl` | 0.983 | 0.933 | +0.05 | 0.550 | 0.000 |
| `det3` | 0.583 | 0.033 | **+0.55** | 0.000 | 0.000 |

Int compliance is 1.000 for every Qwen family: every completion is a bare integer. For Mistral it is
0.000: no completion is a bare integer, so Mistral's strict-int column is not a measurement of
computation at all.

**The site hypothesis is falsified, in the opposite direction.** I predicted Mistral's raw-site failure
was a site effect. At the chat site it gets *worse* on every family (`dot2` 0.933 → 0.533, `grad2d`
0.400 → 0.067) and its `int` compliance is 0. So the code contract is unreachable for Mistral at both
sites tested, and the inventory is Qwen-only. That is the pre-registered falsifier, and it fired.

**The gate says INVALID, and the reason is worth keeping.** P55 passes (banded `det2` 0.683, `div2`
0.233, `curl2z` 0.300), P56 passes, P57 is falsified again (`grad2d` 0.950 vs `dot2` 1.000 = 0.050),
and `ceil_ctrl` passes at 0.983 — but **P58 `det3` ≤ 0.50 fails at 0.583**. Under the
pre-registration that makes v3 INVALID and uninterpreted as a difficulty ranking. The failure is not
noise: `det3` is 0.583 under `expr` and **0.033 under `int`**, with full compliance. A 3×3 determinant
is near-floor for this model when it must produce the number, and mid-range when it may write the
six-term expression. So "hard family" is a *contract-dependent* property, and a floor control defined
on `expr` is not a floor across contracts. The control premise failed; the thresholds did not move.

**P60's condition is met, and I am not recording it as a passed gate.** Qwen's penalty is ≥ 0.30 on
four families — `dot2` +0.87, `grad2d` +0.82, `det2` +0.55, `det3` +0.55 — at compliance 1.000. But v3
returns INVALID, so the honest statement is: *the pre-registered computation penalty is large and
replicates across both sites and four families, on a probe whose floor control failed.* It is a
measurement, not a passing gate.

**The item-level check, because a 0.87 penalty is a large claim.** For `dot2` the model writes
`1*7 + 9*9` correctly 20/20 at the chat site, and under the no-working contract answers `16` for the
same item whose value is 88. Dumped against the deterministic draw: 0/6 correct on the first six
`dot2` items (16 vs 88, 44 vs 34, 27 vs 51, 12 vs 15, 81 vs 63, 32 vs 68) and 0/6 on `det2`. So this
is not a parsing artefact: the model formalises correctly and then produces a wrong integer.

**`det2` w2 is a broken wording, and it is not a capability signal.** At the chat site its three
wordings are 1.00 / 1.00 / 0.05 on Qwen; at the raw site 1.00 / 1.00 / 0.05; on Mistral 0.00 with
20/20 parse failures. The family's 0.683 is an average of two easy cells and one cell that no model
at either site reads. So `det2`'s band membership is an artifact of averaging, and the family is *not*
admitted. Under the "aggregates hide cells" rule, admission needs all three wordings mid-range.

**What is admitted for L2, on cells rather than aggregates:**

| family | chat-site wordings | verdict |
|---|---|---|
| `curl2z` | 0.25 / 0.25 / 0.40 | admitted — uniformly mid-range |
| `div2` | 0.20 / 0.15 / 0.35 | admitted — uniformly mid-range |
| `det2` | 1.00 / 1.00 / 0.05 | rejected — bimodal, w2 broken |
| `dot2`, `grad2d`, `ceil_ctrl` | ≥ 0.95 | rejected — no headroom |
| `det3` | 0.50–0.65 | rejected as a candidate; also fails as the floor control |

The two admitted families are the differential operators — which is convenient, because they are the
primitives a 2D field theory needs.

## Reproduce

```
python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw probe \
    --contracts expr --run-tag vec-probe          # v1 (INVALID; duplicate only)
python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw probe \
    --n-per-wording 5 --dump-raw 2 --run-tag diag  # raw-completion diagnosis
python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw v2 \
    --contracts expr --n-per-wording 5 --dump-raw 6 --run-tag exprdiag2  # why expr fails
python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw v2 \
    --contracts expr,int --run-tag vec-v2
python llm/tools/frame_vector_family_probe.py --model qwen25-7b-instruct --draw v2 \
    --contracts expr,int --run-tag vec-v2
python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw v2 \
    --contracts expr,int --site chat --run-tag vec-v3
python llm/tools/frame_vector_family_probe.py --model qwen25-7b-instruct --draw v2 \
    --contracts expr,int --site chat --run-tag vec-v3
# --dry-run loads the tokenizer and builds the real prompt (chat template included) before stubbing
# generation, so the path can be checked without a GPU
python llm/tools/frame_vector_family_probe.py --model qwen25-7b-instruct --draw v2 \
    --contracts expr,int --site chat --n-per-wording 2 --dry-run
```

## What this does not establish

- **Headroom exists on one model only.** On Qwen-7B at the chat site, `curl2z` and `div2` are
  uniformly mid-range across all three wordings, so L2's actuator precondition is met there and
  nowhere else measured. Mistral is INVALID at both sites, so it contributes no difficulty estimate.
  `det2` is numerically in band but is rejected because one wording is broken on every model at every
  site; the band was an averaging artifact.
- **Headroom is not yet a training result.** An accuracy in 0.10–0.90 says the base model fails a
  measurable fraction of items. It does not say that fine-tuning this family produces a task-progress
  signal that costs anchor KL — that is the L2 measurement, and it has not been made.
- **The per-wording spread is a live threat to any aggregate claim.** With spread up to 0.95 within a
  family, a 3-wording mean is not an estimate of "how good the model is at divergence"; it is a mean
  over three unrelated elicitation successes. This is why admission above is per cell, and it is why
  P55's band test — which reads an aggregate — can pass on a family that should be rejected. P55 is
  weaker than the cell rule and is reported as the weaker test it is.
- **The floor control does not transfer across contracts.** `det3` is 0.033 under `int` and 0.583
  under `expr` on the same items and model. Any future floor control must be specified on the
  contract it is meant to bound. This is a defect in v3's pre-registration, not in the model.
- Integer kernels only. These are the primitives of a 2D field theory, not that theory; a Maxwell test
  would add composition, and composition is what the reverse-direction work already showed must be
  re-gated rather than inherited.
- `acc_int` is not a capability statement in the project's sense: it is the model computing, which is
  the thing the architecture is meant to avoid. It is measured only as the denominator of P60.
- One block per model, greedy decode, small models, and v3's items are not fresh (the v2 draw is
  reused so sites are paired). Selection is acceptance; no certificate applies.
