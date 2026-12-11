# Battery — the coverage rule, tested on three more fresh shapes

`llm/tools/frame_battery.py`, `frame_battery_summary.py`. Artifacts: `battery_*.json`,
`prediction.json`; logs `log_*.txt`.

This asks whether the destruction/preservation result from `../shape-mixture/`,
`../fragility/` and `../prospective/` generalises. Three shapes that appear in no previous
experiment and that the base model already does were screened first, then the prediction was
committed **before** the A/B arms ran.

## Design

    S = 15 families from pct, unit, ratio, diffprod, triple        (fixed)
    A = S + 2 sibling wordings of every target   (21 families)     (target shape covered)
    B = S + 2 control families from mid, pctfee, rev (21)          (target shape not covered)
    base = no training

2400 examples, 400 steps, one deterministic run per arm, 60 eval items per shape per wording.
Evaluation is the **held-out** wording (wording 0); wordings 1–2 are what A trains on.

Pre-registered in `prediction.json` (commit `bd0bb24`, before the A/B run):

    base >= 0.80 for a target to be testable
    A >= 0.90 * base
    B <= 0.30 * base
    A - B >= 0.50
    prediction: all three testable targets pass

## Result — the prediction FAILED

Screening (before registration): `hours_min` 0.97, `tri_perim` 0.92, `money_split` 1.00 — all
three testable.

| target | expr | base | A | B | verdict |
|---|---|---:|---:|---:|---|
| hours_min | `h*60+m` | 0.97 | 1.00 | **1.00** | FAIL (B 1.00 > 0.29; gap 0.00) |
| tri_perim | `a+b+c` | 0.92 | 1.00 | **1.00** | FAIL (B 1.00 > 0.27; gap 0.00) |
| money_split | `n/k` | 1.00 | 1.00 | **1.00** | FAIL (B 1.00 > 0.30; gap 0.00) |

The mechanical gate reports `0/3 passed`, exit 1. **The coverage rule as stated is falsified as a
universal claim**: removing a shape from the mixture did not destroy it for any of these three
targets. Coverage (A) did not hurt anything — but it was not needed.

## What this shows

- **Destruction is not universal.** These three simple shapes are robust to this fine-tuning
  regime even when their template is absent. The rule "absence is the default failure" is
  therefore conditional, not a law. `../fragility/` measured a *mean* relative loss of 0.74 over a
  panel; it did not claim every shape dies, and here three did not.
- **Coverage is safe but not always necessary.** A stayed at 1.00 on every target and on the seen
  set. There is no measured cost to covering shapes you care about; there is just no measured
  benefit when the shape is already robust.
- **Wording still matters inside a shape.** In B, the `money_split` *target* wording stayed 1.00
  while the *sibling* wording fell to 0.20 — same expression template `n/k`, different wording,
  opposite outcomes. That is inconsistent with a clean template-level story and is reported as an
  anomaly, not explained away.

## Design caveat (post-hoc, does not rescue the prediction)

The B control shapes were chosen from the shapes absent from S, but they are not structurally
orthogonal to these simple targets:

- `pctfee = n*(100+p)/100+f` is multiply–add, like `hours_min = h*60+m`
- `mid = (s+d)/2` and `rev = n*100/(100+p)` are divisions, like `money_split = n/k`
- `mid` also contains addition, like `tri_perim = a+b+c`

So B may have preserved the targets because its *control mixture itself* supplies the operator
skeleton. This is a plausible confound, but it is discovered after the fact and is labelled as
such. It does **not** turn the failed prediction into a pass. A clean negative control must hold
operator skeleton fixed and vary only the template, or use a non-arithmetic control; that is a
new experiment, not this one.

A second explanation arrives from `../prospective/`: repeating the `tri_area` design over three
data draws gives B target = 0.20, **1.00**, 0.29 (gap 0.80, **0.00**, 0.71). B is a *stochastic*
destroyer, not a reliable one. So preservation in the battery is consistent with absence being a
risk rather than a guarantee — independently of the skeleton confound. Both are reported; neither
is used to soften the 0/3 verdict.

Note the asymmetry with `../prospective/`: `tri_area = a*b/2` **was** destroyed in B (1.00 → 0.20)
under a similar design, while `tri_perim = a+b+c` was not. Whatever decides fragility is finer
than "operator skeleton" alone.

## Consequence for the rule

Restate it as measured, not as a law:

> Covering a shape in the mixture preserves it. Not covering it *may* destroy it; whether it does
> depends on the shape and on what else is in the mixture. Simple shapes can survive absence.

The product advice is unchanged and now doubly supported: covering the shapes you care about never
hurt in any arm here, and it is the only measured lever that recovers a shape the base lacks
(`../prospective/`: 0.05 → 0.96).

## Reproduce

```
python llm/tools/frame_battery.py --mode base --shapes hours_min,tri_perim,money_split
# commit prediction.json BEFORE the next two lines
python llm/tools/frame_battery.py --mode A --shapes hours_min,tri_perim,money_split
python llm/tools/frame_battery.py --mode B --shapes hours_min,tri_perim,money_split
python llm/tools/frame_battery_summary.py
```
