# Coverage — is there an optimum? (v1 claim, v2 revision)

`llm/tools/frame_coverage_train.py`. Artifacts: `coverage_*.json`, `log_coverage.txt` (v1),
`log_optimum.txt` (v2, authoritative: it holds every arm).

> **RETRACTED (2026-12-10).** These numbers were computed with a parser bug: `txt.split(")")[0]`
> truncates any expression containing parentheses, so `rev_pct`, `compound`, `sumdiff` and
> `pct_fee` were scored **zero regardless of the model** (4 of the 6 held-out families, ~2/3 of the
> item weight). The per-family table and the held-out aggregate below are therefore invalid. The
> corrected re-run is pending; the replacement experiment and its corrected numbers are in
> `../shape-mixture/`. Keep this file only as a record of the design and of the error.

Design: 24 structurally distinct families, **6 held out** (each with an expression shape absent from
every training family), breadth varied, evaluated on held-out families / seen families / the 20-item
hard battery. Only the training mixture changes.

> **Read this first.** v1 (three points) reported a monotone curve and concluded "breadth reverses
> the collapse". v2 (five points + per-family) does **not** replicate that as a scalar effect. The
> per-family data explains why. The v1 numbers are still valid; the *interpretation* was too tidy.

## v1 — three points, constant 2400 examples / 400 steps

| | base | 8 fam | 14 fam | 18 fam |
|---|---:|---:|---:|---:|
| held-out families | 0.46 | 0.23 | 0.36 | 0.41 |

Monotone, and the reading was "coverage restores transfer". Two problems: three points cannot
distinguish a curve from a line, and the aggregate can hide the families.

## v2 — five breadths, same constant compute

| arm | held-out | seen | battery (n=20) | families retained (≥0.5 of 20) |
|---|---:|---:|---:|---:|
| base | **0.46** | 0.62 | 0.40 | **4/6** |
| 4 families | 0.28 | **0.80** | 0.30 | 2/6 |
| 8 families | 0.42 | 0.60 | 0.60 | 3/6 |
| 12 families | 0.42 | 0.59 | 0.45 | 3/6 |
| 16 families | 0.30 | 0.70 | 0.30 | 2/6 |
| 18 families | 0.43 | 0.73 | 0.50 | 3/6 |
| 8 families, 150/fam (2 epochs, 1200 ex) | 0.11 | 0.60 | 0.30 | 1/6 |
| 18 families, 150/fam (2 epochs, 2700 ex) | 0.28 | 0.73 | 0.45 | 2/6 |

**Held-out is not monotone: 0.28 → 0.42 → 0.42 → 0.30 → 0.43.** The 16-family dip is as large as
the 8→18 rise. And **no trained arm reaches the base model's retention (4/6)**; the best is 3/6.

## The per-family view is the result

| arm | rev_pct | compound | sumdiff | area_rem | volume | pct_fee |
|---|---:|---:|---:|---:|---:|---:|
| base | 0.65 | 0.00 | 0.00 | 1.00 | 1.00 | **0.60** |
| 4 fam | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| 8 fam | 0.95 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| 12 fam | 0.85 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| 16 fam | 0.10 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| 18 fam | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |
| 8 fam, 150/fam | 0.00 | 0.00 | 0.00 | **0.05** | 1.00 | 0.00 |
| 18 fam, 150/fam | 0.10 | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 |

Three different behaviours, none of which is a function of breadth:

- **Destroyed by any training.** `pct_fee` (percent of a base plus a fixed fee) is 0.60 at base and
  **0.00 in 7 of 7 trained arms.** Training consistently overwrites it with the trained
  percent shape. This is the most robust effect in the table.
- **Unstable.** `rev_pct` swings 0.00 / 0.95 / 0.85 / 0.10 / 1.00 across nested mixtures. The
  adapter's mapping for one held-out shape depends on *which* families are present, not how many.
- **Never learned.** `compound` and `sumdiff` are 0.00 at base and stay 0.00. Breadth does not buy
  them at this scale.
- **Fragile but usually intact.** `area_rem` is 1.00 everywhere except 0.05 in the shallow arm.

## Constant depth (150 examples/family)

At 150/family, breadth 8 → 18 raises held-out 0.11 → 0.28 at constant depth — but both are below
the constant-compute arms (0.42 / 0.43), because less total compute was spent. So this arm does not
cleanly separate "more shapes" from "less repetition"; it shows that **total exposure matters at
least as much as breadth**.

## Answer to the question

**No scalar coverage optimum is identifiable at this scale.** The breadth→transfer curve is flat
inside the run-to-run spread above 8 families, with a dip at 16 that is as large as the trend. What
*is* robust is a trade and an interference pattern:

- **Seen accuracy rises as breadth falls** (0.80 at 4 families vs 0.62 base), i.e. narrow training
  sharpens what it sees;
- **held-out family retention never beats the base model** (4/6 → best 3/6), and some shapes are
  destroyed regardless of breadth;
- so the useful variable is not "how many families" but **how close the target shape is to the
  training mixture, and how much the mixture competes with it**.

If there is an optimum, it is not in breadth alone — it is in a *shape-aware* mixture: cover the
target's operator pattern and avoid shapes that overwrite it. That is a testable follow-up (see
below), and it is a different experiment from a scalar sweep.

## Caveats

- **One seed per point.** The 16-family dip and the `rev_pct` swing cannot be separated from seed
  noise at this sample size (n=120 held-out, 20 per family). Run-to-run spread is the main threat.
- Nested family subsets (`TRAINABLE[:n]`), so each arm adds families rather than resampling them;
  "breadth" and "mixture" are confounded.
- Constant-compute arms trade breadth against examples/family (300 → 133); the constant-depth arms
  trade it against total compute. Neither isolates breadth alone.
- Artifact note: the depth arms initially reused the `_f8` / `_f18` filenames and overwrote those
  constant-compute JSONs before the naming was fixed. `log_optimum.txt` carries every arm.
- Battery n=20; a ±1 item change is 0.05.

## Reproduce

```
python llm/tools/frame_coverage_train.py --eval-only
for n in 4 8 12 16 18; do python llm/tools/frame_coverage_train.py --families $n; done
for n in 8 18; do python llm/tools/frame_coverage_train.py --families $n --per-family 150 --epochs 2; done
```

## The next experiment this points to

A **shape-aware mixture**: hold the held-out set fixed, and build training sets that either (a)
include one family with the same operator pattern as the target, or (b) exclude it, at matched
size. If (a) transfers and (b) does not, the variable is shape coverage, not breadth — and the
"optimum" becomes a mixture-design problem rather than a scalar.
