# WBP slice — structured residual, but the elementwise-product basis doesn't break the wall

`llm/tools/frame_wbp_compose.py`; Mistral-7B-v0.2. Artifact:
`wbp_mistral-7b-v02_formal_positive.json`. MCP: `frame_wbp`.

The additive composition `v_f + v_s` is a linear scorer on two features; the goal
"formal **and** positive" is a conjunction (`min` of the margins), i.e. a product interaction
— the WBP synthetic wall (XOR/product). This applies the Wall-Breaking Protocol:

1. **Residual as signal** — AR(1)/AR(2) R² on the additive interaction residual (per prompt).
2. **Held-out selection** — candidate bases, selected on TRAIN, reported on TEST, with a
   shuffled-product **decoy**:
   - `additive` = `v_f + v_s`
   - `product` = `unit(v_f ⊙ v_s)` (elementwise product)
   - `addprod(μ)` = `v_f + v_s + μ·unit(v_f ⊙ v_s)`
   - `decoy(μ)` = `v_f + v_s + μ·unit(v_f ⊙ shuffle(v_s))`
3. **Gate** — both markers must move > 0.5 on held-out and beat the decoy.

## Results (Mistral, L16, formal+positive)

| feature | train conj | test conj |
|---|---:|---:|
| additive | **+0.17** | −0.04 |
| product | −0.17 | +0.00 |
| addprod 0.5 / 1.0 / 2.0 | +0.00 / +0.04 / −0.04 | −0.08 / 0.00 / +0.04 |
| decoy 0.5 / 1.0 / 2.0 | +0.12 / 0.00 / −0.04 | 0.00 / **+0.04** / 0.00 |
| noise | −0.04 | −0.04 |

**Peel: n=8, AR(1) R² = 0.16, AR(2) R² = 0.50 → structured** (not ergodic).

## The reading

- **The residual is structured.** The additive model leaves a predictable interaction
  (AR(2) 0.50), so the wall is *not* "nothing is there."
- **But the elementwise-product basis does not capture it.** `product` is neutral on test
  (0.00); `addprod` is no better; the **shuffled-product decoy matches the real product**.
  Held-out selection picks `additive` (train +0.17) and it **fails on test** (−0.04).
- So the verdict is **genuine-wall for the elementwise-product basis.** This is exactly the
  `WBP_CRITIQUE` warning: a structured residual (row space) does not identify *which* feature
  (feature space); the product must be **selected**, and this product was not it.
- The conjunction is again limited by **sentiment** (F rises to +1.04, S ≈ −0.04).

## Next (feature-space attribution)

- A **low-rank bilinear** fit / a **joint direction** estimated from composed examples (not a
  hand-chosen elementwise product).
- A **conjunction** feature (the direction that predicts `min(F,S)`), selected on held-out
  with a decoy.
- Or accept the WBP critique's alternative: the missing piece may be **mechanism /
  representation** (the model never represents the conjunction), not a hidden-space product.

Honest status: the peel says structure exists, so one more basis attempt is justified — but
we should not claim a break from the elementwise product.

## Re-run

```
python llm/tools/frame_wbp_compose.py --model mistral-7b-v02 --layer 16 \
    --goal1 formal --goal2 positive --train 4 --samples 6 --mus 0.5,1.0,2.0
```
