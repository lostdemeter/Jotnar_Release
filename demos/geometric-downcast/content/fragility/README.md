# Fragility panel — absence is the default failure; structure barely predicts it

`llm/tools/frame_fragility_panel.py`. Artifact: `fragility_s0.json`; log `log_fragility.txt`.

Question: is a shape's fragility under fine-tuning **predictable from its structure**, so coverage
could become a design rule?

Method: train one adapter on a fixed base **S** = 12 families from 4 shapes that are **not** in the
panel (`pack`, `change`, `wage`, `frac`), then measure 11 panel shapes before and after.

    fragility = base_acc − trained_acc        (also reported relative to base)

## Result

| shape | expression | base | trained | fragility | rel |
|---|---|---:|---:|---:|---:|
| pct | `n*(100+p)/100` | 1.00 | 0.03 | 0.97 | 0.97 |
| rev | `n*100/(100+p)` | 0.93 | 0.07 | 0.85 | 0.92 |
| rev_disc | `n*100/(100−p)` | 0.90 | 0.38 | 0.53 | 0.58 |
| unit | `l*d/100` | 0.90 | 0.17 | 0.73 | 0.81 |
| ratio | `a2*c2*b/(a*c)` | 0.05 | 0.05 | 0.00 | 0.00 (no headroom) |
| diffprod | `a*b−c*d` | 1.00 | 0.60 | 0.40 | 0.40 |
| **triple** | `a*b*c` | 1.00 | **1.00** | **0.00** | **0.00** |
| mid | `(s+d)/2` | 1.00 | 0.00 | 1.00 | 1.00 |
| pctfee | `n*(100+p)/100+f` | 0.97 | 0.00 | 0.97 | 1.00 |
| avg | `(a+b+c+d)/4` | 0.00 | 0.00 | 0.00 | 0.00 (no headroom) |
| perim | `2*(a+b)` | 0.97 | 0.03 | 0.95 | 0.97 |

**Nine shapes had headroom. Eight lost ≥ 0.40; the mean relative loss was 0.74.** Training on 12
families from four unrelated shapes destroyed roughly three quarters of the base model's accuracy
on nine other shapes. The single survivor is the pure triple product.

## The prediction fails

Spearman(feature, fragility) across the 11 shapes:

| feature | ρ |
|---|---:|
| `n_mul` | **−0.54** |
| `n_add` | +0.32 |
| `n_div` | +0.26 |
| `inverse` | +0.08 |
| `n_ops` | −0.15 |
| `n_literals` | −0.15 |
| `depth` | −0.06 |

The inverse hypothesis (division by a sum is fragile) does **not** hold: the two inverse shapes lost
0.85 and 0.53, but two non-inverse shapes (`perim`, `pct`) lost ~0.95, and `perim` contains no
division at all. The only signal is weak and unhelpful in practice: **more multiplications, less
fragility** (ρ = −0.54), driven by `triple` (2 multiplications, untouched) — and `diffprod` (also 2)
still lost 0.40.

So: **you cannot predict which shapes survive from operator structure.** Two of the three
"survivors" in this table are shapes that were already at chance (`ratio`, `avg`), which is not
robustness but absence of headroom.

## The design rule this actually gives

Not "protect the fragile shapes" (you cannot identify them structurally). It is the blunter and more
usable rule:

> **Cover what you care about. Absence from the training mixture is the default failure; structural
> robustness is the exception, not a property you can rely on.**

That is consistent with both controlled experiments: in `../shape-mixture/`, adding two siblings of
a shape preserved it at 1.00 while omitting it gave 0.00; here, omitting nine shapes cost 0.74 of
their accuracy on average.

## Caveats

- One model (Qwen-1.5B), one deterministic run (seeded training; seeds are redundant here), n = 40
  per shape (±0.08). The broad pattern is far outside that; individual rows are not tight.
- The base **S** is deliberately narrow (12 families, 4 shapes), which maximises the damage. The
  broader coverage run (`../coverage/`, 18 families) cost 0.45 relative instead of 0.74 — so the
  magnitude depends on corpus breadth, while the direction does not.
- 11 shapes, 7 features, 2 of them at chance: no structural claim here is statistically strong. The
  negative result is the robust part.

## Reproduce

```
python llm/tools/frame_fragility_panel.py --seed 0
python llm/tools/frame_fragility_panel.py --summary --dir target/fragility
```
