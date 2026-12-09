# Decision-site / instruction-style modality direction — it works

`llm/tools/decision_site_steering.py`, layer 14.

The content-derived code direction (last token of full solutions) flipped a probe
but not generation. This estimates the direction at the **decision site**: the
last prompt token, from code-request vs prose-request prompts for the same task.
Then it steers and measures the output modality.

## Result: a causal modality switch

Code rate of 20 held-out free generations (16–20 tokens), classified by a
`def/return/import/```/` heuristic:

| model | prompt | base | +v | −v | random |
|---|---|---:|---:|---:|---:|
| **coder 1.5B** | neutral | 0.65 | **1.00** | **0.10** | 0.45 |
| **coder 1.5B** | prose request | — | **0.95** | — | — |
| **coder 1.5B** | code request | 0.95 | — | 1.00 | — |
| instruct 1.5B | neutral | 0.80 | 0.95 | 0.45 | 0.85 |
| instruct 1.5B | prose request | — | 0.65 | — | — |

Next-token gap (`best code-start − best prose-start`):

| model | prompt | base gap | shift under ±v | sign consistency |
|---|---|---:|---:|---:|
| coder 1.5B | neutral | +5.39 | **+4.12** | **1.00** |
| coder 1.5B | prose request | +1.13 | +4.35 | 1.00 |
| coder 1.5B | code request | +8.93 | +3.06 | 1.00 |
| instruct 1.5B | neutral | +7.95 | +1.78 | 0.45 |
| instruct 1.5B | prose request | +1.13 | +2.16 | 0.98 |

## What this says

- **The site was the problem.** A direction estimated at the decision site is a
  real **causal modality switch**: on the coder model, neutral generation goes
  from 65% code to **100% code** under +v and **10% code** under −v, while a
  random direction stays at 45%. The next-token gap moves on **all** held-out
  tasks (sign 1.00).
- **It can override an instruction.** +v on a *prose-request* prompt still yields
  **95% code**. The model's modality decision is steerable, not just its
  next-token preference.
- **Code training amplifies it.** On the instruct model the same direction is
  much weaker (neutral sign 0.45, 0.80→0.95/0.45), and prose+ is only 0.65. The
  axis exists but is sharp and causal mainly in the code-tuned model.
- **Asymmetry.** The reverse (−v on a code-request prompt) does **not** override
  the code instruction (code rate stays 1.00). Adding the modality direction works
  better than subtracting it; the `Code:` framing and the code prior are strong.

## The lesson, corrected

The earlier conclusion — "a probe flip is not a behavioral modality switch" — is
true for a **content-derived direction at a mismatched site**. At the **decision
site**, the same idea does control generation. So the correct statement is:

> A modality direction is causal **iff it is estimated at the site where the
> decision is made**. Site, not the existence of the axis, is the binding
> constraint.

This also reconciles the earlier negatives (sentiment generation, content code
direction): those used directions estimated away from the decision site.

## Honest limits

- One model/layer; a coarse code heuristic; 20 held-out tasks; neutral prompt is
  one template.
- The direction mixes framing and modality (the prompts differ in wording), so it
  is an *instruction-style* direction, not a pure semantic code axis.
- The asymmetry (cannot subtract a strong code instruction) is unexplained.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/decision_site_steering.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out target/decision-site
python llm/tools/decision_site_steering.py --model Qwen/Qwen2.5-1.5B-Instruct --out target/decision-site
```
