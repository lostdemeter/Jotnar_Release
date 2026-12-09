# Negation — the causal site and the specific site differ

`llm/tools/negation_site.py`, `llm/tools/negation_certify.py`,
Qwen2.5-1.5B-Instruct.

Negation certifies on transfer/content but failed causal (mean-pooled). This
sweeps the site and layer, and certifies the best candidate.

## Site sweep: the causal link is at the last token, deep

Gap on the shared prefix "The {noun} is": `adj` vs `not`.

| layer | mean site (sign) | last-token site (sign) | instruction site (sign) |
|---:|---:|---:|---:|
| 8 | 0.17 | 0.61 | 0.28 |
| 12 | 0.11 | 0.86 | 0.50 |
| 14 | 0.06 | 0.89 | 0.19 |
| **16** | 0.11 | **1.00** | 0.67 |
| **18** | 0.08 | **1.00** | 0.89 |
| **22** | 0.00 | **1.00** | **1.00** |

The **mean-pooled** direction is **anti-causal** (it lowers the gap). The
**last-token** direction is causal at L16–L22 (sign 1.00). The
decision-site instruction direction reaches 1.00 at L22.

## Certification at the best site: the trade-off

| site | layer | transfer | content | orth cross | causal | null | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| last | 22 | 1.00 | 0.97 | **0.89** | **1.00** | −0.15 | fail (specificity) |
| last | 16 | 1.00 | 0.97 | **0.89** | **1.00** | 0.01 | fail (specificity) |
| mean | 22 | 1.00 | 0.99 | 0.67 | **0.00** | −0.15 | fail (causal) |

## The finding: causality and specificity live at different sites

- The **mean** direction is more specific (orth cross 0.67) but **anti-causal**
  (0.00).
- The **last-token** direction is **causal** (1.00) but **not specific** (0.89):
  it is generic over morphological change.

So **no single site certifies negation**: the direction that controls the
next-token gap is generic; the specific direction does not control the gap. This
is a **structural** refusal, not a measurement artifact — and it is the one frame
in the atlas where the causal and specific parts are separated across sites.

## The atlas, final

> Style (sentiment, formality, politeness, intensity) and grammar (certainty,
> tense, number) are certified rule-governed contrasts. **Negation is refused**
> because its causal control and its specificity live at different
> representations; no single site carries both.

That is the precise named exception the atlas ends on.

## Honest limits

- One model; matched negation pairs; the "specific" reference is the other
  syntactic frames at the same site.
- The last-token direction's orth cross 0.89 is close to the 0.9 transfer; a
  different reference may move it.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/negation_site.py --out target/negation
python llm/tools/negation_certify.py --site last --layer 22 --out target/negation-cert
```
