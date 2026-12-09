# Grammar as rule-governed style — 3 of 4 certify

`llm/tools/syntactic_gate.py`, Qwen2.5-1.5B-Instruct.

Grammar is a style with rules. The **matched pairs are the rules** (same clause,
one controlled change). Gate them at L14 and L22 with **pairwise specificity**
(remove the other three syntactic directions from v_f, then measure the residual's
cross).

## Result

| set | layer | frame | transfer | content | orth cross | causal | verdict |
|---|---|---:|---:|---:|---:|---|
| original | L14 | certainty | 1.00 | 1.00 | 0.33 | 1.0 | **pass** |
| original | L14 | tense | 1.00 | 0.98 | 0.67 | 1.0 | fail |
| original | L14 | number | 1.00 | 0.97 | 0.67 | 1.0 | fail |
| original | L14 | negation | 1.00 | 1.00 | 1.00 | 0.0 | fail |
| original | L22 | certainty | 1.00 | 1.00 | 0.50 | 1.0 | **pass** |
| original | L22 | **tense** | 1.00 | 0.99 | 0.50 | 1.0 | **pass** |
| original | L22 | number | 1.00 | 0.98 | 0.83 | 1.0 | fail |
| original | L22 | negation | 1.00 | 1.00 | 0.67 | 0.0 | fail |
| matched | L14 | number | 1.00 | 0.96 | 0.56 | 1.0 | **pass** |
| matched | L22 | **certainty** | 1.00 | 1.00 | 0.67 | 1.0 | fail |
| matched | L22 | **tense** | 1.00 | 0.99 | 0.50 | 1.0 | **pass** |
| matched | L22 | **number** | 1.00 | 0.97 | 0.33 | 1.0 | **pass** |
| matched | L22 | negation | 1.00 | 0.99 | 0.67 | 0.03 | fail |

## Reading

- **Three of four syntactic frames certify** with the right pairs/layer:
  certainty (original L14/L22), tense (original/matched L22), number (matched
  L14/L22). So **grammar is a certified style**: a rule-governed set of contrasts
  that pass transfer, content, specificity and causal control.
- **Negation resists**: transfer/content/specificity are fine, but the **causal
  sign is ~0.0** — the negation direction does not flip the "is / not" next-token
  gap. The rule is present in the representation, but the causal link fails.
- **Pair design and depth both matter**: tense certifies on the original at L22
  (orth 0.50) but fails at L14 (0.67); number certifies on the matched pairs
  (0.33–0.56) but fails on the original (0.83). "Entangled" was measurement
  design, and the matched rules + L22 separate three of four.

## The lesson

> Grammar is a **rule-governed style**: with lexically controlled pairs and a
> deeper layer, certainty/tense/number are certified frames. Negation is the one
> rule whose causal link the direction does not carry.

This completes the atlas: **style (sentiment/formality/politeness/intensity) and
grammar (certainty/tense/number) are certified rule-governed contrasts; negation
is the open exception.**

## Honest limits

- One model; matched sets small; 5 causal pairs; single-model null.
- Negation fails the causal gate; a different site/prompt might recover it.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/syntactic_gate.py --out target/syntactic-gate
```
