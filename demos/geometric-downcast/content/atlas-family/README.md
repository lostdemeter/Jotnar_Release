# Family-specific gates — formality and politeness are certified

`llm/tools/frame_atlas_family.py`, Qwen2.5-1.5B-Instruct layer 14.

The scaled atlas refused formality/politeness on **content** and the syntactic
frames on specificity/null. This rebuilds the gate data:

- **Style family, content-matched pairs**: formality `"{b}. Accordingly."` vs
  `"{b}. Anyway."`; politeness `"{b}. Please, may I add a note."` vs
  `"{b}. Listen, add a note."`.
- **Syntax family, causally testable pairs**: certainty, negation, intensity
  with a shared prefix and a single differing token.
- Specificity within the family; causal null = mean of 5 Gaussian draws.

## Result

| family | frame | source | transfer | content | residual | causal | null | verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| style | **sentiment** | declared | 1.00 | 0.96 | 0.00 | 1.0 | 0.08 | **pass** |
| style | **sentiment** | **mined** | 1.00 | 0.96 | 0.42 | 1.0 | −0.16 | **pass** |
| style | **formality** | declared | 1.00 | **1.00** | 0.33 | 1.0 | 0.10 | **pass** |
| style | **formality** | **mined** | 1.00 | 0.97 | 0.33 | 1.0 | −0.02 | **pass** |
| style | **politeness** | declared | 1.00 | 0.99 | 0.25 | 1.0 | −0.12 | **pass** |
| style | politeness | mined | 0.83 | 0.93 | 0.83 | 0.5 | 0.01 | fail |
| style | intensity | declared | 1.00 | 0.97 | 0.20 | 1.0 | −0.04 | **pass** |
| style | intensity | mined | 1.00 | 0.96 | 0.83 | 0.75 | −0.17 | fail |
| syntax | certainty | declared | 1.00 | 1.00 | 1.00 | 1.0 | 0.14 | fail (specificity) |
| syntax | tense | declared | 1.00 | 0.98 | 1.00 | 1.0 | 0.12 | fail (specificity) |
| syntax | number | declared | 1.00 | 0.97 | 1.00 | 1.0 | 0.04 | fail (specificity) |
| syntax | negation | declared | 1.00 | 1.00 | 1.00 | 0.0 | −0.04 | fail |

(Mined syntactic frames also fail; tense mined transfer 0.00, certainty mined
causal 0.0.)

## The three findings

1. **Formality and politeness are certified** with content-matched pairs:
   formality content **1.00** (residual 0.33), politeness content 0.99
   (residual 0.25), both causal 1.0. Their earlier refusals were a **data**
   problem (the edits changed content), not a frame absence.
2. **Mined sentiment and mined formality pass** the same gate; mined
   politeness/intensity fail (their descriptions produce confounded directions).
3. **The syntactic family fails on specificity** (residual 1.00) even with
   causally testable pairs. Its directions are **generic**: certainty/tense/
   number/negation share a common "morphological change" component and are not
   separable within the family. That is a real structural result: syntax, in this
   representation, is not a set of orthogonal axes the way style is.

## What this means

- The **style family is a certified atlas**: sentiment, formality, politeness,
  intensity (declared) all pass; sentiment and formality also pass when mined from
  a description.
- The **syntactic family is refused on specificity**: not for a data reason this
  time, but because the axes are entangled. A different reference (or a different
  representation/layer) might separate them; here they do not.
- **Family-specific gates are the fix**: the same pipeline that refused
  formality/politeness on content now certifies them with the right pairs, and
  exposes the syntactic entanglement as the remaining problem.

## Honest limits

- One model/layer; 30 sentences; greedy rewrites; 5 held-out pairs per frame.
- The style pairs are hand-built content-matched designs; a different design may
  shift the numbers.
- The syntactic specificity uses the family reference; another reference may
  differ.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/frame_atlas_family.py --layer 14 --n 30 --out target/atlas-family
```
