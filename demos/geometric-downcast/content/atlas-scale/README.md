# Atlas at scale — refusal-heavy, and the gate's limits show

`llm/tools/frame_atlas_scale.py`, Qwen2.5-1.5B-Instruct layer 14.

Eight described ideas, each mined from the model's own rewrites, gated on
independent held-out contrast pairs. Per-frame reference groups for residual
specificity; causal null compared by shift.

| frame | source | transfer | content | residual cross | causal | null | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| sentiment | declared | 1.00 | 0.96 | 0.40 | 1.0 | 0.1 | **pass** |
| sentiment | **mined** | 1.00 | 0.96 | 0.40 | 1.0 | 0.0 | **pass** |
| formality | declared | 1.00 | 0.86 | 0.20 | 1.0 | 0.0 | fail (content) |
| formality | mined | 1.00 | 0.84 | 0.40 | 0.75 | 0.75 | fail |
| politeness | declared | 1.00 | 0.76 | 0.40 | 0.0 | 0.5 | fail |
| politeness | mined | 0.60 | 0.74 | 0.60 | 0.0 | 0.0 | fail (transfer) |
| certainty | declared | 1.00 | 1.00 | 0.00 | 1.0 | 1.0 | pass* |
| certainty | mined | 1.00 | 0.94 | 1.00 | 0.0 | 0.0 | fail |
| tense | declared | 1.00 | 0.98 | 0.00 | 1.0 | 1.0 | fail (null) |
| tense | mined | 0.00 | 0.96 | 1.00 | 0.0 | 0.25 | fail |
| number | declared | 1.00 | 0.97 | 1.00 | 1.0 | 0.25 | fail (specificity) |
| number | mined | 1.00 | 0.96 | 1.00 | 1.0 | 0.25 | fail |
| intensity | declared | 1.00 | 0.97 | 0.20 | 1.0 | 0.0 | pass* |
| intensity | mined | 1.00 | 0.96 | 0.20 | 0.75 | 0.75 | fail |
| negation | declared | 1.00 | 0.94 | 0.00 | — | — | fail (causal untestable) |
| negation | mined | 1.00 | 0.84 | 1.00 | — | — | fail |

## Reading

- **One description-mined frame is certified: sentiment** (transfer 1.00, content
  0.96, residual cross 0.40, causal 1.0, null 0.0) — identical to the declared
  reference.
- **The rest are refused**, for specific reasons: formality on **content**
  (0.84–0.86), politeness on **content/transfer/causal** (0.76, 0.60, 0.0),
  certainty/intensity mined on **causal/specificity**, tense on the **null**,
  number on **specificity**, negation **causal-untestable**.
- **The scale exposes the gate's calibration limits**: residual specificity
  depends on the reference group; the causal null is noisy for some frames; the
  syntactic frames (tense/number/negation) have template pairs that either aren't
  causally testable or aren't specific under this grouping. The declared
  references themselves are inconsistent (some pass with null 1.0, some fail).

## Honest conclusion

The pipeline **scales as a refusal engine, not as an acceptance machine**: it
certifies sentiment from a description and refuses the rest, and the refusals are
mostly informative. But a broad atlas also shows that the specificity/null
measures need per-family calibration before the verdicts are trustworthy across
syntactic and semantic frames.

This is a measurement, not a certificate. The one robust result is: **sentiment
is certified from a description, on held-out minimal pairs, with the same gate as
the declared direction.**

## Honest limits

- One model/layer; 30 sentences; greedy rewrites; 5 held-out pairs per frame.
- Per-frame reference groups are hand-chosen; the null is shift-compared vs a
  single Gaussian draw.
- The syntactic frames need a better gate (content-matched, causally testable
  pairs).
- Measurement, not a certificate.

## Re-run

```
python llm/tools/frame_atlas_scale.py --layer 14 --n 30 --out target/atlas-scale
```
