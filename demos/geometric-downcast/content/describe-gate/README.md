# Describe → mine → gate — the description is the handle, the gate is the judge

`llm/tools/describe_gate.py`, Qwen2.5-1.5B-Instruct layer 14.

Mine a direction from a **description** (pos/neg rewrites), then run the full gate
on the **held-out minimal pairs**: transfer, content, specificity (absolute or
residual cross), causal steering vs a null. Compare to the declared direction.
Refinement: if a frame fails, refine the description and re-mine.

## Result

| frame | direction | transfer | content | cross abs/res | causal | null | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **sentiment** | **declared** | 1.00 | 0.96 | 1.00/0.40 | 1.0 | 0.1 | **pass** |
| **sentiment** | **mined** | 1.00 | 0.96 | 0.80/0.40 | 1.0 | 0.0 | **pass** |
| formality | declared | 1.00 | 0.86 | 1.00/0.20 | 1.0 | 0.0 | fail (content) |
| formality | mined | 1.00 | 0.84 | 0.60/0.40 | 0.75 | 0.75 | fail |
| formality | refined | 1.00 | 0.85 | 1.00/0.60 | 1.0 | 0.0 | fail (content) |
| politeness | declared | 1.00 | 0.76 | 1.00/0.40 | 0.0 | 0.0 | fail (content, causal) |
| politeness | mined | 0.60 | 0.74 | 1.00/0.60 | 0.0 | 0.0 | fail (transfer) |
| politeness | refined | 0.60 | 0.74 | 1.00/0.80 | 0.0 | 1.0 | fail |

## What this establishes

- **Sentiment is certified from a description.** The description-mined direction
  passes **exactly the same gate** as the declared one (transfer 1.00, content
  0.96, residual cross 0.40, causal 1.0, null 0.0). The handle works: a
  natural-language description produces a gated frame.
- **The gate is the judge, not the description.** Formality is refused on
  **content** (0.84–0.86 < 0.90) whether declared or mined; the refined
  description does not fix it. Politeness is refused on **content/transfer/causal**
  (declared content 0.76, causal 0.0; mined transfer 0.60); the refined
  description does not rescue it (and the null rises to 1.0).
- **The refinement loop is a refusal discipline.** Refining the description is a
  real move, but it does not override the gate: the data/protocol failures
  (content not preserved, transfer weak, no causal control) persist.

So the full arc closes: **describe the idea → mine the direction → gate it.**
Sentiment passes; formality and politeness are refused for the same reasons as
before. The description is the handle; the gate is the judge.

## Honest limits

- One model/layer; 40 sentences; greedy rewrites (some meta-commentary); 5
  held-out pairs per frame (granularity 0.2).
- The refinement descriptions are hand-chosen; a better one might change a result
  (but the content failure is a data property).
- Measurement, not a certificate.

## Re-run

```
python llm/tools/describe_gate.py --layer 14 --n 40 --out target/describe-gate
```
