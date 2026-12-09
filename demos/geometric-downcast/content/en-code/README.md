# Real EN ↔ code translation (HumanEval)

`llm/tools/en_code_translation.py`, Qwen2.5-1.5B-Instruct layer 14.

HumanEval: 163 docstring↔solution pairs after filtering; 122 train / 41 held out.
Estimate `code_dir = mean(code) − mean(NL)` on train; test on held-out pairs.

## Retrieval (1-of-41 held-out)

| direction | NL→code | code→NL |
|---|---:|---:|
| none (baseline) | 0.293 | 0.366 |
| **frame direction** (best α) | **0.390** (α=0.25) | **0.415** (α=0.25) |
| random direction | 0.293 (α=0.25) | — |

A small but real retrieval gain (+0.10 NL→code, +0.05 code→NL) at small α; it
decays and hurts at larger α. The random control stays at baseline.

## Classifier: a sharp boundary the direction does not cross

| metric | value |
|---|---:|
| held-out NL-vs-code probe accuracy | **0.988** |
| fraction of steered NL classified as code (α=0.25–2.0) | **0.00** |

The two modalities are almost perfectly linearly separable, and adding the
estimated code direction **never flips** an NL representation across the
classifier boundary. So the direction is a **within-manifold retrieval nudge**,
not a modality-crossing operator.

## Code-tuned model (Qwen2.5-Coder-1.5B-Instruct)

The boundary is **model-specific**:

| | instruct 1.5B | coder 1.5B |
|---|---:|---:|
| NL-vs-code probe accuracy (held out) | 0.988 | **1.000** |
| steered NL classified as code | **0.00** | **1.00** |
| NL→code retrieval (best) | 0.390 | 0.439 |
| code→NL retrieval (best) | 0.415 | **0.561** |

In the code-tuned model a single direction moves NL across the probe and improves
code→NL retrieval substantially. So the representation boundary is not
architecturally fixed; training on code makes it bridgeable at the
representation level. Whether it reaches generation is the next file
(`../code-gen/`), and there the answer is no.

## What this says

The prior "style translates EN ↔ code" observation does **not** reduce to a
single linear direction that crosses the NL/code boundary. On real paired code:
the direction modestly improves nearest-neighbour matching but leaves the
classifier margin intact. The modality boundary is a large, sharp gap that a
mean-difference "style" vector does not bridge.

This is consistent with the micro-LLM result: a causal readout direction is not
automatically a global control (generation), and here a mean-difference direction
is not automatically a modality translator.

## Honest limits

- 163 HumanEval pairs, docstrings (with examples stripped) vs canonical solutions;
  1-of-41 retrieval is a hard task.
- One model/layer, mean-pooled states, a single linear ridge probe.
- A generative test (prompt the model with the steered representation / a
  code-tuned model) is the stronger version and is not run here.
- Measurement, not a certificate.

## Re-run

```
python llm/tools/en_code_translation.py --layer 14 --out target/en-code
```
