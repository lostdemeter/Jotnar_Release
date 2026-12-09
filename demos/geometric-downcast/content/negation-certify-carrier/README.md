# Carrier-robustness — politeness recovery is real but context-dependent

`llm/tools/negation_certify_carrier.py`; six architectures. Artifacts:
`neg_car_<model>.json` and the merged `neg_car_all.json`.

The register probe (6bh) used the carrier "Phrase:" for politeness. Is the recovery
a carrier artifact? Two tests:

1. **Carrier-free** (`negation_certify_nocarrier.py`): full-sentence log-prob
   conditioned only on a start token (BOS / EOS-as-BOS), direction at the start.
   Result: **inconclusive** — effects collapse to noise (~±10e-3 vs hundreds with a
   carrier), because injecting at the BOS position in a deep layer is far from the
   scored tokens. Not a refutation; a different (weak) site.
2. **Carrier-robustness**: repeat the politeness decision with 6 neutral carriers;
   a carrier is "robust" if the politeness direction is still the top mover of the
   politeness decision.

## Carrier-robustness result

| model | robust carriers / 6 | carriers that work |
|---|---:|---|
| Pythia-1.4B | **6** | all |
| Qwen-Coder-1.5B | **6** | all |
| Qwen-Instruct | 4 | Phrase:, Say:, Request:, Rewrite: |
| Qwen-base | 4 | Phrase:, Say:, Request:, Rewrite: |
| TinyLlama | 3 | Text:, Request:, Rewrite: |
| Mistral-7B | 2 | Phrase:, Sentence: |

## The reading

> The politeness recovery is **not a single-carrier artifact** — it survives across
> different carriers on every model (fully on Pythia and Coder, 6/6). But it is
> **carrier- and model-dependent**: the *compatible framing* differs (instruction
> carriers "Request:"/"Rewrite:" for Qwen; "Phrase:"/"Sentence:" for Mistral;
> "Text:"/"Request:"/"Rewrite:" for TinyLlama). So politeness is a
> **context-dependent register**: the direction controls the whole-utterance
> register only when the framing is compatible.

This **qualifies 6bh**: the "5/6 recovery" was with "Phrase:" specifically. Across
carriers it is 2–6/6, so politeness is real but **fragile** — a shippable register
control needs the right framing, which is model-specific.

## Honest limits

- The carrier-free BOS test is inconclusive (too weak), not a clean refutation.
- 6 carriers only; a larger carrier set might find more or fewer.
- The winning carrier is model-specific, so "politeness direction" is not a
  carrier-invariant control.
- ≤6 held-out prompts per carrier, one alpha (0.2), one layer (`0.6·n`).
- Measurement/acceptance.

## Re-run

```
python llm/tools/negation_certify_carrier.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_certify_carrier.py --models mistral-7b,pythia-1.4b
python llm/tools/negation_certify_nocarrier.py --models qwen25-1.5b-instruct
```
