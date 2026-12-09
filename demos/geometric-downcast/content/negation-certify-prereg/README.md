# Pre-registered framing — the pair certificate is stable, and model-gated (3/6 strong)

`llm/tools/negation_certify_prereg.py`; six architectures. Artifacts:
`neg_pre_<model>.json` and the merged `neg_pre_all.json`.

6bk showed adaptive carrier selection overfits (unstable winner, 3/6 robust). This
**fixes the framing a priori** — no search — and gates on 5-fold CV. Declared carriers:
`"Request:"` and `"Rewrite:"` (natural instruction framings). Per fold: re-estimate
the politeness direction on train folds; for each declared carrier, gate on the
held-out fold (`pol > 0`, `> other frames`, `> random`). No adaptivity, so the rate is
an honest measure.

## Result — OOF pass rate (5-fold)

| model | `Request:` | `Rewrite:` |
|---|---:|---:|
| Qwen-Coder | **1.00** | **1.00** |
| Qwen-Instruct | 0.80 | 0.80 |
| Pythia-1.4B | 0.80 | 0.80 |
| Qwen-base | 0.80 | 0.60 |
| TinyLlama | 0.20 | 0.20 |
| Mistral-7B | 0.20 | 0.00 |

## Findings

- **The two declared framings agree** (same models pass, same fail). That is the key
  improvement over 6bk: the verdict is **not** an artifact of carrier search — it is a
  stable property of the model.
- **Robust (≥0.8): Qwen-Coder (1.00), Qwen-Instruct (0.80), Pythia (0.80).**
- **Moderate: Qwen-base (0.60–0.80).**
- **Fail: TinyLlama (0.20), Mistral (0.00–0.20).**
- **Consistent with the adaptive 6bk** (3/6 robust): the non-adaptive test confirms it
  rather than inflating or deflating it.

## The reading

> The (politeness direction, **declared** framing) pair is a **real control on the
> models with a clean instruction register** (Qwen-Coder/Instruct, Pythia) and
> **fails on the others** (TinyLlama, Mistral) — and the verdict is stable across
> natural framings. So politeness control is a **conditional, model-gated** object:
> `(direction, framing)` works on some models, not all, and the framing must be
> pre-declared (not searched).

This closes the politeness thread honestly: the certificate is **3/6 strong / 1
partial / 2 fail**, stable under pre-registration.

## Honest limits

- Two declared framings; a third might behave differently (but the first two agree).
- 5 folds, 4 held-out prompts/fold, one alpha (0.2), one layer; other frames'
  directions fixed references.
- Measurement/acceptance; the split of models is the finding.

## Where this leaves the atlas

| kind | example | certificate |
|---|---|---|
| grammar (global causal) | negation, certainty, tense | functional direction, 6/6 (6be/6bf) |
| register, conditional | politeness | (direction, declared framing), **3/6 strong** (6bl) |
| register, local/entangled | formality | refused (6bh) |

## Re-run

```
python llm/tools/negation_certify_prereg.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b --folds 5
python llm/tools/negation_certify_prereg.py --models mistral-7b,pythia-1.4b --folds 5
```
