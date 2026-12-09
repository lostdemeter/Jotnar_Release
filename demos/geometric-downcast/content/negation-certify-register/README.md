# Faithful register decisions — politeness recovers, formality does not

`llm/tools/negation_certify_register.py`; six architectures. Artifacts:
`neg_reg_<model>.json` and the merged `neg_reg_all.json`.

The atlas (6bg) used a single first-diverging token, a weak proxy for register
frames. This re-runs the atlas with a **full-continuation log-probability** margin:

    g = logP(pos continuation | common prefix) − logP(neg continuation | common prefix)

direction injected at the prefix boundary; for pairs with no common prefix (most
politeness) a neutral carrier "Phrase:" supplies the decision site. Question: does
the diagonal recover for formality/politeness?

## Reference matrix (Qwen-Instruct, ×1e3; rows=dir, cols=decision)

| dir | negation | certainty | tense | number | sentiment | formality | politeness |
|---|---:|---:|---:|---:|---:|---:|---:|
| negation | **+102.3** | +20.9 | −11.9 | −2.5 | +99.4 | +8.6 | −17.7 |
| certainty | +4.1 | **+145.7** | −17.0 | +3.3 | +24.6 | +19.9 | +2.8 |
| tense | +23.7 | +1.7 | **+95.6** | −3.3 | +17.5 | −1.6 | +1.0 |
| number | −20.6 | +30.9 | −23.3 | **+8.7** | +8.4 | −9.9 | +19.4 |
| sentiment | +56.2 | −43.0 | +35.5 | +0.5 | **+118.1** | +2.5 | −12.2 |
| formality | +0.6 | −0.1 | +21.3 | +2.7 | +18.0 | **−0.7** | +31.4 |
| politeness | +11.0 | −5.8 | +18.5 | +2.7 | +25.6 | +13.9 | **+56.9** |

## Recovery — split

| model | formality diag | formality? | politeness diag | politeness? | diagY/7 |
|---|---:|:--:|---:|:--:|:--:|
| Mistral-7B | +197.6 | Y | +67.8 | Y | **7** |
| Pythia-1.4B | +10.7 | N | +88.4 | Y | 6 |
| Qwen-base | −0.3 | N | +54.9 | Y | 6 |
| Qwen-Instruct | −0.7 | N | +56.9 | Y | 6 |
| Qwen-Coder | +11.2 | N | +141.6 | Y | 6 |
| TinyLlama | +190.8 | N | +306.1 | N | 5 |

- **Politeness recovers: 5/6.** As a whole-utterance frame, it was untestable with a
  single token; with the full continuation the politeness direction dominates its
  decision (Mistral, Pythia, Qwen-Instruct/base/Coder).
- **Formality does not recover: 1/6** (only Mistral). Single-token scoring had it
  dominant on 4/6; the full-continuation margin makes it **worse** — the formality
  direction moves the *local* formal word but **not** the whole formal continuation,
  while tense/sentiment/certainty move that continuation more.

## The reading

> The two register frames are different in kind. **Politeness is a global, causal
> register** — its direction controls the whole-utterance preference, and the
> single-token probe was the artifact. **Formality is local/entangled** — its
> direction raises the specific formal word but not the register of the whole
> continuation; faithful scoring reveals it, rather than fixing it.

So the answer to "does the diagonal recover?" is: **yes for politeness, no for
formality** — and the two outcomes are both real. The register atlas is not one
object: politeness behaves like the grammar frames (global causal), formality does
not.

## Honest limits

- The carrier "Phrase:" for politeness is a neutral but artificial context; a
  different carrier could shift it.
- Full-continuation margin and single-token margin are different decisions; neither
  is "the" definition — the divergence for formality is itself the finding.
- ≤5 held-out prompts per decision; one alpha (0.2); one layer (`0.6·n`).
- Measurement/acceptance.

## Re-run

```
python llm/tools/negation_certify_register.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_certify_register.py --models mistral-7b,pythia-1.4b
```
