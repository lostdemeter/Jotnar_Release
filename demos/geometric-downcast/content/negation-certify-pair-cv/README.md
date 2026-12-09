# Wide-carrier + k-fold — the pair certificate is real on strong models only (3/6 robust)

`llm/tools/negation_certify_pair_cv.py`; six architectures. Artifacts:
`neg_cv_<model>.json` and the merged `neg_cv_all.json`.

6bj certified the (politeness direction, framing) pair 5/6 with 6 carriers on one
split — with two caveats: Mistral failed, TinyLlama was selected with a negative
train margin. This widens the carrier set to **12** and uses **4-fold CV**: per fold,
re-estimate the politeness direction on the train folds, choose `c*` by the train
dominance margin, gate on the held-out fold (`pol > 0`, `> other frames`, `> random`).

## Result — out-of-fold pass rate

| model | OOF pass rate | carriers selected |
|---|---:|:--|
| Qwen-base | **1.00** | Line:, Request:, Say: |
| Qwen-Coder | **1.00** | Request:, Rewrite: |
| Pythia-1.4B | **1.00** | Example:, Rewrite:, Text: |
| Qwen-Instruct | 0.75 | Line:, Say: |
| Mistral-7B | 0.50 | Say this:, Statement:, Write: |
| TinyLlama | 0.25 | Rewrite:, Say: |

## Findings

- **The wider, cross-validated test corrects 6bj's optimistic 5/6 down to 3/6 robust**
  (Qwen-base, Coder, Pythia at 1.00). Qwen-Instruct is 0.75; Mistral 0.50; TinyLlama
  0.25.
- **TinyLlama resolves as a non-certification**: 1/4 folds pass, with negative test
  effects on two — the 6bj pass was a split artifact.
- **Mistral remains weak** (0.50): inconsistent across folds.
- **The selected carrier is unstable/arbitrary** ("Line:", "Statement:", "Example:",
  "Say this:") and varies by fold — best-of-N selection on the train margin
  **overfits**; the winner is not a stable, meaningful framing.

## The reading

> The (politeness direction, framing) pair is a **real control on the strong models**
> (Qwen-base/Coder/Pythia, 1.00 OOF) but **not a robust, model-independent
> certificate**: TinyLlama and Mistral are weak, and best-of-N framing selection
> overfits so the winning framing is unstable. The honest estimate is **3/6 robust**,
> not 5/6.

So the conditional certificate holds where the model has a clean instruction
register, and the "framing" is better treated as a small pre-registered set of
natural framings than a best-of-many search.

## Honest limits

- Best-of-12 selection overfits; a pre-registered natural carrier (e.g. "Request:")
  would be a fairer, non-adaptive test (this run is adaptive).
- 4 folds, 5 train / 4 held-out prompts per fold, one alpha (0.2), one layer.
- Other frames' directions are fixed references (not re-estimated per fold).
- Measurement/acceptance.

## Re-run

```
python llm/tools/negation_certify_pair_cv.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b --folds 4
python llm/tools/negation_certify_pair_cv.py --models mistral-7b,pythia-1.4b --folds 4
```
