# Guided beam joint — deterministic, still one-sided

`llm/tools/frame_guided_beam.py`; Mistral-7B-v0.2. Artifact:
`gbeam_mistral-7b-v02_formal_positive.json`.

Best-of-N was high-variance (draw-dependent). Guided beam searches at the **prefix** level
with a joint objective and is **deterministic**:

```
score(prefix) = sum_logprob(prefix) + λ · min(w1·formality(prefix), w2·sentiment(prefix))
```

so a beam survives only if it makes progress on the **weaker** of the two goals. Compared
against greedy and HF-beam rerank (num_beams=B, keep the best joint margin). Goals:
formal + positive; neutral message probes.

## Results (deterministic, B=6, topk=6, λ=1.0)

| method | formality | sentiment | margin F | margin S | verdict |
|---|---:|---:|---:|---:|---|
| baseline (greedy) | −2.00 | +0.00 | — | — | none |
| rerank (HF beam) | −1.67 | +0.00 | +0.33 | 0.00 | none |
| **guided beam** | −1.00 | +0.00 | **+1.00** | **0.00** | **one_sided** |

Target guided text: *"Dear [Friend], I hope this message finds you well"* — formal, but
sentiment-neutral.

## The reading

- **Guided beam moves the primary axis strongly** (formality +1.00, deterministic) but the
  second axis **does not move at all** (sentiment +0.00). The joint objective cannot pull
  sentiment because positive marker tokens are not in the beam's candidate set / are too
  improbable under the formal context.
- So the output-competition boundary holds **even with prefix-level joint search and no
  sampling variance**.
- Together with the earlier mechanisms — activation composition, multi-site, context-estimated
  direction, weight, per-token logit bias, best-of-N — **no method tried reliably yields both
  attributes**.

## What this means

Single-axis control is the working deliverable (the control surface). Reliable two-axis
control is **open**. The honest options now are:

1. **Richer search** — larger beam/top-k, or sampling-guided beam, so positive tokens enter
   the candidate set (a cost, not a guarantee).
2. **Accept the boundary** for competing style pairs and document it (the current state).
3. **Change the target** — a non-competing pair, or a model/probe where both markers have
   headroom and compatible realizations.

## Re-run

```
python llm/tools/frame_guided_beam.py --model mistral-7b-v02 --goal1 formal --goal2 positive \
    --probes 3 --beams 6 --topk 6 --lam 1.0
```
