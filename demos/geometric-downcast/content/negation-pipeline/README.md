# Negation pipeline — composition re-gated: detector universal, controller model-gated

`llm/tools/negation_pipeline.py`; six architectures. Artifacts:
`neg_pipe_<model>.json` and the merged `neg_pipe_all.json`.

The two halves were certified separately: `v_spec` (mean, certainty-removed) says
*what* the frame is; `v_ctrl` (last-token, causal layer) *controls* the decision.
This composes them into one **detect-then-steer** pipeline and **re-gates the
composition** — a composition of certified parts is not certified.

Parameters are fit on train (75%): `v_spec`, `v_ctrl`, and the operating alpha
`a_cross` (the train mean-decision crossover). Held-out (25%) is scored end to end.
Bars unchanged: detect ≥0.90, cross false-accept ≤0.60, decision crosses at
`a_cross`, controls do not cross; the stricter **realization** bar is per-item
flip ≥0.90 at the strongest steering (α = −4).

## Result

`a_cross` = train crossover; `mean_gap` = held-out mean decision gap at `a_cross`
(≤0 means the decision crossed); **ceiling** = per-item flip at α=−4.

| model | detect | cross | a_cross | mean_gap | flip@cross | **ceiling flip** | null | wrong | re-gate(mean) | pipeline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| Pythia-1.4B | 1.00 | 0.48 | −1.0 | −0.35 | 0.62 | **0.96** | 0.00 | 0.00 | **PASS** | **PASS** |
| Qwen-1.5B-Instruct | 1.00 | 0.38 | −2.5 | −1.00 | 0.67 | **1.00** | 0.00 | 0.12 | PASS | fail (ctrl 0.12) |
| Qwen-1.5B-base | 1.00 | 0.43 | −3.0 | −0.30 | 0.46 | 0.83 | 0.00 | 0.04 | PASS | fail (ceiling 0.83) |
| Qwen-Coder-1.5B | 1.00 | 0.52 | −2.5 | −0.69 | 0.75 | 0.71 | 0.08 | 0.25 | fail (wrong crosses) | fail |
| Mistral-7B | 1.00 | 0.60 | −1.5 | **+0.51** | 0.25 | 0.12 | 0.00 | 0.00 | fail (no transfer) | fail |
| TinyLlama-1.1B | 1.00 | **0.90** | none | — | — | — | — | — | fail (specificity) | fail |

## Findings

- **The detector is universal: 6/6 at 1.00.** `v_spec` identifies held-out negation
  pairs perfectly on every model — the "what the frame is" half transfers.
- **The composed pipeline certifies on 1/6 (Pythia-1.4B)** at the full shipping bar
  (decision crosses, per-item flip 0.96, null and wrong-control clean). **Qwen-
  Instruct** matches it on detect/cross/flip (1.00) but **fails the wrong-control at
  the ceiling (0.12 > 0.10)**.
- **The mean-level re-gate passes 3/6** (Pythia, Qwen-Instruct, Qwen-base).
- **Failure modes are model-specific, not noise:**
  - **Coder** — the certainty (wrong-control) direction also crosses the decision
    (mean −1.44, flip 0.75): the causal part is entangled with certainty.
  - **TinyLlama** — the detector false-accepts **90%** of one other frame
    (cross 0.90 > 0.60): not specific enough.
  - **Mistral** — the train operating alpha does not transfer (held-out mean
    +0.51) and the ceiling is only 0.12: the steering is non-monotonic/weak here.

## The reading

> A composition of certified parts is **not** certified: the negation pieces, each
> certified on Qwen-Instruct, compose into a full pipeline on only **1/6** models.
> The **detector half is universal**; the **controller half is model-gated**. That
> is the honest shipping boundary of the geometric negation object: it reliably
> says *what the frame is* everywhere, and reliably *moves the decision* on a
> subset (Pythia, and Qwen-Instruct up to the control).

This is the discipline working as intended — the composition is re-gated, fails on
5/6, and the failures are named mechanisms (entanglement, specificity, transfer),
not a threshold being moved.

## Honest limits

- 24 train / 24 held-out items; binary decisions → flip rates are coarse (1/24 ≈
  0.04 steps) and `a_cross` is a mean threshold.
- Relative-depth layers (`0.5·n` spec, `0.6·n` causal); a per-model layer search
  could move individual verdicts.
- The ceiling α=−4 is a strong perturbation; per-item flips there can include
  off-manifold effects (that is why the wrong-control bar matters).
- Decision-level (sequence score), not text; measurement, not a certificate.

## Re-run

```
python llm/tools/negation_pipeline.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_pipeline.py --models mistral-7b,pythia-1.4b
```
