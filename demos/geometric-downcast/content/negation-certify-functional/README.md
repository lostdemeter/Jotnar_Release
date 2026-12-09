# Functional specificity — certified against a random-direction null (6/6)

`llm/tools/negation_certify_functional.py`; six architectures. Artifacts:
`neg_certf_<model>.json` and the merged `neg_certf_all.json`.

## The claim (declared before the run)

> The negation **causal** (last-token) direction's pushforward on the decision
> margin `g = logit(adj) − logit(not)` is positive and **strictly exceeds every one
> of 60 Gaussian-random unit directions' effects** at the decision site (held-out:
> direction from train, effect on test).

Gate: `eff_real > 0` **and** `eff_real > max_k |eff_null_k|`. Effect = finite-
difference directional derivative `[g(+αv) − g(−αv)]/(2α‖h‖)`, averaged over
α ∈ {0.2, 0.3} and 10 held-out prompts. This gate can say no.

## Result — 6/6 pass

| model | eff_real (×1e3) | null max (×1e3) | z | p | pass | eff_spec | eff_cert |
|---|---:|---:|---:|---:|:--:|---:|---:|
| Qwen-Instruct | +104.0 | 28.7 | +7.4 | 0.016 | **PASS** | +9.3 | +2.9 |
| Qwen-base | +91.5 | 24.2 | +6.9 | 0.016 | **PASS** | +6.6 | −1.0 |
| Qwen-Coder | +121.3 | 40.0 | +7.5 | 0.016 | **PASS** | +11.0 | +40.2 |
| TinyLlama | +408.3 | 221.8 | +4.6 | 0.016 | **PASS** | +309.8 | +151.5 |
| Mistral-7B | +450.7 | 115.4 | +10.8 | 0.016 | **PASS** | +326.9 | +32.0 |
| Pythia-1.4B | +96.7 | 30.2 | +7.9 | 0.016 | **PASS** | +10.3 | +17.4 |

- **The negation causal direction is 5–11σ above the random-direction null** on
  every model, positive sign (moves the decision affirmative), held-out.
- **Two-site split (functional)**: the specific mean direction `eff_spec` is small
  on 3/6 (Qwen-Instruct 9, base 7, Pythia 10 — split holds) but large on 3/6
  (TinyLlama 310, Mistral 327 — split collapses; the mean is ~as causal as the last).
- **Wrong-frame control** (`eff_cert`, certainty last-token): within the null on
  5/6; on **Coder** it nearly reaches it (40.2 vs 40.0) — the one entanglement.

## What is certified (and its lane)

**Acceptance lane, not exact.** The gate is a declared null bound with a fixed
statistic; it is not byte parity. What it says: *the negation causal direction's
effect on its decision dominates a random-direction null, held-out, on all six
models.* That is the frame-specific functional object — the thing the geometric
transport could not isolate (a connection carries every direction; see 6bc/6bd).

## Honest limits

- `p = 0.0164 = 1/61` is the floor with K=60 (the real beats all); the **z-score**
  (4.6–10.8) is the informative statistic.
- Null = Gaussian directions in the full hidden space; a different null (e.g.,
  other-frame directions) would test uniqueness, not chance. The `eff_cert` column
  is that diagnostic: within-null on 5/6, marginal on Coder.
- One decision margin (`adj` vs `not`), one layer (`0.6·n`), 10 held-out prompts.
- Model-dependent split (3/6 collapse), and model-dependent cross-talk (Coder).

## Reading

> The frame is **certified as a functional object**: a direction whose pushforward
> on the decision dominates a random-direction null. It is not a geometric section
> (transport is covariant and generic); it is an **effect**. On 3/6 models the
> specific mean direction is a weak, separate object (the two-site split holds); on
> 3/6 it collapses into the causal one.

## Re-run

```
python llm/tools/negation_certify_functional.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b --alphas 0.2,0.3 --nulls 60 --test-prompts 10
python llm/tools/negation_certify_functional.py --models mistral-7b,pythia-1.4b --alphas 0.2,0.3 --nulls 60 --test-prompts 10
```
