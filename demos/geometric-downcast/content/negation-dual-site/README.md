# Dual-property site search — no single site both detects and steers

`llm/tools/negation_dual_site.py`; six architectures. Artifacts:
`neg_dual_<model>.json` and the merged `neg_dual_all.json`.

The user's theory predicts a *dual site*: at the depth where an idea forms and
stores its invariant, the axis relationship lives in one dimension, so the
mean-pooled (specific) and last-token (causal) directions coincide (cos → 1) and a
single direction both detects and steers. This sweeps relative depth and tests
exactly that.

At each layer L:
- `v_mean` = mean-pooled negation direction, certainty removed (specific);
- `v_last` = last-token negation direction (causal);
- `cos(v_mean, v_last)` = the coincidence the theory needs;
- for each of `v_mean`, `v_last`: detect (transfer ≥0.90, content ≥0.90, cross
  ≤0.60 on the mean site) and steer (held-out decision crosses at that layer);
  `dual = detect AND steer`.

## Result — 0 dual sites

| model | cos@0.3n | cos@0.5n | cos@0.8n | max cos | dual sites | last steers at (cross) |
|---|---:|---:|---:|---:|---:|---|
| Qwen-Instruct | 0.38 | 0.38 | 0.15 | 0.40 | **0** | L22 (cross 1.00) |
| Qwen-base | 0.38 | 0.36 | 0.13 | 0.38 | **0** | L22 (1.00) |
| Qwen-Coder | 0.40 | 0.40 | 0.20 | 0.40 | **0** | L22 (1.00) |
| TinyLlama | 0.16 | 0.38 | 0.16 | 0.38 | **0** | L18 (1.00) |
| Mistral-7B | 0.49 | 0.37 | 0.29 | 0.49 | **0** | L26 (1.00) |
| Pythia-1.4B | 0.38 | 0.30 | 0.19 | 0.38 | **0** | L19 (0.92) |

- **No layer on any model has a direction that both detects and steers.** The
  `mean` (specific) direction **never steers**; the `last` (causal) direction
  steers only in deep layers, where its cross is **0.92–1.00** (loses specificity).
- **The coincidence is anti-correlated with control.** `cos` peaks at φ⁻¹·⁵–φ⁻²
  in the shallow/mid layers (0.38–0.49) and **falls to φ⁻³·³–φ⁻⁴·³ deep**
  (0.13–0.29) — exactly where steering emerges.

## Reading — the invariant is one dimension; the control is a second

The theory is right about the **invariant**, wrong about it being the **control**:

- **The frame is a one-dimensional invariant.** The residual negation contrast is
  ~90% rank-1 (leading singular value 173 vs 39 in `negation_subspace`), and the
  frame direction is content-invariant (sentiment cos 0.913 across 24 topics,
  prior work). "Store one dimension for the relationship of axes" — yes, for the
  *representation*.
- **The control is a different axis.** At every depth the direction that
  represents the frame (mean) and the direction that controls the decision (last
  token) are separated, and they separate *more* as control emerges. So no single
  site stores both; "one dimension for the relationship" describes the invariant,
  not the controller.

The φ⁻² angle is the **measure of that separation**: the invariant axis and the
control axis are φ⁻² apart at mid depth and drift toward φ⁻⁴ deep. That is
consistent with the φ-probe: φ⁻² is separation, not unification.

## Honest limits

- The test uses mean-pooled-vs-last-token as the two candidate directions; other
  state types (attention, MLP outputs) are untested dual-site candidates.
- Relative depths only (`0.3–0.8n`); layers below 0.3n or the final norm layer are
  not covered.
- "Steer" = the held-out mean decision crosses at the layer's train crossover; a
  stricter per-item bar would only make dual rarer.
- Measurement / acceptance; the invariant reading is interpretation.

## Re-run

```
python llm/tools/negation_dual_site.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_dual_site.py --models mistral-7b,pythia-1.4b
```
