# Cross-model negation — the raw operator transfers, the fine residual is model-specific

`llm/tools/negation_cross_model.py`; six architectures. Artifacts: the six
`neg_cross_<model>.json` files and the merged `neg_cross_all.json`.

Layers resolved by **relative depth** (spec at `0.5·n`, control at `0.6·n` and
`0.8·n`) via the `frame_loop` layer-list convention (`model.layers`,
`gpt_neox.layers`, `transformer.h`). Thresholds unchanged: transfer/content ≥
0.90, orth cross ≤ 0.60, causal ≥ 0.90, null ≤ 0.5×shift.

## The table

| model | arch | n | spec L | ctrl L | remove_cert orth | resid_all orth | truth-modal neg→cert | cert→neg | causal sign | verdict |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-1.5B-Instruct | Qwen2 | 28 | 14 | 17,22 | 0.43 | 0.60 | **1.00** | 0.95 | 0.98–1.00 | **pass** |
| Qwen2.5-1.5B (base) | Qwen2 | 28 | 14 | 17,22 | 0.43 | 0.60 | **1.00** | 0.85 | 1.00 | **pass** |
| Qwen2.5-Coder-1.5B | Qwen2 | 28 | 14 | 17,22 | 0.58 | 0.60 | **1.00** | 0.98 | 0.98–1.00 | **pass** (ctrl leaks) |
| TinyLlama-1.1B-Chat | Llama | 22 | 11 | 13,18 | **0.70** | 0.60 | **1.00** | 0.98 | 0.92–1.00 | **pass** (resid_all only) |
| Mistral-7B-Instruct-v0.3 | Mistral | 32 | 16 | 19,26 | 0.47 | 0.53 | **1.00** | 0.88 | 1.00 | **pass** |
| Pythia-1.4B | GPT-NeoX | 24 | 12 | 14,19 | 0.43 | 0.50 | **1.00** | 0.87 | 1.00 | **pass** |

Controls: **wrong spec fails on 6/6** (orth cross 1.00 everywhere).
**Wrong control fails on 5/6** — on the **Coder** model the certainty last-token
direction also shifts the negation gap (sign 0.94), so its causal control does not
discriminate.

## Two findings

**1. The truth-modal axis is universal.** On all six architectures — including
GPT-NeoX (Pythia) and a different family (Mistral) — the raw mean-pooled negation
direction classifies certainty pairs at **1.00**, and the certainty direction
classifies negation at **0.85–0.98**. Negation and certainty share a dominant
truth-modal axis in every model tested.

**2. The fine specific residual is model-dependent.** The plain `resid_all`
construction (remove all other-frame means) certifies on **6/6** — orth 0.50–0.60,
causal 0.92–1.00. But the *stable* `remove_cert_only` construction passes on 5/6
and **fails on TinyLlama (0.70)**. And the causal control leaks on the Coder.

## The reading

> The **raw frame** (the truth-modal operator axis) is a low-dimensional,
> magnitude-carried contrast that **transfers across architectures**. The **fine
> specific decomposition** (which sub-axis is negation vs certainty vs number) is
> **system-specific** — it certifies on most models, but which residual is stable,
> and whether the causal control stays clean, depends on the model.

That is the empirical shape of "the context applies to other systems, but its fine
reading is designed for the system it is information for."

## Honest limits

- `resid_all` sits exactly at the 0.60 boundary on three models (Qwen/base,
  TinyLlama 0.60; Coder 0.60); it is a boundary pass, not a comfortable one.
- The specificity reference is the other syntactic frames; broader semantic
  specificity is untested.
- Causal is an acceptance measurement (sign consistency), not byte parity.
- The Coder causal-control leak is a real discriminability failure for that model,
  not a noise artifact.
- Relative-depth resolution is a choice; absolute best layers may differ per model.

## Re-run

```
python llm/tools/negation_cross_model.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_cross_model.py --models mistral-7b,pythia-1.4b
```
(script name: `negation_cross_model.py`)
