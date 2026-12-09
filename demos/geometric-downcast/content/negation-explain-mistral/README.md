# Mistral — represents politeness as well as the others; the failure is control, not representation

`llm/tools/negation_explain_mistral.py`; six architectures. Artifacts:
`neg_mistral_all.json`.

Mistral was the one genuine outlier in the politeness certificate (6bm: fails at every
layer). Is its politeness *representation* weak, or is it a control/readout problem?
From the politeness pairs alone, at layers 0.6n and 0.75n:

- **coherence** = mean cos(per-pair direction d_i, mean_dir) — is the direction consistent?
- **transfer** = held-out fraction with cos(d_test, mean_dir) > 0 — does it separate?
- **snr** = ‖mean_dir‖ / mean‖d_i‖ — signal-to-noise.

## Result — representation is uniform; only control differs

| model | coherence (0.6 / 0.75) | transfer | snr | certifies? |
|---|---|---:|---:|---|
| **Mistral-7B** | 0.47 / 0.47 | **1.00** | 0.47 | **no** |
| Qwen-Instruct | 0.49 / 0.46 | 1.00 | 0.50 / 0.46 | yes |
| Qwen-Coder | 0.46 / 0.46 | 1.00 | 0.35 / 0.41 | yes |
| TinyLlama | 0.50 / 0.56 | 1.00 | 0.50 / 0.56 | yes (0.75n) |
| Pythia-1.4B | 0.51 / 0.53 | 1.00 | 0.52 / 0.53 | yes |
| Qwen-base | 0.50 / 0.47 | 1.00 | 0.52 / 0.47 | yes |

**Mistral's politeness direction is as coherent (~0.47) and perfectly separating
(transfer 1.00) as every other model's.** It is *not* a weak representation.

## The reading

> Mistral **represents politeness as well as the robust models** — the direction
> separates held-out polite/rude pairs perfectly, with the same coherence and SNR. Its
> certificate failure is therefore **not representational**: it is a
> **representation → control decoupling** — the politeness direction does not move the
> *decision margin* the way the same-quality directions do in Qwen/Pythia.

This is exactly the program's core distinction, showing up one last time: **what the
frame is (representation) ≠ whether it moves a decision (control).** Mistral has the
former; on this decision readout it lacks the latter.

## Honest limits

- This diagnoses the *kind* of failure (control, not representation); it does not yet
  explain *why* Mistral's direction is decoupled (which output readout — if any — it
  does control; whether the carrier's decision margin is the right probe).
- Coherence ~0.47 is uniform and moderate — separable but not clean anywhere.
- One split, two layers, politeness pairs only.
- Measurement/acceptance.

## Next

- **Find what Mistral's politeness direction *does* control** — generation-level
  register, a different decision margin, or a structural/speech-act readout.
- **Test the decoupling directly** — cos(v_polite, decision gradient) per model; is
  Mistral's lower?
- **Distributional register** — does Mistral change *sampled* politeness even if the
  single margin doesn't move?
