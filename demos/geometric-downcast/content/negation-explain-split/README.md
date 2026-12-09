# Explaining the model split — mostly a layer artifact, Mistral the genuine outlier

`llm/tools/negation_explain_split.py`; six architectures. Artifacts:
`neg_split_<model>.json` and the merged `neg_split_all.json`.

6bl certified the pre-registered politeness pair on Qwen-Instruct/Coder + Pythia, and
failed TinyLlama + Mistral — at layer `0.6n`. This sweeps layers with a **fixed
declared carrier** ("Request:") and gates the politeness direction on each 3-fold
held-out fold. Question: is the split a layer artifact or a real model property?

## Layer sweep — OOF pass rate (3-fold, carrier "Request:")

| model | 0.4n | 0.6n | 0.75n | 0.9n | best |
|---|---:|---:|---:|---:|---:|
| Qwen-Instruct | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Qwen-base | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Qwen-Coder | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Pythia-1.4B | 0.67 | 1.00 | 1.00 | 1.00 | 1.00 |
| **TinyLlama** | 0.00 | 0.00 | **1.00** | 0.67 | **1.00 @ 0.75n** |
| **Mistral-7B** | 0.00 | 0.00 | 0.33 | 0.33 | **0.33** |

## The decomposition of the split

- **Layer-robust (Qwen ×3, Pythia)**: pass at **every** layer ≥0.6. Their 6bl
  certification is real and depth-independent.
- **Layer-sensitive (TinyLlama)**: fails at 0.4/0.6n but **passes fully at 0.75n**.
  So 6bl's TinyLlama "fail" was a **layer artifact** — at the right depth it certifies
  (3/3). Its register representation stabilizes deeper.
- **Genuinely weak (Mistral-7B)**: **fails at every tested layer** (best 0.33). This is
  a real model limitation for this carrier, not a layer choice.

## The corrected picture

> The "model split" is **mostly a layer choice**: at `0.75n` five of six models pass
> (all but Mistral). The 6bl "3/6" came from fixing `0.6n`, which is too shallow for
> TinyLlama. **Mistral is the one genuine outlier** — it never certifies, at any
> tested depth.

So register control is **layer-dependent and model-gated**: the robust models work at
all depths, TinyLlama needs a deeper layer, and Mistral does not have a usable
politeness direction on this carrier.

## Honest limits

- `0.75n` was chosen after observing the sweep, so the "5/6 at 0.75n" is a best-layer
  (slightly optimistic) estimate. The robust conclusion is the *decomposition*:
  TinyLlama's failure is layer-specific; Mistral's is not.
- One carrier ("Request:"), 3 folds, 3 held-out prompts/fold, one alpha (0.2).
- Why Mistral fails at every depth is still unexplained (tokenizer? distributed
  register? different speech-act encoding?).
- Measurement/acceptance.

## Next

- **Pre-register 0.75n** on fresh models (or k-fold over layers) to make "5/6" a clean
  claim.
- **Explain Mistral**: other carriers at 0.75n, or a non-single-token register readout
  (does Mistral represent politeness as a distributed/structural feature?).
- **Distributional register** readout for all models.
