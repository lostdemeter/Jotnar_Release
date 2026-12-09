# WBP fit — trained interaction readout (Jotnar lane) — no generalizable interaction

The wall is the conjunction "formal AND positive" — a product interaction. This is the
*trained* version of the WBP basis search:

- **Jotnar lane**: `interact3.asm` is a real Jotnar listing `P = a·F + b·S + c·F·S`,
  `L = (P − T)²`; `make_payload.py` emits an exact-shape listing + payloads;
  `run_jotnar_fit.sh` trains `a,b,c` with **`jotnar-fit`** (interpreter reverse-mode
  `grad::grad` + host Adam). No Python stand-in for the training.
- **Driver**: `llm/tools/frame_wbp_fit.py` / MCP `frame_wbp_fit` collects `F = h·v_f`,
  `S = h·v_s`, `T` = the conjunction outcome of the additive move; ridge-fits the 3-term
  readout on train, reports `c` on held-out, then **peels** the residual (adds interaction
  features, recomputes AR(2)) until ergodic — with a data-sufficiency guard.

## Results (Mistral L16, n=16 prompts)

| fit | train R² | test R² |
|---|---:|---:|
| linear `aF+bS` | +0.12 | −0.57 |
| interaction `aF+bS+cF·S` | +0.13 | **−0.68** |

- ridge `c_hat = −0.079`.
- **Jotnar-fit (Adam, exact shape)**: `A=0.705, B=2.050, C=−2.169`; train loss 0.165, val
  0.060 — but **val R² = −0.72** vs a constant predictor's **−0.01**. The large `C` is
  **train-only**; the interaction does not generalize.
- **Peel**: AR(2) of the residual = **0.052** after the 3-term fit → would be "ergodic", but
  the readout has no signal, so the tool reports **`no-signal`**, not a self-similar finding.

## Why (the feature, not the model)

`F = h·v_f` ranges over **[−0.21, 0]** — the last-token *pre-move* hidden state is nearly
orthogonal to the contrast direction. The readout has almost no dynamic range, so it cannot
predict the conjunction; the product coefficient fits noise.

## Post-move feature (retry)

Switched `F = h·v_f` to the **post-move** state (the hidden residual after the additive push),
which finally has dynamic range: `F ∈ [2.56, 2.77]`, `S ∈ [2.75, 2.91]` (the push moved the
projection by ~2.7). Result:

| fit | train R² | test R² |
|---|---:|---:|
| linear | +0.02 | −0.05 |
| interaction | +0.01 | −0.03 (`c_hat = +0.009`) |

- **Still `no-signal`.** With dynamic range, the conjunction is still not linearly/bilinearly
  decodable from the two projections at L; `c ≈ 0`. Peel AR(2) = 0.099 (borderline) but the
  no-signal guard refuses to call it a discovery.
- So the wall is **not** a product interaction in the hidden-state projections at L — pre or
  post. The conjunction is not represented there as a linear/bilinear function of `v_f, v_s`.

## A real bug the retry exposed (affects the whole frame track)

**`output_hidden_states` captures a decoder layer's output *before* its forward hook.** We
measured `(h_post − h_clean)·v = 0.0` while the push was demonstrably active in `generate`.
So any "post-move state" read via `hidden_states[L]` was the clean state. Fix: read the
**input to the next layer** (the hook-modified residual) with a `forward_pre_hook` on
`layers[L]`. Steering itself was never affected (generation uses the modified stream); only
*readouts of the post-move state* were.

## Reading

- The **automation works**: Jotnar trains the listing, the driver fits/peels, and the
  guard refuses to call `ergodic` when the fit doesn't generalize.
- But this run **does not break the wall**: there is no generalizable interaction in this
  *feature representation* at n=16. That is a feature/representation negative, not a proof
  that no interaction exists.
- **Next**: collect `h` under the additive move (post-perturbation state), or use
  marker/logit-margin features, or scan layers/tokens — so the readout has dynamic range
  before retrying the fit.

## Re-run

```
python llm/tools/frame_wbp_fit.py --model mistral-7b-v02 --layer 16 \
    --goal1 formal --goal2 positive --samples 4 --peel 4 --jotnar-fit
# then, on the emitted features.json:
JOTNAR_FIT=$PWD/target/release/jotnar-fit \
  ./demos/geometric-downcast/wbp-fit/run_jotnar_fit.sh features.json
```
