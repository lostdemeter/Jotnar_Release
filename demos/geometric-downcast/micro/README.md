# Micro-LLM frame testbed

A tiny transformer (`TinyGPT`, d=128, 3 layers, 4 heads) trained on a synthetic
language whose factors are known by construction: a 2×2 of sentiment ×
formality. The model reads a marker and predicts the cell. We then run the frame
battery on its final residual stream, and — the point of building our own model —
**steer that stream with the recovered directions** to test whether the frame is
a causal control knob.

Why build it: on Qwen the "frame" is an observed correlation in a system we do
not control. Here we vary the data-generating process one factor at a time.

## Regimes

- `fixed` — one token per cell (the Qwen v1 template: no marker diversity).
- `fused` — many single-token synonyms per cell (diversity, but each token is
  entangled: it carries both factors).
- `factorized` — marker = prefix (formality) + stem (sentiment), many of each;
  cells are compositions (the Qwen v2 structure).

Trained on 1200 content sentences, tested on 300 held-out content sentences;
5 seeds each; 1500 steps.

## Results (mean [min,max] over 5 seeds, α=4)

| metric | factorized | fused | fixed |
|---|---:|---:|---:|
| base accuracy | 1.00 | 1.00 | 1.00 |
| battery transfer sent/form | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 |
| battery cross s_on_f | 0.59 [0.02,1.00] | 0.42 [0.00,1.00] | 0.70 [0.50,1.00] |
| battery cross f_on_s | 0.47 [0.00,1.00] | 0.35 [0.00,0.97] | 0.90 [0.50,1.00] |
| +v_sent: neg→pos | 1.00 | 1.00 | 1.00 |
| +v_sent: formality kept | **0.69 [0.50,0.94]** | 0.50 [0.50,0.50] | 0.50 [0.50,0.50] |
| +v_sent: pos stayed | 1.00 | 1.00 | 1.00 |
| +v_form: informal→formal | 1.00 | 1.00 | 1.00 |
| +v_form: sentiment kept | **0.64 [0.50,0.91]** | 0.50 [0.50,0.50] | 0.50 [0.48,0.51] |
| +v_form: formal stayed | 1.00 | 1.00 | 1.00 |
| random: neg→pos | 0.00 | 0.00 | 0.00 |
| sum: both flip | 0.25 | 0.25 | 0.25 |

## What this says

1. **The battery's transfer metric cannot distinguish the regimes.** Every
   direction separates its own held-out pairs at 1.00 in every regime. "It
   separates the pairs" is much weaker than "it controls the factor."
2. **The battery's cross metric is not a reliable proxy for causal purity.**
   `fused` ranges from 0.00 to 1.00 across seeds while its causal purity is
   exactly chance on every seed. A low cross score does **not** mean the
   direction is a clean knob.
3. **The causal test separates them cleanly.** Steering with `v_sent` moves all
   neg samples to a pos cell in every regime (1.00), but keeps formality only in
   `factorized` (0.69, up to 0.94); `fused`/`fixed` are at chance (0.50) — the
   direction collapses formality. Same for `v_form` and sentiment. A random
   direction does nothing, and the sum steers independently (0.25 both-flip).
4. **Factorized marker structure is what yields a clean control direction.**
   When the marker factorizes into a formality morpheme and a sentiment
   morpheme, the mean-difference direction is closer to a pure knob. When the
   marker is a single entangled token, the direction still moves its own factor
   but drags the other with it.

This is a controlled explanation for the Qwen v1→v2 shift: varied, composable
markers let a factor-aligned direction emerge; fixed/entangled markers give a
direction that separates pairs but is not a clean control.

## Honest limits

- The toy is **supervised** (trained on the cell label), so it is a best case for
  factor alignment, not a model of an unsupervised general LM. The next
  experiment is an unsupervised next-token variant with no cell label, to see
  whether the frame becomes confounded like Qwen.
- Held-out is by *content*, not by marker; compositional generalization to
  unseen prefix/stem combinations is not tested yet.
- One architecture/size and 1500 steps; `factorized` purity is well above chance
  but not near 1.0 (0.69 mean). The content-residual metric is a toy artifact
  (~0.37) and is not used as a gate here.
- Measurement, not a certificate; no exact lane.

## Files

- `llm/micro/micro_frame.py` — corpus, model, training, battery, causal steering.
- `llm/micro/summarize_micro.py` — cross-seed table.
- `demos/geometric-downcast/micro/micro_{regime}_s{seed}.json`, `summary.txt`.

Re-run:
```
python llm/micro/micro_frame.py --regime factorized --seed 0 --steps 1500 --out target/micro
python llm/micro/summarize_micro.py
```
