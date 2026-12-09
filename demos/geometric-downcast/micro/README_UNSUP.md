# Unsupervised micro-LLM — predictive role vs supervision

Companion to the supervised testbed. Same `TinyGPT`, but trained as a **causal
LM** on

```
<bos> <marker1> <marker2> the <noun> <verb> <cont> .
```

with **no cell label**. The continuation word `<cont>` is the only thing the
marker can influence, and we compare:

- **predictive** — `cont` cell = marker cell (the factor has a predictive role);
- **null** — `cont` cell = noun index % 4 (the factor is present but has no
  predictive role).

The battery probes marker-based pairs at the verb readout (the position that
predicts `<cont>`); the causal test steers that readout with the marker
direction and decodes the continuation cell. 5 seeds, held-out content, α=4
(steering scaled by the projection's std; the sweep is in the JSONs).

## Results (mean [min,max], 5 seeds)

Predictive, by marker regime:

| metric | factorized | fused | fixed |
|---|---:|---:|---:|
| transfer sent/form | 1.00/1.00 | 1.00/1.00 | 1.00/1.00 |
| battery cross s_on_f | 0.60 [0.42,0.71] | 0.47 [0.29,0.56] | 0.42 [0.21,0.70] |
| +v_sent neg→pos | 1.00 | 1.00 | 1.00 |
| **+v_sent formality kept** | **0.95 [0.92,0.97]** | 0.51 [0.42,0.68] | 0.46 [0.31,0.68] |
| +v_form informal→formal | 1.00 | 1.00 | 1.00 |
| **+v_form sentiment kept** | **0.95 [0.91,0.98]** | 0.46 [0.19,0.57] | 0.48 [0.37,0.73] |
| random neg→pos | 0.00 | 0.00 | 0.00 |

Null (factorized, no predictive role):

| metric | value |
|---|---:|
| transfer sent/form | 0.73 / 0.71 |
| +v_sent neg→pos | 0.00 |
| +v_sent formality kept | 0.00 |
| random neg→pos | 0.00 |

## What it says

1. **Supervision is not required.** Without any label, when the factor predicts
   the continuation, `factorized` yields a near-clean causal frame (0.95
   purity), *better* than the supervised version (0.69). The factor's
   **predictive role**, not the label, is what builds the frame.
2. **A predictive role is required.** In the null condition the factor is
   present in the input but predicts nothing; the battery transfer itself drops
   to 0.73/0.71 and the direction has **zero** causal control (0.00 at every α).
   A decorative token is not a frame.
3. **Entanglement is the confound, not the absence of supervision.** With a
   predictive role but `fused`/`fixed` markers, transfer is still 1.00 and the
   direction still moves its *target* factor (1.00), yet causal purity is at
   chance (0.46–0.51). This is the Qwen situation: an unsupervised LM with an
   entangled marker gives a mean-difference direction that separates pairs
   without being a clean knob.
4. **Battery transfer is invariant across regimes; causal purity discriminates.**
   Transfer 1.00 in all three predictive regimes; purity ranges 0.46–0.95.

## Honest limits

- Synthetic language, one architecture/size, 1500 steps, 5 seeds, held-out by
  content. The null uses a noun-determined continuation; other nulls are
  possible.
- Causal purity is measured at α=4 after a threshold (the sweep is in the JSONs);
  `factorized` is well above chance but not 1.0.
- Measurement, not a certificate; no exact lane.

## Files

- `llm/micro/micro_unsup.py`, `llm/micro/summarize_unsup.py`.
- `demos/geometric-downcast/micro/unsup/unsup_*.json`, `summary.txt`.

Re-run:
```
python llm/micro/micro_unsup.py --objective predictive --regime factorized --seed 0 --out target/micro-unsup
python llm/micro/summarize_unsup.py
```
