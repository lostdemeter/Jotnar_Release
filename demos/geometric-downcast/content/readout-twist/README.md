# Readout sees the twist? — a negative in this setup

`llm/tools/readout_twist_sweep.py`, Qwen2.5-Coder-1.5B-Instruct.

The prior work found a Z2 cocycle in the top-2 hidden-state frame. This asks
whether the **readout** sees it. Perturb the last-token input embedding in a 2D
plane, collect the final hidden states and the code-vs-prose logit gap, find the
local horn (min σ2−σ3 in a 3×3 neighborhood), walk a loop around it, and compare:

- **frame sign** = product of the signs of consecutive top-2 frame overlaps
  (−1 = a Z2 twist);
- **readout parity** = parity of gap sign changes around the loop (1 = it flips).

## Result (3 layers × 6 random planes = 18 loops)

| frame sign | n | readout parity 1 |
|---|---:|---:|
| +1 (no twist) | 14 | **0.286** |
| **−1 (twist)** | 4 | **0.250** |

The four twisted loops `(layer, trial, horn gap, parity)`:
`(10,5,1.03,0)`, `(14,0,1.02,0)`, `(18,0,0.56,1)`, `(18,4,0.81,0)`.

**The readout does not see the twist in this setup**: parity 1 is as common for
untwisted loops as for twisted ones. The Z2 structure is real in the
representation, but not behavioral here.

## Caveats (why this is a first pass, not a verdict)

- Horn gaps are 0.56–1.03 — weak, not clean diabolical points; the prior work
  scanned 15×15 and found 1–4 horns per plane.
- The readout gap is tiny (range ~0.03), so the parity measure is noisy.
- The moving frame is estimated from only 3 loop points; crude.
- One prompt, one model, random planes; the prior work used a specific
  token/plane and found the twist at specific layers.
- The "logit dose sensitivity" readout in the prior Next may be a different
  measure than the code-vs-prose gap.

## What would change the verdict

A cleaner horn (σ2−σ3 ≈ 0), a larger readout variation, a denser loop, and a
probe that is genuinely sensitive to the frame (not just the token gap). If those
co-vary with the frame sign, the Z2 bit is behavioral.

## Re-run

```
python llm/tools/readout_twist_sweep.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct --out target/readout-twist
```
