# Frame battery v2 — minimal-edit pairs, cross-lingual map, composition

`minimal_pairs.json` (in the parent) gives 20 minimal-edit pairs per contrast
with varied markers. The battery (layer 14, held-out by pair) finds:

- **sentiment passes**: transfer 1.00, content 0.956/0.752, absolute cross 1.00,
  residual cross **0.40** — a residual-specific frame;
- formality/politeness transfer 1.00 but content 0.86/0.75 < 0.90, so the gate
  refuses them;
- the seven EN/ZH word axes transfer 1.00 (cross-lingual cos 0.31–0.53).

## Cross-lingual map (`cross_lingual.json`)

`llm/tools/cross_lingual_frame.py`, 46 EN→ZH word pairs, 75/25 split.

- **Word translation fails held out**: ridge and orthogonal Procrustes both give
  held-out top-1 **0.0** while the no-map cosine baseline is **0.25** (chance
  0.083). Train top-1 is 1.0, so the map memorizes 34 points in 1536 dims and
  does not generalize.
- **But the same map rotates the frame directions**: gender cos 0.51 → **0.96**
  (ridge) / 0.94 (Procrustes); size 0.53 → **0.93** / 0.91; sentiment
  0.31 → 0.03 / 0.03 (does not map). So a single fitted map aligns the
  gender/size **frames** without translating individual **words**.

Per-axis golden-Hadamard projection, leave-one-pair-out (2n held-out
predictions): EN plural survives at **r=64** (1.00), gender needs **r≈512**,
size/sentiment need ≥768; EN size and EN sentiment never reach 0.90 as projected
probes (max 0.85/0.875). `cross_lingual.json` has the full table.

## Composition (`composition.json`)

`llm/tools/frame_composition.py`, controlled hand-written 2×2
(sentiment × formality, `factorial_controlled.json`, 12 bases, 75/25).

- **Specific**: `cos(v_sent, F)=0.11`, `cos(v_formal, S)=0.17` (≤0.60); held-out
  effect sign sentiment **1.00**, formality **1.00**.
- **Not additive**: interaction norm `I/S = 1.46` (>0.50) and
  `cos(v_sent+v_formal, S+F) = 0.58` (<0.90). The two effects are separable and
  directionally predicted, but `v_A+v_B` does **not** predict the combined
  effect. Composition is refused on this data.

`factorial.json` is the model-generated factorial; its rewrites run away and
truncate, so it is **unusable** and was replaced by `factorial_controlled.json`.

## Zero selection: the frame is a distinct consumer (`zero-select/`)

`llm/tools/frame_zero_select.py` runs the deterministic GA in `zero_select.py`
with two consumers on the same sentiment frame and scores both selected subsets
on held-out pairs:

- **JL** (preserve activation pairwise distances) vs **frame** (preserve the
  frame readout `X·v`, i.e. weight fitness with `w=v`).

| r | Jaccard(JL,frame) | frame rel (JL / frame) | frame sign (JL / frame) | JL mean (JL / frame) |
|---:|---:|---:|---:|---:|
| 176 | 0.31 | 1.40 / **0.53** | 0.80 / **1.00** | 0.095 / 0.076 |
| 64  | 0.08 | 1.39 / **0.75** | 0.60 / **0.90** | 0.167 / 0.142 |

The two objectives pick nearly disjoint zero subsets, and the JL-selected
subset **destroys** the held-out frame readout (sign 0.60–0.80, relative error
1.4) while the frame-selected subset preserves it (sign 0.90–1.00).

Two honest caveats:

- The **strict trade-off is not shown** (`strict_tradeoff=false`): the JL GA
  overfits its 30 selection activations, so the JL-selected subset is *also*
  worse on held-out JL distortion than the frame-selected subset. What is shown
  is that a JL selection can be frame-hostile, not that each consumer wins on
  its own metric.
- The legacy first-r subset is **best on JL** at r=64 (`jl_mean=0.091`) and
  **worst on the frame** (`frame_rel=2.31`, sign 0.60). That is the cleanest
  statement of the result: **JL-optimal zeros are not frame-optimal.**

So zero selection is a **frame-sensitive parameter**, not a neutral
precondition — the choice of zeros belongs in the frame record.

Re-run:
```
python llm/tools/frame_battery.py --pairs demos/geometric-downcast/frames/minimal_pairs.json --out target/frame-v2/minimal
python llm/tools/cross_lingual_frame.py --out target/frame-v2
python llm/tools/frame_composition.py --factorial demos/geometric-downcast/frames/v2/factorial_controlled.json --out target/frame-v2
python llm/tools/frame_zero_select.py --r 176 --out target/frame-zero-select/r176
python llm/tools/frame_zero_select.py --r 64 --out target/frame-zero-select/r64
```

Write-up: workspace `synthesis/FRAME_BATTERY_V2.md`.
