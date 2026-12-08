# Behavioral cross-checkpoint: the frame transfers base→instruct — L14

Status: the write frame is a behavioral contract across the base→instruct change,
but the transfer is **asymmetric** at L14. One layer, one model pair, 43
held-out prompts. Measurements, not certificates.

> **Depth update.** The all-layer profile (`PROFILE_2X2.md`) shows this L14
> asymmetry is **layer-local**: it reverses at L19, and averaged over L14–L19
> there is no stable direction. Treat the L14 result as a single-layer
> observation, not a global containment order. The frame is an *approximate*
> contract (top-1 0.84–1.00 across layers/cells), not an exact one.

## Method

Replace L14's write `D` with its projection onto a write frame `U` fit on a
**different** checkpoint's train prompts, then compare f32 LOGITS to the
unmodified model on the same 43 held-out prompts (held out by prompt). `zero`
mode (`D+0`) is bit-identical to the reference in every cell, so the build is
faithful; differences below are the replacement.

Rank 256. Frames fit on L14 `D` of the named checkpoint's train prompts.

## The 2×2

`top-1` / `KL(ref‖replaced)`:

| model \ frame | own / instruct frame | base frame |
|---|---|---|
| **instruct** | 1.00 / 8.31e-3 | **1.00** / 1.65e-2 |
| **base** | **0.88** / 1.38e-2 | 0.93 / 7.26e-3 |

(top-5: instruct 0.93 ↔ 0.90; base 0.91 ↔ 0.94.)

## What it says

- **base frame → instruct model: top-1 preserved (1.00).** The base write frame
  contains the instruct writes (base U captures 88–94 % of instruct D), so
  projecting instruct's write onto it loses nothing decision-relevant. The
  frame is a genuine contract in this direction.
- **instruct frame → base model: top-1 0.88** (5/43 flips). The instruct frame
  is narrower; projecting base's write onto it drops some decisions. But KL is
  *lower* (1.38e-2) and top-5 *higher* (0.91) than the forward cell, so the
  flips are low-margin (near-ties), not confident changes.
- **The instruct model is more robust to frame replacement than the base
  model**: on its own frame it keeps 1.00, while base+base is 0.93 with lower KL
  (7.26e-3). A small KL with argmax flips is the signature of flatter base
  logits / more near-ties. The fine-tune sharpens the decisions as well as
  shifting them.

So the contract is directional: **base is the broader frame; instruct is a
specialization that is contained in it.** That is what base → instruct
fine-tuning should look like, and it is what the numbers show.

## Caveats

- One layer (L14), one pair (Qwen2.5-1.5B base → Instruct), 43 templated
  prompts; f16-baked constants.
- All KL values are 7e-3–1.7e-2, above the 1e-6 conversion floor; top-1 is the
  decision metric, and the flips are few and low-margin.
- The frame mode compresses the **actual** write; it is not a predictive store.

## Next

1. Run the 2×2 across layers L14–L19 (and the 7B if disk allows) to see whether
   the base→instruct containment holds with depth.
2. Cross-checkpoint **store** (not just frame): apply base's state→write map to
   instruct and measure; expected to fail like the linear store, but it isolates
   the addressing from the frame.
3. If the containment is stable, state it as the lane's contract: the invariant
   is the write frame, transferred base→instruct; the coefficients are the
   active, checkpoint-specific part.

## Reproduce

```sh
# forward: instruct model + base frame
python llm/tools/model_write_replace.py INSTRUCT --snap SNAP \
  --acts acts_chain_14_19.npz --frame-acts acts_base_L14_rows.npz \
  --layer 14 --rank 256 --modes zero,frame

# reverse: base model + instruct frame
python llm/tools/model_write_replace.py BASE --snap SNAP \
  --acts acts_base_L14_rows.npz --frame-acts acts_chain_14_19.npz \
  --layer 14 --rank 256 --modes zero,frame
```
