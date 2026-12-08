# All-layer 2×2: the frame transfer is layer-local, not a global order

Status: the L14 cross-checkpoint asymmetry does **not** survive depth. The frame
is an approximate behavioral contract (top-1 0.84–1.00 across cells), not a
strict containment order. Measurements, not certificates.

## Method

Same as `CROSS_CHECKPOINT.md`, run for L14–L19: replace `L{L}_D` with its
projection onto a write frame fit on either checkpoint's train prompts, compare
f32 LOGITS to the unmodified model on the same 43 held-out prompts. Rank 256.
`zero` was bit-identical at L14 (and is layer-independent).

## The table (top-1)

| L | instruct+own | instruct+base | base+own | base+instruct |
|---:|---:|---:|---:|---:|
| 14 | 1.00 | 1.00 | 0.93 | 0.88 |
| 15 | 0.95 | 0.98 | 0.93 | 0.93 |
| 16 | 0.95 | 0.98 | 0.95 | 0.95 |
| 17 | 0.98 | 0.95 | 0.93 | 0.95 |
| 18 | 0.95 | 0.91 | 0.86 | 0.84 |
| 19 | 1.00 | 0.88 | 0.93 | 0.98 |
| **mean** | **0.972** | **0.950** | **0.922** | **0.922** |

## What it says

- **The L14 asymmetry is not systematic.** At L14 base→instruct is better
  (1.00 vs 0.88); at L19 it reverses (0.88 vs 0.98); at L15–L17 the two cross
  cells are within 0.03. Averaged over depth, base's frame is slightly *worse*
  for instruct (0.950 vs 0.972), and the instruct frame is equal to base's own
  for base (0.922). There is no stable "base frame is broader" direction.
- **Even the own frame is only approximately sufficient.** The within-checkpoint
  frame keeps top-1 at 0.95–1.00 (instruct) and 0.86–0.95 (base). At L18 both
  drop (0.95 / 0.86), so that layer's write carries more behaviorally relevant
  out-of-frame content. The L14 "frame is sufficient" result is the best case,
  not the rule.
- **The instruct model is more robust on average** (own 0.972 vs base 0.922),
  consistent with sharper fine-tuned logits, but this is a mean over six layers,
  not a per-layer law.

## Small-sample caution

43 prompts. A 0.05 difference is ~2 prompts; 0.88 vs 1.00 is 5. The direction
of the L14 asymmetry, and several per-layer differences, are within a handful of
decisions. The profile does not have the resolution to declare a stable
containment order; it does have the resolution to **reject** one.

## What survives

- The **linear store** failure is strict and rank-independent (`WRITE_REPLACE.md`:
  top-1 0.93 flat from r=64 to 384). That result is not sensitive to a few
  prompts.
- The **frame** is an approximate contract: it preserves most decisions
  (0.84–1.00) but not all, and the loss is layer-local (worst at L18).
- The **write frame is shared** in subspace (88–94 %, `STORE.md`); behavioral
  interchangeability is weaker and not directional.

## Next

1. **More prompts** (the current 43 cannot resolve 2–5-decision effects); the
   honest threshold is a larger held-out set.
2. **Cross-checkpoint store** (base state→write map on instruct): expected to
   fail like the linear store, isolating addressing from frame.
3. Report the lane contract as: the invariant is the **shared write frame**;
   it is approximately, not exactly, behaviorally sufficient; the coefficients
   are the active part.

## Reproduce

```sh
python llm/tools/model_write_replace.py INSTRUCT --snap SNAP \
  --acts acts_chain_14_19.npz --work-b BASE --acts-b acts_base_D_14_19.npz \
  --layers 14,15,16,17,18,19 --rank 256
```
