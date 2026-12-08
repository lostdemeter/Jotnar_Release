# Cross-checkpoint store: the linear addressing is checkpoint-agnostic — L14

Status: transferring the state→write store between base and instruct does not
degrade it beyond its within-checkpoint level. The ceiling is the nonlinearity,
not the checkpoint. One layer, one pair, 43 held-out prompts.

## The 2×2

Replace L14's write with the linear store `(RES−μx)K diag(G)Vᵀ + μy` fit on the
named checkpoint's train prompts; compare f32 LOGITS to the unmodified model on
43 held-out prompts; rank 256. `zero` is bit-identical in every cell.
`top-1` / `KL(ref‖x)`:

| model \ store | own store | cross store |
|---|---|---|
| **instruct** | 0.93 / 4.27e-2 | 0.93 / 4.43e-2 (base) |
| **base** | 0.93 / 4.22e-2 | 0.91 / 7.53e-2 (instruct) |

## What it says

- **Cross ≈ within.** The instruct model gets 0.93 whether the store is fit on
  instruct or base; base gets 0.93 (own) vs 0.91 (instruct), one prompt. The
  linear map itself transfers; only base+instruct has a visibly larger KL
  (7.5e-2 vs 4.2e-2), so its flips are lower-margin.
- **The ceiling is the nonlinearity.** Within-checkpoint, the store is already
  flat across rank (`WRITE_REPLACE.md`: 0.93 from r=64 to 384). Cross-checkpoint
  it is also flat. So the missing behavior is not a checkpoint-specific linear
  object; it is the nonlinear map `SWIGLU` that a linear store cannot represent.
- Combined with the frame result (`STORE.md`: base/instruct frames share
  88–94 %), the picture is: the **frame** is shared across checkpoints, and the
  **linear part of the addressing** is checkpoint-agnostic; what is not shared
  is the nonlinear coefficient map, and no linear store captures it at any rank.

## Caveats

- L14, 43 templated prompts, f16 constants; KL values 4e-2–7e-2 (above the
  1e-6 floor). A 0.02 difference is one prompt.
- The store is a linear approximation; "checkpoint-agnostic" is a statement
  about that approximation, not about the model's true addressing.

## Reproduce

```sh
python llm/tools/model_write_replace.py INSTRUCT --snap SNAP \
  --acts acts_chain_14_19.npz --store-acts acts_base_L14_store.npz \
  --layer 14 --rank 256 --modes zero,store
```
