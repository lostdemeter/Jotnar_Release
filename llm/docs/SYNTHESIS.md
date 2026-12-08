# Lane contract: the write frame is the invariant (qualified)

Status: synthesis of the L14–L19 results on Qwen2.5-1.5B base → Instruct.
Measurements, not certificates. One model pair, 43–144 templated prompts.

## The object

Each layer interface is two local systems with a contract:

```
state    RES / OUT      the residual stream (a gauge: ~99.5 % of the norm, changes slowly)
write    D              the layer's message (0.4–0.7 % of the norm)
frame    U              the low-dimensional subspace the writes live in
transport S(RES)        the addressing from state to write
```

The task vector `ΔW = W_instruct − W_base` is **not** the object. It is the
weight change between the systems, and it is high-rank and nearly isotropic
with respect to the visited activation subspaces (`VISITS.md`).

## What was established

1. **The write is not in the state frame.** The write lives in directions the
   top state subspace does not contain (state-built U captures 37–53 %, write-
   built U 67–80 %; `CHAIN.md`). The state transport does not beat identity.
2. **The write frame is shared across depth.** A common train-prompt frame
   captures 67–80 % of every layer's held-out write at r=128 (random 8 %);
   holding out a whole layer still gets 24–53 % (`CHAIN.md`).
3. **The write frame is shared across checkpoints.** Base's frame captures
   88–94 % of instruct's write and vice versa, top-1 |cos| 0.993 (`STORE.md`).
4. **The frame is approximately behaviorally sufficient.** Replacing the write
   with its frame projection preserves top-1 at 0.84–1.00 across L14–L19
   (L14 own frame 1.00; `WRITE_REPLACE.md`, `PROFILE_2X2.md`).
5. **The linear store is a strict failure.** The state→write linear store
   captures ~30–50 % of the write and keeps top-1 at 0.93, **flat across rank
   64–384 and across checkpoints** (`WRITE_REPLACE.md`, `CROSS_STORE.md`). The
   bottleneck is the nonlinear `SWIGLU`, not rank or checkpoint.
6. **The frame transfer is layer-local.** The L14 base→instruct asymmetry
   reverses at L19; averaged over depth there is no stable containment order
   (`PROFILE_2X2.md`). Differences are 2–5 prompts out of 43.

## The contract, stated

- The invariant is the **shared write frame**. It survives the checkpoint change
  (88–94 %) and partially survives depth (24–53 % when a layer is held out). It
  is **approximately**, not exactly, behaviorally sufficient: dropping the
  out-of-frame write preserves most but not all top-1 decisions.
- The **coefficients** (addressing state→frame) are the active part. They are
  nonlinear; a linear store is checkpoint-agnostic only because it is equally
  poor everywhere (0.93 at every rank and checkpoint). The MLP is the address.
- "Rank is the cost": ~128–256 directions carry most of the frame; ~550 carry
  99.9 % (`CHAIN.md`).

This is the refined map: `local system = (state gauge, write navigation, shared
frame)`, and the contract between systems is the frame — not the weight, not the
task vector, and not a symmetric containment order.

## What is not claimed

- Not an exact contract, and not a certified artifact.
- Not a global containment order (rejected by the depth profile).
- Not a claim about the true addressing: the linear store is an approximation
  and its failure is a statement about that approximation.
- One model pair (1.5B base → Instruct), six layers, 43–144 templated prompts,
  SVD subspaces, f16-baked constants.

## Open

1. **More held-out prompts** — the current 43 cannot resolve 2–5-decision
   effects; a larger set is needed to decide whether the frame contract is exact
   on a declared quotient.
2. **Nonlinear store** — model the coefficients with a small nonlinear head and
   test at the same rank; this is the honest form of "the MLP is the address."
3. **All layers / 7B** — whether the shared frame and the rank cost scale.

## Documents

`VISITS.md` (ΔW negative) · `CHAIN.md` (frame across depth) · `STORE.md` (frame
across checkpoints) · `WRITE_REPLACE.md` (frame vs store behaviorally) ·
`CROSS_CHECKPOINT.md` (directional transfer) · `PROFILE_2X2.md` (depth) ·
`CROSS_STORE.md` (linear addressing across checkpoints).
