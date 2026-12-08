# Write replacement: the frame is the behavioral contract — L14

Status: the write **frame** preserves top-1 on held-out prompts; the linear
**store** does not, and adding rank does not fix it. One layer, one model,
43 held-out prompts. Measurements, not certificates.

## Method

At L14 the graph is `L14_OUT = L14_RES + L14_D`. A tool replaces `L14_D` and
rebuilds a f32-LOGITS artifact (`MATMUL_F16` constants + `ADD_BIAS`), then
compares to the unmodified model on **held-out** prompts (held out by prompt,
the `model_store` split):

| mode | replacement of `D` | what it tests |
|---|---|---|
| `zero` | `D + 0` | pipeline sanity; must equal the reference |
| `frame` | `D U Uᵀ` | keep the in-frame write, drop the orthogonal part |
| `store` | `(RES−μx) K diag(G) Vᵀ + μy` | predict the write from the state (linear) |

`U` is the top-r write frame fit on train prompts; the store is the reduced-rank
map from `RES` to `D`, also fit on train prompts. Constants are f16 (f32 bias).

## Results

`top1` / `top5` / `KL(ref‖replaced)` / `max_abs`, 43 held-out prompts:

| mode | r | top1 | top5 | KL | max_abs |
|---|---:|---:|---:|---:|---:|
| zero | — | 1.00 | 1.00 | 0.0 | 0.0 |
| frame | 64 | 0.98 | 0.90 | 2.23e-2 | 4.56 |
| frame | 128 | **1.00** | 0.91 | 1.42e-2 | 4.07 |
| frame | 256 | **1.00** | 0.93 | 8.31e-3 | 2.82 |
| store | 64 | 0.93 | 0.85 | 4.28e-2 | 4.77 |
| store | 256 | 0.93 | 0.85 | 4.27e-2 | 4.73 |
| store | 384 | 0.93 | 0.85 | 4.28e-2 | 4.76 |

## Interpretation

- **The frame is behaviorally sufficient for the decision.** At r≥128 the
  top-1 is unchanged (1.00), and KL falls with rank (2.2e-2 → 8.3e-3). The
  out-of-frame part of the write (~20 % of its energy) is behaviorally minor:
  you can drop it and still pick the same next token on every held-out prompt.
  (This is the L14 best case. Across L14–L19 the own-frame top-1 is 0.86–1.00;
  see `PROFILE_2X2.md`. The frame is approximately, not exactly, sufficient.)
- **The linear store is not, and rank does not help.** Top-1 is 0.93 and does
  not move from r=64 to r=384. The failure is the **addressing** — the map from
  state to coefficients — not the number of directions. More frame directions
  do not recover the nonlinear write.
- This is the gauge/active split, behaviorally: the **frame** (the gauge)
  carries the decision; the **coefficients** (the active part) are nonlinear and
  need the MLP. The `zero` mode reproducing the reference exactly (KL 0)
  confirms the replacement machinery is faithful, so the differences above are
  the replacements, not the build.

## Caveats

- One layer (L14), one model (Qwen2.5-1.5B-Instruct), 43 templated prompts.
- The frame mode uses the **actual** write projected; it is a compression, not
  a prediction. The store predicts from the state.
- KL 8e-3 at r=256 is above the 1e-6 conversion floor: top-1 is preserved but
  the distribution shifts. f16-baked constants are part of the measurement.

## Next

1. **Behavioral cross-checkpoint.** Replace instruct's L14 write with the
   **base** write frame (base and instruct share it at 88–94 %) and ask whether
   behavior stays instruct. That is the two-systems contract at the behavioral
   level.
2. **All-layer / 7B** profile of the frame-vs-store gap.
3. **Nonlinear store** if the coefficients must be carried: a small head on the
   state, tested at the same rank.

## Reproduce

```sh
python llm/tools/model_write_replace.py WORK --snap SNAP \
  --acts acts_chain_14_19.npz --layer 14 --rank 256 \
  --modes zero,frame,store
```
