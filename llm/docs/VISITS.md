# Visited-subspace factor of ΔW — Qwen2.5-1.5B, L14

Status: instrument validated, first result **negative**. The visited-subspace
factor does not reproduce the prior `SHAPE_UNTANGLE` advantage for a task
vector. This note states what was measured, why one of the obvious metrics is
rigged, and what the corrected object is.

## Object

For one stream, the base→instruct task vector is

```
ΔW = W_instruct − W_base          shape (d_in, d_out)      (row convention: y = x W)
```

The prior `SHAPE_UNTANGLE` result factored a **weight** `W` on the subspaces the
model visits, `C = U_inᵀ W U_out`, and found factorized sections beat a global
SVD at the same rank by 2–6×, at rank 1024–2048. This experiment asks whether the
same holds for the **task vector** `ΔW`.

Data: 144 prompts (`llm/prompts/visits_128.json`), base activations at L14.
Two captures:

- **last-token:** one state per prompt (144 rows), the position that predicts
  the next token;
- **all-token:** the first 32 rows per prompt, masked to the true length
  (1066 token rows, 101 train prompts / 727 train rows, 339 test rows).

Streams (validated against transformers, cosine 0.9999997):
`N1`, `A` (attention context, pre-`o_proj`), `O` (post-`o_proj`), `RES`, `GU`
(columns `[up|gate]`), `M`, `D`. `QKV` is not reliable: in-place `ROPE`
rewrites the Q/K slices.

## What was measured

### 1. Held-out operator error (all-token)

`U_in`, `U_out` from **train** token rows; error on **test** rows,
`‖xΔW − xΔW_hat‖ / ‖xΔW‖`. `ΔW_hat` is either the global rank-r SVD or the
visited factor `U_in (U_inᵀΔW U_out) U_outᵀ`.

| weight | r | global test | visited test | vis/glob | visited block energy |
|---|---:|---:|---:|---:|---:|
| WGU | 727 | 0.216 | 0.978 | 4.5× | 0.024 |
| WDOWN | 727 | 0.255 | 0.730 | 2.9× | 0.052 |
| WO | 727 | 0.096 | 0.694 | 7.3× | 0.268 |

The visited factor is worse at every rank; in-sample error is the same as
held-out (e.g. WGU r=727: 0.977 train, 0.978 test). It is not memorizing the
fitting rows either.

### 2. Why that metric is rigged

The Frobenius (and operator) reconstruction error of a rank-r matrix is
**minimized by the SVD** (Eckart–Young). A visited factor, which is one
particular rank-r projection, can never beat the global SVD on this metric,
in-sample or out. So the table above is true but not a fair test of the prior
claim: the prior 2–6× was a **downstream** error after composing the layer, not
a reconstruction error of the weight.

### 3. The clean question: is ΔW confined to the visited inputs?

This does not depend on the output basis or on Eckart–Young. Project the rows of
ΔW onto the visited **input** subspace and compare with a random subspace of the
same dimension:

```
input_captured(r) = ‖U_inᵀ ΔW‖_F² / ‖ΔW‖_F²
```

| weight | d_in | r | visited | random (r/d_in) | excess |
|---|---:|---:|---:|---:|---:|
| WGU | 1536 | 727 | 0.506 | 0.473 | +0.033 |
| WDOWN | 8960 | 727 | 0.113 | 0.081 | +0.032 |
| WO | 1536 | 727 | 0.569 | 0.473 | +0.096 |

At `r=1024`: WGU 0.687 vs 0.667, WDOWN 0.145 vs 0.114, WO 0.711 vs 0.667. The
visited subspace buys only 3–10 points over a random subspace of the same size.
**ΔW is close to isotropic with respect to the visited input directions.** It is
high-rank (518/1536 threads for 99 % at L14 WQKV), and its action is not
concentrated where the model looks.

## Interpretation

- The task vector `ΔW` is a different object from the weight `W`. The prior
  visited-subspace advantage was measured on `W` with a downstream metric; it
  does not transfer to `ΔW`.
- One modeling correction is needed for a *fair* `ΔW` factor: `U_out` must span
  the **induced output change** `ΔY = XΔW`, not the base outputs `Y = XW_base`.
  This run used the base outputs, so the visited block energy is doubly
  understated. The input-side result (section 3) is unaffected and already
  decisive.
- The meaningful metric for the prior claim is **end-to-end**: replace the
  stream with `W_base + ΔW_hat`, run the model, and compare KL/top-k against
  base and instruct on held-out prompts. That is the next experiment; it needs
  no new lowering (`MATMUL`/`ADD`), only a custom `ΔW_hat`.

## What is reusable now

- `llm/tools/model_hidden.py` — validated hidden-stream probe (last row or first
  N rows; f32; arena off; `gemm_f16_out` off).
- `llm/tools/model_visits.py` — the factor, train/test split by prompt, global
  vs visited at matched rank, in-sample and held-out.
- 144-prompt set and the activation npz format `[P, N, dim] + lengths`.

## Next

1. **End-to-end factor test:** apply `W_base + ΔW_hat` for global vs visited at
   r = 256/512/1024 and measure KL on held-out prompts. This is the honest form
   of the prior "2–6×" claim.
2. **Correct `U_out`:** collect paired base/instruct activations and build
   `U_out` from `ΔY = Y_instruct − Y_base` at the same inputs.
3. **Localization:** run the input-captured test for every layer/stream; the
   task vector may be concentrated somewhere even if not at L14.

## Reproduce

```sh
# probe (validated against transformers)
python llm/tools/model_hidden.py WORK --snap SNAP \
  --streams L14_N2,L14_GU --prompts llm/prompts/visits_128.json \
  --out acts.npz --rows 32

# visited vs global, held-out by prompt
python llm/tools/model_visits.py --acts acts.npz --a BASE --b INSTRUCT \
  --weight L14_WGU.f16 --in L14_N2 --out L14_GU --ks 64,256,512,727
```
