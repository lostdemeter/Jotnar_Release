# Store contract: the write frame is the invariant — Qwen2.5-1.5B, L14

Status: the exact store algebra holds; the write **frame** is the contract
between the two systems (base ↔ instruct); the linear **addressing** is not
faithful. Measurements, not certificates.

## The store

A store is `(key, value, gain)` entries plus a base (mean) and a null (the
unexplained write):

```
D ~ S(RES) = (RES - mu_x) K diag(G) V^T + mu_y
entry i = (key = U[:,i], value = V[:,i], gain = G[i])
```

Fit on train prompts by reduced-rank regression of the write on the state
(`W = argmin ||D - RES W||`, ridge; `W = U S V^T`). The base is the mean write;
the null is whatever the entries do not explain.

## Exact contract (zero-axis style)

Every layer L14–L19, `model_store.py`:

| check | result |
|---|---|
| entry-list apply == matrix form (parity) | **true** |
| empty store == base (mean write) | **true** |
| add then remove is bit-exact (recomputation) | **true** |
| remove-all == base | **true** |

The algebra is exact where it is algebraic, including remove-all returning the
base. This is the part that carries straight over from the zero-axis object.

## Faithfulness of the linear contract (held-out prompts)

L14, `RES` input, 101 train / 43 test prompts:

| r | test err | cos | null frac |
|---:|---:|---:|---:|
| 16 | 0.797 | 0.551 | 0.797 |
| 32 | 0.751 | 0.625 | 0.751 |
| 64 | 0.727 | 0.668 | 0.727 |
| 128 | 0.716 | 0.688 | 0.716 |
| 256 | 0.686 | 0.730 | 0.686 |

Using the actual MLP input `N2` instead of `RES` does not help (0.95 at r=16,
0.63 at r=384). The write is a nonlinear function of the state
(`SWIGLU`), so a **linear** state→write store is a coarse contract: it captures
roughly 30–50 % of the write, not the 70–90 % the unsupervised frame suggests.
The exact algebra is fine; the predictive map is not.

## The frame is the contract between two systems

Take the two checkpoints as two local systems and compare their write frames at
L14 (same prompts, all-token):

| r | base U captures instruct D | instruct U captures base D | random |
|---:|---:|---:|---:|
| 64 | 0.82 | 0.81 | 0.04 |
| 128 | 0.89 | 0.88 | 0.08 |
| 256 | 0.94 | 0.94 | 0.17 |

Top-1 write direction: `|cos| = 0.993`.

So the fine-tune changes the weights and the magnitudes, but the **write frame
is essentially preserved**. That is the invariant: the two systems share the
frame they write in, even though their weights differ. This is the "refined
Jotnar map" — the contract is the frame, not the weight and not the task
vector.

## Interpretation

- The stored object is the **write frame**, and it is shared between base and
  instruct (88–94 % at r=128–256) and across depth (24–53 % when a layer is held
  out; `CHAIN.md`).
- The **addressing** (which coefficient fires for a given state) is nonlinear
  and context-dependent; a linear store does not reproduce it. That is the
  gauge. The exact algebra is available; the faithful predictive form is not.
- This is consistent with the `ΔW` negative: `ΔW` is the weight change between
  the systems, not the shared frame. The frame is preserved; `ΔW` is not the
  frame.
- It also matches the prior `SHAPE_UNTANGLE` note: the ball is a gauge, the
  funnel is active. The frame is the funnel's coordinate system; the
  coefficients are the active part.

## Next

1. **Behavioral contract.** Replace the layer's write with (a) the frame
   projection and (b) the linear store prediction, then measure KL/top-1 on
   held-out prompts. If the frame alone preserves behavior, the frame is the
   contract; if not, the coefficients matter and the store must keep them.
   This is a graph edit (`MATMUL`/`ADD`), buildable without new lowerings.
2. **All-layer cross-checkpoint profile** (needs base activations at more
   layers) to see whether the frame is preserved uniformly with depth.
3. **Nonlinear store.** The MLP *is* the nonlinear map; either accept it (the
   store holds the frame, the MLP is the address) or fit a small nonlinear
   head and test whether it is more faithful at the same rank.

## Reproduce

```sh
# store contract + faithfulness (L14)
python llm/tools/model_store.py --acts acts_chain_14_19.npz --layer 14 \
  --ks 16,32,64,128,256

# cross-checkpoint frame overlap
python - <<'PY'
import numpy as np
b=np.load("acts_base_L14_rows.npz"); i=np.load("acts_chain_14_19.npz")
L=b["lengths"]; P=len(L)
rows=lambda a,n: np.concatenate([a[n][p,:max(1,L[p])] for p in range(P)],0).astype(float)
Db=rows(b,"L14_D"); Di=rows(i,"L14_D")
basis=lambda X,r: np.linalg.svd(X,full_matrices=False)[2][:r].T
cap=lambda X,U: np.linalg.norm(X@U)**2/np.linalg.norm(X)**2
for r in (64,128,256):
    print(r, cap(Di,basis(Db,r)), cap(Db,basis(Di,r)))
PY
```
