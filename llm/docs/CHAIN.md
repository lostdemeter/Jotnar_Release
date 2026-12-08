# Chain contract: the shared write frame — Qwen2.5-1.5B-Instruct, L14–L19

Status: first positive geometric result in this line. The residual **state** is
a gauge; the layer **write** is a small, low-dimensional frame that is shared
across prompts and partially across depth. This is a measurement, not a
certificate.

## Setting

Each layer interface is two systems with a contract:

```
input system   OUT_L      the residual state at layer L
output system  D_L        the layer's write (OUT_L = OUT_{L-1} + O_L + D_L)
contract       S_L        OUT_{L+1} ~ OUT_L S_L   (row convention)
```

144 prompts, first 32 rows each, masked to true length (1066 token rows; 101
train / 43 test prompts). Activations served by `model_hidden` (`L*_OUT`,
`L*_D`), validated against transformers at cosine 0.9999997.

## What was measured

### 1. The state is a gauge (contract on the state frame fails)

The write is tiny relative to the state:

```
||D_L|| / ||OUT_L|| = 0.38 % .. 0.68 %   (L14 .. L19)
```

A transport `S_L` fit on the top-r state frame does **not** beat the identity
on held-out prompts (`model_chain --mode chain`):

| r | S/id (L14→L19) | note |
|---:|---|---|
| 256 | 0.90 – 1.15 | ≈ identity; folds ~30/256 directions within 0.02 of 1 |
| 512 | 3.5 – 5.0 | overfits the 0.4 % write |

So the write is not a stable linear function of the top residual state. The
state frame is a gauge; the residual carries ~99.6 % of the norm and changes
almost not at all from layer to layer.

### 2. The write has its own frame (not the state frame)

Build U from the **write** `D` vs from the **state** `OUT`, then measure held-out
write capture at r=128:

| source of U | L14 | L15 | L16 | L17 | L18 | L19 |
|---|---:|---:|---:|---:|---:|---:|
| from `OUT` (state) | 0.37 | 0.51 | 0.41 | 0.38 | 0.37 | 0.53 |
| from `D` (write) | **0.67** | **0.74** | **0.70** | **0.72** | **0.72** | **0.80** |

The write lives in directions the state frame does not contain. That is why
the state transport failed: it was reading the wrong frame.

### 3. The write frame is shared across the chain

A **common** frame from the union of train-prompt writes, evaluated on
**held-out** prompts (`model_chain --mode write`):

| rank r | L14 | L15 | L16 | L17 | L18 | L19 | random |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.56 | 0.66 | 0.60 | 0.59 | 0.59 | 0.72 | 0.04 |
| 128 | 0.67 | 0.74 | 0.70 | 0.72 | 0.72 | 0.80 | 0.08 |
| 256 | 0.79 | 0.83 | 0.81 | 0.82 | 0.81 | 0.86 | 0.17 |

In-sample and held-out agree (r=128, L14: 0.68 train vs 0.67 test), so this is
**not** memorisation of the fitting prompts. At r=128 the frame is 8–10× a
random subspace of the same size.

**Depth generalisation** (build the frame from the *other* layers, test the
held-out layer and held-out prompts, r=128): L14 0.38, L15 0.53, L16 0.39,
L17 0.31, L18 0.24, L19 0.34 (random 0.08). A **shared core plus layer-specific
drift** — the frame is carried along the chain and slowly re-chosen.

Effective rank of each write: `k99` 322–364, `k999` 551–574 of 1536. "Rank is
the cost" still holds: ~128–256 directions buy 67–86 %, ~550 buy 99.9 %.

## Interpretation

- The stored object is the **write frame**, not the state and not the
  displacement `ΔW`. This is the `(input system, output system, invariant)`
  chain: the state is the gauge, the write is the navigation, the shared frame
  is the invariant.
- It also reconciles the prior `SHAPE_UNTANGLE` note: the ball is a gauge, the
  funnel is active. The funnel (the write) is where the low-dimensional,
  shared structure is; the residual ball is nearly the identity.
- The `ΔW` failure is consistent: `ΔW` is the update between two models, not
  the shared write frame.

## Falsifiers, as stated before the run

- **Contract on the state frame:** failed — `S_L` does not beat the identity
  on held-out prompts.
- **Shared write frame:** passed prompt hold-out (8–10× random) and partial
  depth hold-out (3–6× random).
- **State frame explains the write:** falsified — 37–53 % vs 67–80 % when the
  frame is built from the write itself.

## Caveats

- One model (Qwen2.5-1.5B-Instruct), six layers, templated prompts; all-token
  rows are dominated by frequent tokens.
- The frame is an SVD of activations — a data-dependent choice, not canonical.
- These are measured subspace overlaps, not certified claims.

## Next

1. **Turn the frame into a store.** Key = input residual direction (address),
   value = write-frame direction, gain = dose; test retrieve-own, hold on
   out-of-domain prompts, and exact remove-all (the MVYB contract).
2. **Section algebra at the interface.** Decompose the write against the state
   frame in a declared Gram metric: `R = D − ⟨D,U⟩_G/⟨U,U⟩_G · U`, gated by
   `⟨R,G,U⟩ = 0` and `D·UU = R + U·DU` (the `yarn-link-section` identities).
3. **All-layer profile (L0–L27)** and the 7B model if disk allows.

## Reproduce

```sh
python llm/tools/model_hidden.py WORK --snap SNAP \
  --streams $(for l in 14 15 16 17 18 19; do printf "L${l}_OUT,L${l}_D,"; done | sed 's/,$//') \
  --prompts llm/prompts/visits_128.json --out acts_chain.npz --rows 32

python llm/tools/model_chain.py --acts acts_chain.npz --mode chain \
  --layers 14,15,16,17,18,19 --rank 256
python llm/tools/model_chain.py --acts acts_chain.npz --mode write \
  --layers 14,15,16,17,18,19 --rank 128
```
