# Qwen2.5-1.5B: rank from a margin, fold, artifact

A real derived case: 16 last-token activations at layer 14 of
`Qwen/Qwen2.5-1.5B` (a 256-dim slice) and layer 14's `q_proj` weight slice. It
ties the three compiler pieces together.

## 1. Rank from the consumer's margin — a measurement

The projection is now the **orthogonal seedless basis** (`--basis hadamard`):
a deterministic `±1` diagonal from one Riemann-zero phase and the normalized
Hadamard of the next power of two,

```text
D_j = ±1 from γ₁ phases          H = normalized Hadamard (n2 = next pow2 ≥ d)
R   = √(n2/r) · (H D)[:r, :d]
```

`H D` has orthonormal rows, so at `r = n2` the map is an exact isometry. The
older sign basis (`±1/√r`) is not orthogonal and keeps a ≈`1/√d` floor: at
`r = d` it still distorts distances by ~9.7 % (1-NN 0.81 on this activation set).

For each `r`, `make_case.py` measures, on the real activations:

- the pairwise-distance distortion (mean / p99 / max),
- 1-NN preservation, and
- the consumer margin: the median relative gap between each point's nearest and
  second-nearest neighbour in the full space.

The chosen rank is the **smallest `r` whose p99 distortion is within the margin
and whose 1-NN is preserved**. This is measurement, not a certificate:

| r | mean | p99 | 1-NN | weight readout rel |
|---:|---:|---:|---:|---:|
| 64 | 0.132 | 0.389 | 0.75 | 1.49 |
| 128 | 0.051 | 0.153 | 0.88 | 0.77 |
| 160 | 0.047 | 0.148 | 0.88 | 0.66 |
| **176** | **0.041** | **0.117** | **1.00** | **0.57** |
| 192 | 0.031 | 0.083 | 1.00 | 0.49 |
| 256 | 0.000 | 0.000 | 1.00 | 0.00 |

Median NN margin: 0.128. `r=176` is the smallest rank that fits the **tail**
(p99 0.117 ≤ 0.128) with 1-NN preserved. The sign basis never fits the tail
(p99 0.336 even at `r=256`); at `r=256` the Hadamard is exact.

A separate capture at the real `d=1536` (padded to 2048; not committed as a case)
gave `r=512` mean 0.048 / p99 0.120 ≤ margin 0.172 with 1-NN 1.00; `r=1536`
gives p99 0.037, and exactness needs `r=2048`. The padding is the cost of
orthogonality for non-power-of-two widths.

The last column is a different consumer: applying a **fixed** weight `W_full`
after a projection has a large approximation error (`Rᵀ W_full` is only a
heuristic readout). JL preserves distances, not an arbitrary linear map; a weight
consumer needs a `W` trained in the projected space. The fold below is a compiler
transformation for a *given* `R, W`; it does not claim the rank approximation.

## 2. Fold and gate

```sh
PYTHON=/path/to/python-with-mpmath sh demos/geometric-downcast/qwen/run.sh
```

`jotnar opt --opt 2 --precompose-bound <bound>` folds
`MATMUL(MATMUL(X,R),W)` to `MATMUL(X,R·W)`, prunes `R`/`W`, and writes the
extended payload. This is the acceptance lane: the bound is declared before the
run (`2.0e-9`), and the measured residual is `1.8e-15`. The reduced listing is
`IN X AS F:1x256 / IN PC0_RW AS F:[256,64] / Y = MATMUL(X, PC0_RW)`.

## 3. Emitted artifact

`jotnar build --opt 2` writes the executable, the sidecar payload, and a manifest
whose inputs are the reduced set. `check_artifact.py` feeds the binary inputs in
manifest order and compares the C output with the interpreter: the checker gates
at `1e-9`, and this run is exactly `0.0e+00` (same f64 arithmetic).

## Regenerate

```sh
python demos/geometric-downcast/qwen/make_case.py          # loads the model (GPU)
python demos/geometric-downcast/qwen/make_case.py --from-cache  # payload only
```

The first form recaptures `case.X.npy` / `case.W.npy` and rewrites
`case.reference.json`; the second only rebuilds the payload at the recorded rank
(needs `mpmath`, not the model). The committed case is a **slice** of layer 14,
not the full 28-layer listing: the model graph has no projection→weight chain to
fold, so this is the smallest real instance of the pipeline.

## Lanes

- rank choice: **measurement** (real activations, margin criterion; tail shown).
- fold: **acceptance** (declared bound, measured residual).
- artifact: agreement with a declared `1e-9` gate (observed `0.0e+00`).

The table's `weight readout rel` column is the mean over the 16 captured
activations; the runner prints the same metric for the single case vector
(`rel=0.46` at `r=176`), which is why the two numbers differ.
