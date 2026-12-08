# Qwen2.5-1.5B: rank from a margin, fold, artifact

A real derived case: 16 last-token activations at layer 14 of
`Qwen/Qwen2.5-1.5B` (a 256-dim slice) and layer 14's `q_proj` weight slice. It
ties the three compiler pieces together.

## 1. Rank from the consumer's margin — a measurement

The seedless projection `R: d -> r` (`±1/√r`, from the Riemann-zero phases) is a
JL/feature map. For each `r`, `make_case.py` measures, on the real activations:

- the pairwise-distance distortion (mean / p99 / max),
- 1-NN preservation, and
- the consumer margin: the median relative gap between each point's nearest and
  second-nearest neighbour in the full space.

The chosen rank is the **smallest `r` whose mean distortion is within the
margin**. This is measurement, not a certificate, and the table keeps the tail
visible:

| r | mean | p99 | 1-NN | weight readout rel |
|---:|---:|---:|---:|---:|
| 16 | 0.218 | 0.611 | 0.31 | 2.82 |
| 32 | 0.170 | 0.558 | 0.62 | 1.93 |
| 64 | 0.134 | 0.372 | 0.69 | 1.49 |
| **128** | **0.124** | 0.372 | 0.75 | 1.20 |
| 256 | 0.097 | 0.336 | 0.81 | 0.90 |

Median NN margin: 0.128. `r=128` is chosen. The tail (p99) and 1-NN columns are
not within the margin: the sign projection preserves *distances on average*, not
exact nearest neighbours. A consumer that needs exact 1-NN must refuse this
projection, not lower the rank.

The last column is a different consumer: applying a **fixed** weight `W_full`
after a random projection has a large approximation error (`Rᵀ W_full` is only a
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
run (`2.7e-9`), and the measured residual is `1.6e-15`. The reduced listing is
`IN X AS F:1x256 / IN PC0_RW AS F:[256,64] / Y = MATMUL(X, PC0_RW)`.

## 3. Emitted artifact

`jotnar build --opt 2` writes the executable, the sidecar payload, and a manifest
whose inputs are the reduced set. `check_artifact.py` feeds the binary inputs in
manifest order and compares the C output with the interpreter: `max|Δ| ≈
2.6e-16` (f64 arithmetic; the two implementations agree up to the last bits).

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
- artifact: **tight agreement** with the interpreter (declared 1e-9 here;
  observed `2.6e-16`), not byte parity.

The table's `weight readout rel` column is the mean over the 16 captured
activations; the runner prints the same metric for the single case vector
(`rel=1.10` at `r=128`), which is why the two numbers differ.
