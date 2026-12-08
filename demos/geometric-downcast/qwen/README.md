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

| r | mean | p99 | 1-NN | fixed readout rel |
|---:|---:|---:|---:|---:|
| 64 | 0.127 | 0.366 | 0.69 | 1.59 |
| 128 | 0.067 | 0.230 | 0.81 | 0.78 |
| 160 | 0.052 | 0.152 | 1.00 | 0.61 |
| **176** | **0.041** | **0.107** | **1.00** | **0.52** |
| 192 | 0.038 | 0.105 | 0.88 | 0.47 |
| 256 | 0.000 | 0.000 | 1.00 | 0.00 |

Median NN margin: 0.128. `r=176` is the smallest rank that fits the **tail**
(p99 0.107 ≤ 0.128) with 1-NN preserved. The sign basis never fits the tail
(p99 0.336 even at `r=256`); at `r=256` the Hadamard is exact.

The orthogonal diagonal uses the **golden step** (see §1a), not a consecutive
key. A separate capture at the real `d=1536` (padded to 2048; not committed as a
case) gave `r=512` mean 0.048 / p99 0.120 ≤ margin 0.172 with 1-NN 1.00;
`r=1536` gives p99 0.037, and exactness needs `r=2048`. The padding is the cost
of orthogonality for non-power-of-two widths.

The last column is a different consumer: applying a **fixed** weight `W_full`
after a projection has a large approximation error (`Rᵀ W_full` is only a
heuristic readout). JL preserves distances, not an arbitrary linear map; a weight
consumer needs a `W` trained in the projected space (see §1b). The fold below is
a compiler transformation for a *given* `R, W`; it does not claim the rank
approximation.

## 1a. Key and zero selection (style as frame)

The zeros are a *selectable* family, not an exchangeable random source. With a
**consecutive** key, a zero whose `γ/(2π)` is near an integer is near-constant:
`γ₇₀ = 182.207` and `γ₁₂₄ = 276.452` have constant rows over `j=1..256`, and
four row pairs duplicate (`rank 251/256`). That is a rank-deficient basis.

The principled fix is the **golden step**: `φ⁻²` is Hurwitz-optimal, so the key
grid has the lowest finite-N discrepancy (Echion P1: chi² 0.3 vs 9.6 for the
raw zero; `GOLDEN_STEP` adopted). `--key golden` (the default) uses
`key(j) = {j/φ}·2²⁰`. It removes the resonance (chi² 8.5 vs 12.5 linear on
`d=256`) and improves the diagonal (`p99 0.107` vs `0.117`).

Zero selection is the next lever (`llm/tools/zero_select.py`, a deterministic
GA; `--fitness jl|weight`). On the sign basis at `r=176`:

| construction | mean | p99 | 1-NN | fixed readout |
|---|---:|---:|---:|---:|
| linear key, first zeros | 0.101 | 0.315 | 0.75 | 1.02 |
| golden key, first zeros | 0.070 | 0.204 | 0.75 | 0.86 |
| mix64 key, first zeros | 0.094 | 0.233 | 0.81 | 1.02 |
| golden key, selected zeros | 0.066 | 0.199 | 1.00 | 0.93 |
| **Hadamard + golden diagonal** | **0.041** | **0.107** | **1.00** | **0.52** |

`seedless_projection.py --check` refuses a rank-deficient basis and warns on
constant rows. The selected subset is reproducible:

```sh
python llm/tools/zero_select.py --x demos/geometric-downcast/qwen/case.X.npy \
  --r 176 --pool 512 --key golden --out demos/geometric-downcast/qwen/case.sign_zeros.json
```

## 1b. The readout is the frame

`llm/tools/readout_fit.py` compares the heuristic `Rᵀ W` with a ridge
least-squares readout fitted on a train split and evaluated held-out. On the
case: fixed 0.52 vs fitted CV **0.386** (Hadamard); the sign basis goes from
0.86–1.02 fixed to ≈0.39 fitted. The fitted readout is the declared frame; the
generic one is not. The weight spectrum is dense (top-176 = 76% energy), so
selection trades weight error against 1-NN (0.456→0.383 at r=176, 1-NN
1.00→0.88); it cannot beat the rank/energy bound.

## 2. Fold and gate

```sh
PYTHON=/path/to/python-with-mpmath sh demos/geometric-downcast/qwen/run.sh
```

`jotnar opt --opt 2 --precompose-bound <bound>` folds
`MATMUL(MATMUL(X,R),W)` to `MATMUL(X,R·W)`, prunes `R`/`W`, and writes the
extended payload. This is the acceptance lane: the bound is declared before the
run (`2.1e-9`), and the measured residual is `1.0e-15`. The reduced listing is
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
(`rel=0.62` at `r=176`), which is why the two numbers differ.
