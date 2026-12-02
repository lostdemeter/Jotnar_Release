# Canonicalization: compute P and D from G

Status: 2026-12-02, post-freeze v1.3. The step past the canonical-form
verifier: the payload supplies only the Gram matrix; the program computes
the basis change and the diagonal form.

## The algorithm

Given the six independent entries of a symmetric `G`:

```text
D1 = G11
D2 = G11 G22 − G12²
D3 = det G

Q  = G23 D1 − G12 G13
P13 = G12 Q − G13 D2
P23 = −Q D1
P33 = D1 D2
```

The computed basis change is upper triangular:

```text
P = [[1,   -G12,  P13],
     [0,    D1,   P23],
     [0,    0,    P33]]
```

and the computed diagonal is

```text
D' = diag(D1, D1 D2, D1² D2 D3)
```

with

```text
det P = D1² D2
```

The program verifies, exactly:

```text
Pᵀ G P = D'          via the sum of absolute entrywise differences
G · P[:,3]           the third-column image
det P = fixed value  the basis change is invertible
inertia(D')          the type of the form
```

The program is `canonicalization.asm`. The payload supplies `G11..G33`
and the expected checks; `P` and `D'` are computed.

## The four payloads

| payload | `G` | `D'` | `det P` | inertia | kernel |
|---|---|---|---:|---|
| positive | `I` | `I` | 1 | `(3,0,0)` | none |
| mixed | `diag(1,1,-1)` | `diag(1,1,-1)` | 1 | `(2,1,0)` | none |
| mixed2 | `diag(1,-1,-1)` | `diag(1,-1,-1)` | -1 | `(1,2,0)` | none |
| degenerate | `[[1,0,1],[0,1,1],[1,1,2]]` | `diag(1,1,0)` | 1 | `(2,0,1)` | `[-1,-1,1]` |

For the degenerate case the computed `P` is

```text
P = [[1, 0, -1],
     [0, 1, -1],
     [0, 0,  1]]
```

and the third column `[-1,-1,1]` is the kernel direction.

## Certificates

```text
canonicalize3-positive     28122c63e823613a0e9883a3b2de2962b0ae47d4f9f1b00507d273fbbb1a7f3d
canonicalize3-mixed        f461f9ce672454cfe06d0beb14dffc040cf2858ba07bb70cd2d76a071794af17
canonicalize3-mixed2       f965c43515826e1ed0381cc9daf7c2b70025c840635492ec85587f2566873f05
canonicalize3-degenerate   b899e3b582399ca8da3959c9b17d98c6a2ddb489d2cc6063f4d67edf4d5c5eb2
```

Each has eight claims: `congruence`, `third_column`, `det`, `n_pos`,
`n_neg`, `n_zero`, `rank`, `nullity`. All 32 claims pass, each
re-evaluated from its artifact.

## What this adds

- `P` and `D'` are **computed** from `G`, not supplied. The payload only
  carries the six entries of the Gram matrix and the expected checks.
- The congruence is verified entrywise by a sum-of-absolute-differences
  gate, so the certificate fails if any entry is wrong; it cannot cancel.
- The kernel is the third column when `Dp3 = 0`.
- The minimal ball is the computed diagonal `D'`; the original is
  congruent to it.

That is the canonicalization step: the canonical form and the basis
change are outputs, not inputs.

## Boundary

- The algorithm assumes `D1 ≠ 0` and `D2 ≠ 0`. A matrix with a vanishing
  leading minor needs a different pivot order; that is the next step.
- The computed diagonal is the **integer-scaled** Sylvester form
  `diag(D1, D1D2, D1²D2D3)`, not the unit `±1` form. The inertia is the
  exact invariant; the unit form is a real normalization.
- The kernel is one column; a general `n0 > 1` would need a kernel basis.
- The payloads are 3×3 integer matrices. General `r` and general metrics
  are not covered.
- `IMAX` is unclassified in the registry; exactness comes from the
  integer lane and parity.

## Next

1. Symmetric pivoting for `D1 = 0` or `D2 = 0`, so the canonicalization
   covers every 3×3 symmetric matrix.
2. A general kernel basis for `n0 > 1`.
3. Lift the 3×3 algorithm to `r` strands.
4. Then the model bridge.
