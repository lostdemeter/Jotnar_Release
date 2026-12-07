# The 2×2 block pivot, and why it is not the whole gap

Status: 2026-12-02, post-freeze v1.5. This note records two things: the
zero-diagonal 2×2 block pivot that is now certified, and a counterexample
showing that a 2×2 block pivot **alone** does not close every 3×3 matrix.

## The counterexample

Let

```text
G = [[1, 1, 1],
     [1, 1,-1],
     [1,-1, 1]]
```

All three diagonal entries are nonzero, and all three principal 2×2 minors
vanish:

```text
1·1 − 1² = 0
1·1 − 1² = 0
1·1 − (−1)² = 0
```

So no coordinate permutation gives `D1 ≠ 0` and `D2 ≠ 0`, and no principal
2×2 block is invertible. But `det G = −4`, so the matrix is invertible. Its
inertia is `(2,1,0)`.

The reason a 2×2 block pivot does not help is that the Schur complement is
what must be invertible, not the leading principal minor. Pivot on `G11 = 1`
and the Schur complement is

```text
[[0, -2],
 [-2, 0]]
```

which is invertible but has zero diagonal. That is a *second-stage* 2×2
block pivot, not a first-stage principal block.

So the corrected case tree for a symmetric 3×3 `G` is:

```text
1. some permutation has D1 ≠ 0 and D2 ≠ 0
      -> the existing canonicalization

2. all diagonal entries zero
   2a. G = 0
          -> D' = 0
   2b. some off-diagonal a ≠ 0
          -> the zero-diagonal block pivot in this note

3. some diagonal entry nonzero, no valid 1×1 pivot
   3a. det G = 0
          -> rank 1; the existing formula with D2 = 0 gives
             D' = diag(D1, 0, 0) and the correct inertia
   3b. det G ≠ 0 and all principal 2×2 minors vanish
          -> the Schur complement after a 1×1 pivot is a zero-diagonal
             invertible 2×2 block; an explicit adjugate formula exists
   3c. det G ≠ 0 and a nonzero principal 2×2 minor has zero diagonals
          -> after a permutation the matrix is block diagonal, one
             nonzero diagonal plus a zero-diagonal 2×2 block
```

The certified step below is case 2b. The other branches are named so the
next runs have a target.

## Case 2b: the zero-diagonal block pivot

Assume

```text
G = [[0, a, b],
     [a, 0, c],
     [b, c, 0]]        a ≠ 0
```

The leading 2×2 block `[[0,a],[a,0]]` is invertible. The listing forms the
integer matrix

```text
M = [[ a,  a, -c],
     [ a, -a, -b],
     [ 0,  0,  a]]
```

and verifies exactly

```text
Mᵀ G M = D' = diag(2a³, −2a³, −2abc)
det M  = −2a³
```

The third column of `M` is `[-c, -b, a]ᵀ`. When `abc = 0` the third entry of
`D'` is zero and this column is a kernel direction; when `abc ≠ 0` it is
just the third basis column and its image is nonzero.

The formula is the two-stage construction made explicit:

```text
1×1-free block pivot on [[0,a],[a,0]]
   -> diag([[0,a],[a,0]], −2bc/a)
diagonalize the block with [[1,1],[1,-1]]
   -> diag(2a³, −2a³, −2abc)
```

The listing also checks its own assumptions: `G11 = G22 = G33 = 0` (claim
`zero_diagonal`) and `a ≠ 0` (claim `a_nonzero`).

## The three payloads

| run | `G` | `(a,b,c)` | `D'` | `det M` | inertia | third column |
|---|---|---|---:|---:|---|---|
| `block-pivot-zero-diag-1` | `[[0,1,1],[1,0,2],[1,2,0]]` | `(1,1,2)` | `diag(2,−2,−4)` | −2 | `(1,2,0)` | `[-2,-1,1]`, image `[0,0,-4]` |
| `block-pivot-zero-diag-2` | `[[0,1,1],[1,0,0],[1,0,0]]` | `(1,1,0)` | `diag(2,−2,0)` | −2 | `(1,1,1)` | `[0,-1,1]`, kernel |
| `block-pivot-zero-diag-3` | `[[0,1,1],[1,0,-2],[1,-2,0]]` | `(1,1,−2)` | `diag(2,−2,4)` | −2 | `(2,1,0)` | `[2,-1,1]`, image `[0,0,4]` |

## Certificates

```text
block-pivot-zero-diag-1  276a5341ec03a9044c6e1d55e7de75046b324b04217c55c6f254b72e3e51b0d2
block-pivot-zero-diag-2  1b89c9fc76ce6786ce79ecebf02eb63a140f6ed8f4573788ded59f523e87167a
block-pivot-zero-diag-3  91ac6d843826e92b22b69f73bc431c2ab4dcacc0fdd8ee2ca2eaa471e51298e1
```

Ten claims each: `zero_diagonal`, `a_nonzero`, `congruence`, `det`,
`third_column`, `n_pos`, `n_neg`, `n_zero`, `rank`, `nullity`. All 30
claims pass and re-evaluate from the artifacts.

The first two claims are the interesting ones for this step: they turn the
case assumption into a gate. A payload with a nonzero diagonal, or with
`a = 0`, fails before the congruence is even considered.

## The remaining branches

Case 3a (rank 1) can reuse the existing `P` formula with `D2 = 0`; the
formula still gives `Pᵀ G P = diag(D1, 0, 0)` because the second column
maps into the kernel. What it does **not** give is a kernel basis: the third
column is zero, and the nullity is 2. So a rank-1 certificate should claim
`congruence`, `det`, and the inertia, but must not claim that the third
column is the kernel.

Case 3b has the explicit form, with `g = G11`, `x = G12`, `y = G13`, and
`q = −xy/g`:

```text
P' = [[2, y−x, −(x+y)],
      [0,   g,     g],
      [0,  −g,     g]]
D' = diag(4g, 4gxy, −4gxy)
det P' = 4g²
```

Case 3c is block diagonal after a permutation, so it composes the 2×2 block
formula with a diagonal `1×1`.

## Boundary

- This listing is case 2b only. It assumes the nonzero off-diagonal is at
  `(1,2)`; a general matrix needs a coordinate permutation first.
- `D' = diag(2a³, −2a³, −2abc)` is the integer-scaled block form, not the
  unit `±1` form.
- The third column is a kernel direction only when `abc = 0`.
- Cases 3a, 3b, and 3c are not covered by this certificate.
- Integer lane only; `IMAX` remains unclassified in the registry, though the
  emission-parity gate covers it.
