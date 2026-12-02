# Symmetric pivoting: canonicalize every 3×3 that has a usable pivot

Status: 2026-12-02, post-freeze v1.4. The canonicalization step assumed the
leading minors `D1 = G11` and `D2 = G11G22 − G12²` were nonzero. Symmetric
pivoting removes that assumption by trying coordinate permutations until one
works.

## The rule

There are six coordinate permutations of a 3×3 matrix:

| code | permutation | parity sign |
|---:|---|---:|
| 0 | `(1,2,3)` | `+1` |
| 1 | `(1,3,2)` | `-1` |
| 2 | `(2,1,3)` | `-1` |
| 3 | `(2,3,1)` | `+1` |
| 4 | `(3,1,2)` | `+1` |
| 5 | `(3,2,1)` | `-1` |

For each permutation the program forms the reordered matrix `A` and checks
whether the two leading minors are nonzero:

```text
V_k = (D1_k ≠ 0) and (D2_k ≠ 0)
```

It selects the **first** valid permutation, reports its code, and runs the
same canonicalization as before in the pivot coordinates:

```text
D1 = A11
D2 = A11 A22 − A12²
D3 = det A
P  = [[1, -A12, P13], [0, D1, P23], [0, 0, P33]]
D' = diag(D1, D1 D2, D1² D2 D3)
```

The basis change returned to the original coordinates is the permutation
composed with `P`, so its determinant is

```text
det = sign(permutation) · D1² D2
```

The third column is mapped back to original coordinates before the image
`G · c3` is checked. The inertia, rank, and nullity are read from `D'` as
before.

## The two payloads

**Pivot case** — `G = [[0,1,0],[1,1,0],[0,0,1]]`:

```text
(1,2,3): D1 = 0                 invalid
(1,3,2): D1 = 0                 invalid
(2,1,3): D1 = 1, D2 = -1        selected, code 2

A = [[1,1,0],
     [1,0,0],
     [0,0,1]]

D' = diag(1, -1, 1)
det = (-1) · 1² · (-1) = 1
kernel image = [0, 0, -1]
inertia = (2,1,0)
```

The first two permutations fail because `G11 = 0`; the third succeeds by
moving the second coordinate into the leading position.

**Regression case** — `G = I`:

```text
(1,2,3): D1 = 1, D2 = 1         selected, code 0

D' = I
det = (+1) · 1² · 1 = 1
third-column image = [0, 0, 1]
inertia = (3,0,0)
```

This is the old canonicalization path, unchanged.

## Certificates

```text
canonicalize3-pivot             a7995372d9e186bfe3af9c51036e6f5665776bda810e6cfa4fe4801e0cdc87a0
canonicalize3-pivot-regression  163ddf5411c56e879b9712ef603f6cfc1df41594fc9272cb6aa863541bc85537
```

Nine claims each: `pivot`, `congruence`, `third_column`, `det`, `n_pos`,
`n_neg`, `n_zero`, `rank`, `nullity`. All 18 claims pass, each re-evaluated
from its artifact.

The `pivot` claim is the new gate: it asserts that the selected permutation
code equals the declared code. Without it, a wrong pivot order could still
produce some canonical form; with it, the selection itself is checked.

## The program

`symmetric-pivoting.asm` is the single program. The payload supplies the six
entries of `G`, the expected permutation code, the expected determinant, the
expected kernel image, and the expected inertia data. The listing computes:

- the six candidate leading-minor pairs,
- the validity flags and the first valid code,
- the reordered matrix `A` by nested `ISELECT`,
- `P`, `D'`, the composed determinant, the kernel column and its image,
- the congruence score and the inertia claims.

## What this adds

- The canonicalization now covers every 3×3 symmetric matrix that has **some**
  coordinate pair with nonvanishing leading minors, not just those with
  `G11 ≠ 0` and `D2 ≠ 0`.
- The pivot choice is a certified output, not a side condition.
- The regression payload confirms that the non-pivot path is unchanged.

## Boundary

- If every permutation has `D1 = 0` or `D2 = 0`, no pivot is found. That is
  the case where the matrix needs a 2×2 block pivot (for example a matrix
  whose only nonzero entry is off-diagonal in a way that no single coordinate
  leads). This is not implemented; the listing would fall through to code 5
  and the `pivot` claim would fail against any other expected code.
- The selected permutation is the **first** valid one in the fixed order
  above. It is canonical with respect to that order, not invariant under
  relabeling.
- The diagonal remains the integer-scaled Sylvester form, not the unit `±1`
  form.
- The kernel is still one column; `n0 > 1` needs a kernel basis.
- Integer lane only; `IMAX` remains unclassified in the registry, though the
  emission parity gate covers it.

## Next

1. The 2×2 block-pivot case, so every 3×3 symmetric matrix has a path.
2. A general kernel basis for `n0 > 1`.
3. Lift the 3×3 algorithm to `r` strands.
4. Then the model bridge.
