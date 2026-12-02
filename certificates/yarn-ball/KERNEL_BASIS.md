# Exact 3×3 kernel basis

Status: 2026-12-02, post-freeze v1.6. This is the component that closes the
nullity-2 gap. The canonicalization's third column is a kernel **line**; this
listing produces a kernel **basis** for every rank of a symmetric 3×3 integer
matrix, with no division.

## Rank from minors

For a symmetric 3×3 integer `G`, compute the determinant and the six
independent 2×2 minors:

```text
M12   = G11 G22 − G12²          M13   = G11 G33 − G13²
M23   = G22 G33 − G23²
M1213 = G11 G23 − G12 G13       M1223 = G12 G23 − G13 G22
M1323 = G12 G33 − G13 G23
```

Then

```text
rank 3  iff det G ≠ 0
rank 2  iff det G = 0 and some 2×2 minor ≠ 0
rank 1  iff all 2×2 minors = 0 and G ≠ 0
rank 0  iff G = 0
nullity = 3 − rank
```

This is exact integer arithmetic. No division, no float.

## The basis by rank

```text
rank 0   v1 = e1, v2 = e2, v3 = e3
rank 1   choose a nonzero row r = (a,b,c); then
             if a ≠ 0:  v1 = (−b, a, 0),  v2 = (−c, 0, a)
             if b ≠ 0:  v1 = (1, 0, 0),   v2 = (0, −c, b)
             else:      v1 = (1, 0, 0),   v2 = (0, 1, 0)
rank 2   v1 = the first nonzero of r2×r3, r3×r1, r1×r2;  v2 = v3 = 0
rank 3   v1 = v2 = v3 = 0
```

The rank-2 cross product of two rows is orthogonal to the row space. For a
symmetric matrix the row space is the column space, so it is in the kernel.
The rank-1 vectors are orthogonal to a nonzero row, hence to the whole row
space.

## The gates

The listing computes three annihilation scores and one conditional
independence score:

```text
KERNi = |G·vi|_1                       i = 1,2,3
INDEP = 0                      if nullity = 0
      = (|v1|_1 = 0)           if nullity = 1
      = (|v1×v2|_1 = 0)        if nullity = 2
      = (det(v1,v2,v3) = 0)    if nullity = 3
```

The `IEQ` inside `INDEP` is 1 when the vector is zero (bad) and 0 when it is
nonzero (good), so `assert_zero` on `INDEP` is the right gate. Together:

- `rank` and `nullity` pin the dimension;
- `annihilate_i` puts each vector in the kernel;
- `independence` says the nonzero vectors are independent.

That is a spanning set of the kernel: dimension matches, every vector is in
it, and they are independent.

## The six payloads

| run | `G` | rank | nullity | basis | inertia |
|---|---|---:|---:|---|---|
| `kernel-basis-nullity0` | `diag(1,−1,1)` | 3 | 0 | empty | `(2,1,0)` |
| `kernel-basis-nullity1-pivot` | `[[20,40,0],[40,80,0],[0,0,1]]` | 2 | 1 | `(80,−40,0) ∝ (2,−1,0)` | — |
| `kernel-basis-nullity1-cross` | `[[0,1,0],[1,0,0],[0,0,0]]` | 2 | 1 | `(0,0,−1)` | — |
| `kernel-basis-nullity2-ballroot` | `[[20,40,0],[40,80,0],[0,0,0]]` | 1 | 2 | `(−40,20,0), (0,0,20)` | — |
| `kernel-basis-nullity2-ones` | `ones(3,3)` | 1 | 2 | `(−1,1,0), (−1,0,1)` | — |
| `kernel-basis-nullity3-zero` | `0` | 0 | 3 | `e1, e2, e3` | — |

The nullity-2 `ball-root` row is the one the symmetric-pivoting listing could
not produce. Its first basis vector is parallel to the two-strand null line
`(2,−1)`; the second is the independent direction the raw embedding left
uncovered. This matches the `identify::kernel` expectation and extends it from
nullity 1 to nullity 2.

## Certificates

```text
kernel-basis-nullity0          754ecd195b6a8188b72e7403f0c92d80a6c96fef2d265ed7d72987cdf04c80f7
kernel-basis-nullity1-pivot    d77e2683b9827fdbc7f98f24319215b04d87ad05068bb445c14dd394ed4b888a
kernel-basis-nullity1-cross    6d09cdd9d40581e59af3111818749e0e0ae8252e25995b70a335076f41273978
kernel-basis-nullity2-ballroot 792390a9d5a68c37a4fa02e7182aa3e6a1dc45a2b43ca70f1098dfba653536a1
kernel-basis-nullity2-ones     289aebd78c658eea6e121fdbaa67fde2c02dd42c0824d80d80f8c6c9cd5fea48
kernel-basis-nullity3-zero     390c66e38252a5e0bd107682a44d21e797344cd2d4198343e04230384d340f8f
```

Six claims each: `rank`, `nullity`, `annihilate_1`, `annihilate_2`,
`annihilate_3`, `independence`. All 36 pass and re-evaluate from the
artifacts.

## Relationship to the canonicalization

The canonicalization answers "what is the isometry class?" — the diagonal
`D'` and the inertia. The kernel basis answers "what is the fiber?" — the
directions the map loses. They are dual:

```text
canonicalization   value-space representative P, invariant D'
kernel basis       parameter/value-space null directions
```

The third column of the canonicalization is the nullity-1 case of this
listing. For nullity 2 and 3, the third column alone is insufficient; this
listing supplies the missing vectors.

## Boundary

- Symmetric 3×3 integer matrices only. A general `r` needs the same case
  split at each rank.
- The basis is exact over the integers/rationals; it is not normalized,
  reduced, or made unimodular.
- The independence gate checks the dimension, not a particular canonical
  basis: any nonzero scaling of the vectors is allowed.
- The `identify::kernel` in `whisper_reverse` is the numerical/static dual,
  computed from a finite-difference Jacobian. This listing is the exact
  algebraic version for 3×3. They agree on the `ball-root` line.
- `IMAX` remains unclassified in the registry; the emission-parity gate
  covers it.

## Next

1. Compose this basis with the canonicalization (`certify_chain`) so one
   certificate carries both the isometry class and the fiber.
2. Lift the rank case split to `r` strands.
3. Use the basis as the `Kernel` field in the cross-system receipt.
