# A root is a cancellation — and a gauge freedom

Status: 2026-12-02. The two-strand ball.

## The ball

Two strands `R_a`, `R_b` in one frame `g`, with doses `(α, β)`:

```text
E(α, β) = α R_a + β R_b

A = <R_a, R_a>      B = <R_a, R_b>      C = <R_b, R_b>
G = [[A, B], [B, C]]

Q(α, β) = <E, E> = A α² + 2 B α β + C β²
D = det G = A C − B²
```

`D` is the discriminant of the two-strand quadratic form.

## The root

A nontrivial cancellation `E = 0` exists exactly when `D = 0`
(the strands are linearly dependent). Then the kernel of `G` is a line:

```text
G (δα, δβ)ᵀ = 0
```

and for any `(α, β)`, the pair `(α + δα, β + δβ)` produces the **same**
`E`. The root is not only a point; it is the null line of dose pairs.
The map from doses to edits loses injectivity.

## The two cases

### Collinear: `ball-root`

```text
R_a = [4, -1, 0]
R_b = 2 R_a = [8, -2, 0]

A = 20,  B = 40,  C = 80
D = 20·80 − 40² = 0

E = 2 R_a − R_b = [0, 0, 0]
```

The null line is `t (2, -1)`. The same edit `E = 0` is produced by
`(2, -1)`, `(4, -2)`, `(2 + 2t, -1 - t)`, ... — different dose pairs,
same change. The representation has a gauge freedom.

### Non-collinear: `ball-no-root`

```text
R_a = [4, -1, 0]
R_b = [4, -1, 5]

A = 20,  B = 20,  C = 45
D = 20·45 − 20² = 500

E = R_a − R_b = [0, 0, -5]
```

The only null is `(0, 0)`; `G` is invertible and the dose representation
is unique. The same construction does not cancel.

## What it means

- The edit `E` is the invariant; the dose pair `(α, β)` is a
  representative.
- When `D = 0`, the representation has a gauge freedom: the null line.
- The discriminant is the boundary between unique and non-unique
  representations.
- This is the ball-model version of the quadratic formula: `D` is the
  discriminant; `D = 0` is the double-root/tangency boundary; the root is
  the kernel.
- "Two different shapes, same change" is the gauge orbit: different dose
  pairs, same `E`.

## The type lesson

The type should carry the **edit** (the equivalence class), not the raw
doses, or it should carry the gauge (the null line) explicitly. Comparing
dose pairs across a `D = 0` point is comparing representatives, not
invariants.

## Limits

- The metric is positive definite, so `D ≥ 0`.
- The indefinite case `D < 0` would give a null cone — two real null
  lines — and a different gauge structure. Not covered here.
- The three-strand case uses the `3 × 3` Gram determinant; the null is a
  line or a plane depending on the rank. Not covered here.

## Artifacts

```text
ball-root/certificate.json        D = 0, null line, E = 0
ball-no-root/certificate.json     D = 500, unique doses, E = [0,0,-5]
root-cancellation.asm             the shared program
ball-root/payload.json            the collinear payload
ball-no-root/payload.json         the non-collinear payload
```

Both certificates use the same listing and declaration; only the payload
changes the shape.
