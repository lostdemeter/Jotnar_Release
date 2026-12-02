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

### Indefinite: `ball-null-cone`

```text
R_a = [1, 0, 0]
R_b = [0, 1, 0]
g   = [1, -1, 1]

A = 1,  B = 0,  C = -1
D = 1·(-1) − 0² = -1

Q(α, β) = α² − β²
null lines: α = β and α = −β
```

The null edits are nonzero and lightlike:

```text
(α, β) = (1, 1)   ->  E = [1, 1, 0],  Q = 0
(α, β) = (1, -1)  ->  E = [1, -1, 0], Q = 0
```

Here the root is a **norm cancellation**, not an edit cancellation. The
edit is not zero; its length is zero. The discriminant is negative, and
the null set is a cone with two real lines.

## The full quadratic classification

| signature | `D` | null set | edit on the null | certificate |
|---|---:|---|---|---|
| positive definite | `> 0` | only `(0,0)` | none | `ball-no-root` (`D=500`) |
| degenerate | `0` | one line | `E = 0` | `ball-root` |
| indefinite | `< 0` | two lines | `E ≠ 0`, lightlike | `ball-null-cone` (`D=-1`) |

This is the full real quadratic story:

```text
D > 0   no real null (complex pair)
D = 0   one double null (tangency)
D < 0   two real nulls (hyperbolic cone)
```

The positive-definite case is the coordinate system; the degenerate case
is the gauge line; the indefinite case is the light cone. The root is the
null set, and its type is read off the discriminant.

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

## Roots as verification and encoding

The ball is a linear map

```text
T: (α, β) ↦ E = α R_a + β R_b
```

- `ker T` is the root set: the dose pairs that produce the same edit.
- `im T` is the output system: the edits that can be reached.
- A shared invariant is a functional on the quotient `V / ker T`; the
  encoding is the induced injection `V / ker T → im T`.
- The discriminant `D = det G` is the validity check: `D ≠ 0` means the
  map is injective (the doses are a unique coordinate); `D = 0` means the
  kernel is nontrivial (a gauge line); `D < 0` means the form is
  indefinite (two lightlike channels).

So a root between two objects is a **witness of the kernel**: it says
which inputs are indistinguishable from the output's point of view. If
two systems share an invariant, you align them by finding the kernel of
the difference map; the root is the point of reference. Verification can
then be done on the quotient, not on the whole space: to check that two
dose pairs are the same edit, check that their difference lies in the
kernel; to choose a representative, fix a gauge.

The local version is the jet: linearise the map at a point; the kernel of
the linearisation is the tangent gauge, and the discriminant of that
linearisation is the degeneracy. That is the "refined jot" reading: the
root is the kernel of the derivative, and the discriminant tells you
whether the derivative is invertible.

This is a structural/linear-algebraic statement. For a nonlinear map it
holds locally through the jet; it is not a claim that every system
encoding is linear.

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
