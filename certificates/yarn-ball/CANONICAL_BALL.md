# The canonical / minimal ball

Status: 2026-12-02, post-freeze v1.2. Move 2: quotient by the kernel,
choose a basis, prove the isometry class.

## The construction

Given a symmetric Gram matrix `G` and an explicit basis change `P`:

```text
Pᵀ G P = D_CANON
```

where `D_CANON` is diagonal with entries in `{+1, -1, 0}`. That is the
Sylvester normal form. The number of `+1`, `-1`, and `0` diagonal entries
is the inertia `(n+, n−, n0)`; by Sylvester's law it is the complete
invariant of the form.

The columns of `P` are the canonical basis vectors in the original dose
coordinates. A column mapped to zero by `G` is a **kernel vector**: it is
the gauge direction. The minimal ball is the diagonal part; the kernel is
the quotient direction.

The program is `canonical-ball.asm`. It checks:

```text
Pᵀ G P = D_CANON          the congruence
G · P[:,3] = KCOL_EXPECT  the third basis column (zero for the kernel)
det P = expected          the basis change is invertible
inertia(D_CANON) = expected
```

## The four payloads

| payload | `G` | `P` | `D_CANON` | `det P` | inertia | kernel |
|---|---|---|---|---|---:|---|
| positive | `I` | `I` | `I` | 1 | `(3,0,0)` | none |
| mixed | `diag(1,1,-1)` | `I` | `diag(1,1,-1)` | 1 | `(2,1,0)` | none |
| mixed2 | `diag(1,-1,-1)` | `I` | `diag(1,-1,-1)` | 1 | `(1,2,0)` | none |
| degenerate | `[[1,0,1],[0,1,1],[1,1,2]]` | `[[1,0,1],[0,1,1],[0,0,-1]]` | `diag(1,1,0)` | -1 | `(2,0,1)` | `[1,1,-1]` |

The degenerate case is the concrete quotient:

```text
R1 = e1, R2 = e2, R3 = e1 + e2
G = [[1,0,1],[0,1,1],[1,1,2]]
kernel: 1·R1 + 1·R2 − 1·R3 = 0
P columns: R1, R2, kernel
D_CANON = diag(1,1,0)
```

The original 3-strand ball is congruent to the minimal ball
`diag(1,1,0)`; the third column of `P` is the kernel direction.

## Certificates

```text
canonical-positive     15497c81e1e9d67e08ecf55ee74869d9492b6d8d0a034e98069a18ca10d2a51f
canonical-mixed        70d4c781e6347496cd5cfe22924aee871e879299dfa4ec5c415f9667be4d3dbf
canonical-mixed2       c883d645a065014599da1fb15523ff4b53fcff15cffe28fb7058f8dfb370195c
canonical-degenerate   daba2a6d11bb93b19fcaca546e3a7f4ca1f54ab4dcd91d5ff7d2748cbf9a0e84
```

Each has eight claims: `congruence`, `third_column`, `det`, `n_pos`,
`n_neg`, `n_zero`, `rank`, `nullity`. All 32 claims pass, each
re-evaluated from its artifact.

## What this adds

- The ball is now identified **up to congruence**: the explicit `P`
  proves the original form is the canonical diagonal one.
- The kernel is explicit: the column of `P` that maps to zero. The
  quotient is the minimal ball.
- The inertia is the complete invariant for the payloads; the canonical
  form is the minimal representative.

This is the first concrete “deconstruct” step: given the Gram form, the
canonical form and the kernel are both visible, and the certificate
checks both.

## Boundary

- `P` and its scalar entries are **supplied** by the payload; the
  listing verifies the congruence and the determinant but does not
  compute `P` from `G`. It is a canonical-form **verifier**, not yet a
  canonicalization algorithm.
- The canonical form is diagonal with entries in `{+1,-1,0}`; that is the
  Sylvester normal form for the supplied payloads.
- The kernel is the third column of `P`; a general `r`-strand ball would
  have a kernel of dimension `n0`, with `n0` basis columns.
- The payloads are 3×3 integer matrices; a general metric/strand
  construction is not covered.
- `IREDUCE_SUM`/`IMATMUL` are unclassified in the registry; exactness
  comes from the integer lane and parity.

## Next

1. A **canonicalization** algorithm: compute `P` and `D_CANON` from `G`
   with exact integer congruence (symmetric pivoting / Gram-Schmidt), so
   the payload only supplies `G`.
2. A **kernel basis** for general `n0`, not just one column.
3. A **minimal ball constructor**: from `D_CANON`, build the canonical
   strands and the kernel vectors, and certify the round trip.
4. Then the model bridge: carry the canonical form across to the
   agreement-lane measurement.
