# The discriminant as a validity check

Status: 2026-12-02. The two-strand ball, classified.

## The classifier

Given two strands `R_a`, `R_b` and a metric `g`:

```text
A = <R_a,R_a>    B = <R_a,R_b>    C = <R_b,R_b>
D = A C − B²
```

The sign of `D` is the regime:

```text
D > 0   definite     REGIME=0   SIGN=1    NULL_LINES=0
D = 0   degenerate   REGIME=1   SIGN=0    NULL_LINES=1
D < 0   indefinite   REGIME=2   SIGN=-1   NULL_LINES=2
```

`SIGN` is `ISUB(IS_POS, IS_NEG)`; `REGIME` is `IADD(IS_ZERO, 2·IS_NEG)`.
The program is `regime-classifier.asm`; it uses `ILT`, `IEQ`, `IMUL`,
`IADD`, `ISUB`, all exact integer ops.

## The regression suite

Three payloads, one program:

| payload | `R_a` | `R_b` | `g` | `D` | `SIGN` | `REGIME` | `NULL_LINES` |
|---|---|---|---|---|---:|---:|---:|
| definite | `[4,-1,0]` | `[4,-1,5]` | `[1,4,1]` | 500 | 1 | 0 | 0 |
| degenerate | `[4,-1,0]` | `[8,-2,0]` | `[1,4,1]` | 0 | 0 | 1 | 1 |
| indefinite | `[1,0,0]` | `[0,1,0]` | `[1,-1,1]` | -1 | -1 | 2 | 2 |

Certificates:

```text
regime-definite     be7bde5135a56f2c3cb0d35faf9e7619f82b28d22d23b074ff862da26c4b7857
regime-degenerate   ea34e9eeab7cd1669aa8df3943e3fb198f7dbce955488ba35ac2f853a867011b
regime-indefinite   ada193ecdf3d240ac1d4ec821709d919ff8769ccade2e0c301f1c71415031cfe
```

Each has four claims: `disc`, `sign`, `regime`, `null_lines`. All 12 claims
pass, and each certificate was re-evaluated from its artifact.

## Why this is a validity check

`D` is not just a scalar to compare. Its sign is the **type of the
structure**:

- `D > 0`: definite. The map `(α,β) → αR_a + βR_b` is injective; the
  doses are a unique coordinate. No real null.
- `D = 0`: degenerate. The kernel is a line; the same edit has a gauge
  orbit of dose pairs. One null line.
- `D < 0`: indefinite. The level set `Q=0` is a cone; two lightlike
  channels share the invariant. Two null lines.

For an encoding between two systems, the same check reads the shared
Gram data:

```text
D > 0   rigid / injective     unique representative
D = 0   gauge                 quotient by the kernel
D < 0   hyperbolic            two lightlike channels
```

The local version is the jet: linearise a nonlinear map; the kernel of the
derivative is the tangent gauge, and the discriminant of the
linearisation is its degeneracy. That is the "refined jot" check: the root
is the kernel of the derivative, and `D` is its type.

## Limits

- The model is two-dimensional and linear; the jet is the local bridge to
  nonlinear maps.
- The classifier reads the sign of `D`; it does not compute the null
  vectors. Those are certified separately in `ball-root`, `ball-no-root`,
  and `ball-null-cone`.
- The metric may be indefinite; the Gram entries are integers.
- `IREDUCE_SUM` is unclassified in the registry; exactness comes from the
  integer lane and parity.
- This is a structural/linear-algebraic validity check, not a universal
  type system for arbitrary encodings.
