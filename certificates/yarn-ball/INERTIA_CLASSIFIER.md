# The rank-3 inertia classifier

Status: 2026-12-02, post-freeze v1.1. The first step past the 2-strand
regime classifier.

## The program

Given three strands `R1`, `R2`, `R3` and a metric `g`:

```text
Gij = <Ri, Rj>

D1 = G11
D2 = G11 G22 − G12²
D3 = det G
```

The leading principal pivots are

```text
p1 = D1
p2 = D2 / D1
p3 = D3 / D2
```

and the signs are read without division:

```text
sign(p1) = sign(D1)
sign(p2) = sign(D2 · D1)
sign(p3) = sign(D3 · D2)
```

The classifier outputs

```text
N_POS   the number of positive pivots
N_NEG   the number of negative pivots
N_ZERO  = 3 − N_POS − N_NEG
RANK    = N_POS + N_NEG
NULLITY = N_ZERO
```

The program is `inertia-classifier.asm`.

## The regression suite

Same program, four payloads:

| payload | strands | `g` | `(D1,D2,D3)` | `(N_POS,N_NEG,N_ZERO)` | rank | nullity |
|---|---|---|---|---|---:|---:|
| positive | `e1,e2,e3` | `[1,1,1]` | `(1,1,1)` | `(3,0,0)` | 3 | 0 |
| mixed | `e1,e2,e3` | `[1,1,-1]` | `(1,1,-1)` | `(2,1,0)` | 3 | 0 |
| mixed2 | `e1,e2,e3` | `[1,-1,-1]` | `(1,-1,1)` | `(1,2,0)` | 3 | 0 |
| degenerate | `e1, e2, e1+e2` | `[1,1,1]` | `(1,1,0)` | `(2,0,1)` | 2 | 1 |

Certificates:

```text
inertia3-positive     8011734f5343d8b9b674c9016b9c81dabd13315faade57e0a7f025bd735d30b6
inertia3-mixed        f8527d61b2d439552090f6aa5d417cdac3d9d8822951ebc71d2ed2d58f5787fe
inertia3-mixed2       de487c9f90f77ac26fc9e93cb2dfec0c9d4b4b4e46c6cdcc75e4f8bf9f6d53a5
inertia3-degenerate   ed95258ef5e3c0ef593022d59e6bbbd8e6485768a8691fe037fd87661389cc05
```

Each has five claims: `n_pos`, `n_neg`, `n_zero`, `rank`, `nullity`.
All 20 claims pass, each re-evaluated from its artifact.

## What this adds

The 2-strand classifier read the sign of one discriminant. The 3-strand
classifier reads the **inertia** `(n+, n−, n0)` of a symmetric Gram
matrix — the same invariant Sylvester's law names. It separates:

- the signature type (`3,0,0` vs `2,1,0` vs `1,2,0`);
- the rank (`3` vs `2`);
- the nullity (`0` vs `1`), which is the dimension of the kernel.

The degenerate payload is the concrete 3-strand cancellation:
`R3 = R1 + R2`, so the dose relation `1·R1 + 1·R2 − 1·R3 = 0` is the
kernel line. The classifier sees `N_ZERO = 1` and `NULLITY = 1`.

## Boundary

- The leading-principal-minor algorithm assumes `D1 ≠ 0` and `D2 ≠ 0`.
  The four payloads satisfy this. If a leading minor vanishes, a
  different congruence/pivot order is needed; that is the next step to a
  general `r`-strand classifier.
- The metric is diagonal in the four payloads; a general metric is not
  covered by the suite.
- The classifier is a forward type check: it reads the inertia. It does
  not produce the kernel basis, only the nullity.
- `IREDUCE_SUM` is unclassified in the registry; exactness comes from the
  integer lane and parity.

## Next

1. A general `r`-strand classifier with symmetric pivoting, so the
   leading-minor assumption is dropped.
2. A kernel-basis algorithm for the degenerate case, not just the nullity.
3. The canonical/minimal ball: quotient by the kernel, choose a basis,
   and prove the isometry class. The inertia is the first invariant of
   that canonical form.
