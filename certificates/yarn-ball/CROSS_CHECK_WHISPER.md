# Cross-check against `whisper_reverse` (`ball-root`, `ball-null-cone`)

Status: 2026-12-02. Cross-project check of the 2×2 two-strand Gram against
the 3×3 canonicalization. The whisper notes cite `ROOT_AS_CANCELLATION`
from this repo, so this is a consistency test, not a new theory.

## The embeddings

The two-strand Gram is

```text
G2 = [[A, B],
      [B, C]]        D = AC − B²
```

and the 3×3 canonicalization's `D2 = G11G22 − G12²` is the same object.
Three embeddings were run through `symmetric-pivoting.asm`:

| payload | `G3` | true inertia | true rank / nullity | listing result |
|---|---|---|---:|---|
| `ball-root` + `1` | `[[20,40,0],[40,80,0],[0,0,1]]` | `(2,0,1)` | 2 / 1 | `PERM=1`, `D'=diag(20,400,0)`, `(2,0,1)` |
| `ball-root` raw | `[[20,40,0],[40,80,0],[0,0,0]]` | `(1,0,2)` | 1 / 2 | `PERM=5`, `D'=0`, `(0,0,3)`, claims fail |
| `ball-null-cone` | `diag(1,−1,1)` | `(2,1,0)` | 3 / 0 | `PERM=0`, `D'=diag(1,−1,1)`, `(2,1,0)` |

## Match: `ball-root` with a third diagonal

For `G3 = [[20,40,0],[40,80,0],[0,0,1]]` the listing selects code 1
`(1,3,2)` and computes

```text
D1 = 20, D2 = 20, D3 = 0
P13 = −800, P23 = 0, P33 = 400
D' = diag(20, 400, 0)
kernel column = (−800, 400, 0) ∝ (2, −1, 0)
G3 · kernel   = (0, 0, 0)
```

That is exactly the `identify::kernel` expectation from
`BALL_ROOT_REDUCTION.md`:

```text
ball_root_has_a_null_line    nullity 1, basis parallel to (2,-1)
```

So the exact algebraic route and the finite-difference/Jacobian route agree
on the rank-1 two-strand ball.

## Gap: the raw embedding has nullity 2

The raw 2×2 Gram embedded with a zero third coordinate is

```text
G3 = [[20,40,0],[40,80,0],[0,0,0]]
```

Its true inertia is `(1,0,2)`, rank 1, nullity 2. The current
symmetric-pivoting listing finds no valid 1×1 pivot (`D1 = 20`, `D2 = 0`),
falls through to code 5, and reports

```text
PERM_CODE = 5,  D' = 0,  inertia (0,0,3),  rank 0,  nullity 3
```

so the claims against the truth fail:

```text
POS_CLAIM  = −1
RANK_CLAIM = −1
ZERO_CLAIM =  1
NULL_CLAIM =  1
```

This is the same gap `BALL_ROOT_REDUCTION.md` names: a single kernel column
is not a kernel **basis**. The rank-1 ball has a 2-dimensional kernel; the
canonicalization needs a basis, not one column.

## `ball-null-cone` is not a kernel

The 2×2 Gram for `ball-null-cone` is

```text
G2 = [[1, 0],
      [0,-1]]        D = −1
```

with `Q(α,β) = α² − β²` and isotropic directions `α = ±β`. Those are
**isotropic dose directions**, not kernel vectors: the map
`(α,β) ↦ αR_a + βR_b` is injective, so its kernel is trivial.

The listing on the ambient metric `diag(1,−1,1)` confirms this:

```text
PERM_CODE = 0
D' = diag(1,−1,1)
inertia = (2,1,0),  rank 3,  nullity 0
third-column image = (0,0,−1)  (nonzero, so not a kernel)
```

So the handoff's open-thread note “check `ball-null-cone` (expected
nullity 2)” conflates two objects:

- **null cone / isotropic set**: `Q(v) = 0`, here two lines (a 1-dimensional
  algebraic set, not a subspace);
- **kernel / nullity**: `G v = 0`, here trivial (nullity 0).

`identify::kernel` measures the second, so the correct expectation for
`ball-null-cone` is **nullity 0**, not 2. The two null lines are a property
of the quadratic form, not of the dose→edit linear map. This is worth fixing
in the handoff or in a new test.

## Per-input `identify` does not see the joint line

Running `jotnar_identify` on `root-cancellation.asm` with the `ball-root`
payload and outputs `A,B,C,DISC,E,Q` gives

```text
determined = [DOSE_A, DOSE_B, G, RA, RB]
free       = [EXPECT_DISC, E_EXPECT, U]
```

Both doses are individually reachable, so the per-input analysis says
“determined”; the joint null line `(2,−1)` is invisible. This is exactly
the `BALL_ROOT_REDUCTION.md` diagnosis. The whisper `identify::kernel`
(finite-difference RREF) is the right joint tool; the current static
`jotnar_identify` is the dual, per-input view.

## Conclusions

- The 2×2 `ball-*` certificates are the **base case** of the 3×3
  canonicalization/inertia work, not a separate theory.
- For nullity 1, the analytic kernel column matches `identify::kernel`
  exactly (up to scale).
- For nullity > 1, the single-column representation is insufficient; the
  current work needs a kernel **basis**, and the whisper RREF kernel is the
  right mechanism to port.
- `ball-null-cone` is a null-cone (isotropic) example, not a kernel example.
  Its correct `identify::kernel` nullity is 0.
- `BALL_ROOT_REDUCTION.md` and `CROSS_SYSTEM.md` are the conceptual bridge:
  `Kernel` is a subspace of the parameter space, and the model bridge is the
  cross-system receipt. Both are the same move-3 object.

## Next

1. Port the RREF null-space basis into the 3×3 canonicalization for
   `n0 > 1`.
2. Add the joint `Kernel` field to `jotnar_identify` (or call the whisper
   `identify::kernel` implementation).
3. Add `ball-root` (third diagonal 1) and `ball-null-cone` (nullity 0, not
   2) as cross-project regression fixtures.
