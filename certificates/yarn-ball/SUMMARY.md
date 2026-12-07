# Summary: from strands to a certified canonical form and fiber

Status: 2026-12-02, post-freeze v1.8. This is the retrospective and the
forward plan. The visual companion is [`DIAGRAMS.md`](DIAGRAMS.md); the
certificate index is [`README.md`](README.md).

## The idea

A yarn ball is a frame with strands. A Gram matrix `G` records how the
strands pair. The exact lane asks three questions about `G`:

1. **What type is it?** — the inertia `(n+, n−, n0)`, not an energy rank.
2. **What is its canonical representative?** — a basis change `P` and a
   diagonal `D'` with `Pᵀ G P = D'`.
3. **What does it lose?** — the kernel, i.e. the fiber of the map.

The suite answers all three with integer arithmetic, exact gates, and a
stated boundary.

## The arc: three moves

### Move 1 — rank-`r` inertia

The two-strand ball is the base case:

```text
G2 = [[A, B],
      [B, C]]        D = AC − B²     Q(α,β) = Aα² + 2Bαβ + Cβ²
```

`D > 0` is definite, `D = 0` is degenerate (a null line of doses cancels the
edit), `D < 0` is indefinite (two isotropic lines, nonzero edits of zero
norm). The regime classifier turns the sign of `D` into a validity check.
The 3×3 inertia classifier extends the same idea: read `(n+, n−, n0)`,
rank, and nullity from the diagonal form.

The whisper cross-check adds the empirical lesson: **energy rank is a
gauge, not the invariant**. Truncating by energy removes the signal first.

### Move 2 — the canonical/minimal ball

The sequence was:

1. **Verify** a supplied congruence `Pᵀ G P = D_CANON`, check `det P`, and
   read the kernel column.
2. **Compute** `P` and `D'` from `G`:
   `D1 = G11`, `D2 = G11G22 − G12²`, `D3 = det G`,
   `D' = diag(D1, D1D2, D1²D2D3)`.
3. **Pivot** over the six coordinate permutations when `D1` or `D2` vanishes.
4. **Block-pivot** the all-zero-diagonal case:
   `G = [[0,a,b],[a,0,c],[b,c,0]]`,
   `M = [[a,a,−c],[a,−a,−b],[0,0,a]]`,
   `D' = diag(2a³, −2a³, −2abc)`.
5. **Rank-1 canonicalization**: pick the first nonzero diagonal `g = G_ii`,
   set `u = e_i`, use the two kernel vectors, and form
   `P = [u, v1, v2]`, `D' = diag(g, 0, 0)`.
6. **Zero case**: `P = I`, `D' = 0`.

Along the way the gap analysis found a counterexample that a 2×2 block pivot
alone cannot handle: an invertible matrix with all principal 2×2 minors
zero. Its explicit adjugate form is written down but not yet certified.

### Move 2b — the fiber

The canonical form is dual to the kernel. The kernel-basis listing computes
the rank exactly from the determinant and the six independent 2×2 minors,
then builds a basis by rank:

```text
rank 3  empty
rank 2  cross product of two independent rows
rank 1  two vectors orthogonal to a nonzero row
rank 0  e1, e2, e3
```

This is what closed the nullity-2 gap: a single kernel column is not a
basis.

### Move 3 — the certified model bridge

The exact side is ready. The bridge is the cross-system receipt:

```text
readout_J ≈ readout_P      lane (exact | agreement)      bound
```

The whisper cross-check is the first seam: the 2×2 `ball-root` Gram
embedded in 3×3 produced the kernel column `(−800,400,0) ∝ (2,−1,0)`,
matching `identify::kernel`'s null line. The raw rank-1 embedding exposed
the need for a basis, and the `ball-null-cone` check corrected a
terminology slip: a null cone is isotropic directions, not a kernel.

## What is certified now

| layer | what is covered |
|---|---|
| two-strand ball | `ball-root`, `ball-no-root`, `ball-null-cone`; discriminant and null lines |
| regime | definite / degenerate / indefinite classifier |
| 3×3 inertia | `(3,0,0)`, `(2,1,0)`, `(1,2,0)`, `(2,0,1)` |
| canonical form | valid pivot, symmetric pivot, zero-diagonal block, rank-1, zero |
| kernel basis | nullity 0, 1, 2, 3; six payloads |
| composition | chain certificates for all four rank classes |
| cross-project | `ball-root` kernel matches `identify::kernel`; null-cone vs kernel clarified |

The local suite index currently lists **55 certificate rows and 369 gated
claims**, all in the exact `I/U8/Bool` lane with `nonfpu` parity.

The four composition chains:

```text
rank 3 / nullity 0   canonicalize3-positive        + kernel-basis-identity
rank 2 / nullity 1   block-pivot-zero-diag-2-kernel + kernel-basis-block2
rank 1 / nullity 2   canonicalize3-rank1-ballroot   + kernel-basis-nullity2-ballroot-vectors
rank 0 / nullity 3   canonicalize3-zero            + kernel-basis-nullity3-zero
```

## The invariants we keep

- **Frame vs gauge vs representative vs invariant.** `P` is the frame/gauge,
  `D'` is the representative, inertia is the invariant.
- **Section vs signal; root as kernel/cancellation; discriminant as validity
  check.** `D = 0` identifies a declared dependency; energy does not.
- **The canonical diagonal is the integer-scaled Sylvester form**, not the
  unit `±1` form. The inertia is the exact invariant.
- **Kernel line vs kernel basis; null cone vs kernel.** A nullity-1 third
  column is a line; nullity 2 needs a basis. Isotropic (`Q(v)=0`) is not
  annihilated (`Gv=0`).
- **Exact vs agreement lane.** `parity.exact` is emission parity, not a
  proof of rounding-free float evaluation.
- **A composition is not certified by inheritance.** A chain re-runs its
  children and gates its own claims.
- **A claim is admissible only if a gate produced it.** Every certificate
  states what it does not prove.

## The boundary

- Symmetric **3×3 integer** matrices only; general `r` is not done.
- The rank-2 chain covers the **zero-diagonal block** case only. The
  block-diagonal rank-2 case (one nonzero diagonal plus a zero-diagonal 2×2
  block) is not chained.
- The **invertible zero-principal-2×2-minor** case has an explicit adjugate
  formula but no certificate.
- The **model bridge** is not started in the yarn-ball suite; the whisper
  side has the receipt and the joint kernel, but the two are not yet one
  chain.
- A chain re-runs the children on the composed payload; it does not re-run
  the child emitted artifacts in sequence.
- `IMAX` remains unclassified in the registry; the emission-parity gate
  covers it.

## Where next (ranked)

1. **Close the 3×3 gap.** Certify the invertible zero-principal-2×2-minor
   case with the adjugate formula; add the block-diagonal rank-2 case; then
   unify the case split into one rank-based canonicalization.
2. **Lift to `r` strands.** Rank-`r` inertia, a canonical form, and a
   kernel basis in dimension `r`. The 3×3 case is the template: rank from
   minors, basis by rank, verify annihilation and independence.
3. **Build the model bridge.** One cross-system receipt for an encoder
   block: torch reference, Jotnar listing, declared readout, lane, bound,
   provenance hashes; then compose block receipts with `certify_chain`.
4. **Port the joint kernel into `identify`.** The whisper RREF kernel is
   the model; the exact kernel basis is its algebraic dual. One tool should
   report both and their agreement.
5. **Apply the geometry to whisper.** Small-block inertia of attention
   metrics, LayerNorm as the 2×2 discriminant, three-strand analyses, and
   the null-cone-vs-kernel distinction in the model's geometric account.
6. **Documentation.** A poster-style narrative: the one-page SVG, the
   four-rank-class matrix, and the cross-system receipt as the three
   pictures that carry the idea.

## Five things to remember

1. **Inertia is the invariant.** Energy rank is a gauge.
2. **The canonical form is a congruence.** `P` is the basis change, not the
   answer.
3. **The kernel basis is the fiber.** A single column is not enough when
   nullity is greater than one.
4. **The null cone is not the kernel.** Isotropic is not annihilated.
5. **A chain certificate carries both sides and inherits nothing.** It
   re-runs and re-gates.

If you only keep one sentence: *the exact lane turns a symmetric form into a
canonical representative and a kernel basis, gates both, and composes them
without inheriting a verdict.*
