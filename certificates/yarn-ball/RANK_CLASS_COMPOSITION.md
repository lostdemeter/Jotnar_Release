# Composition across all four rank classes

Status: 2026-12-02, post-freeze v1.8. The canonical form and the kernel basis
are now chained for every rank of a symmetric 3×3 integer matrix.

## The four chains

| rank | nullity | canonicalization child | kernel child | claims | chain certificate |
|---:|---:|---|---|---:|---|
| 3 | 0 | `canonicalize3-positive` | `kernel-basis-identity` | 3 | `5b859d15d11798ca83dd576b30f7a15c4df37f11cafbfa1a049294753aeae464` |
| 2 | 1 | `block-pivot-zero-diag-2-kernel` | `kernel-basis-block2` | 7 | `8cb03ca92fc92207ad43831ab6e0415ad90443d57a5552b50fdbf66e9e56ab64` |
| 1 | 2 | `canonicalize3-rank1-ballroot` | `kernel-basis-nullity2-ballroot-vectors` | 11 | `3d741f5772f79cfa47b4a1399bbd066f8959993fc528e1dc097a4a4704c327c2` |
| 0 | 3 | `canonicalize3-zero` | `kernel-basis-nullity3-zero` | 3 | `7bbcceb49625aaf1d1e88db5f1071eeef8e9f50d877d43be54bb5ea69f934ed6` |

Each chain injects the six `G` entries from the canonicalization's input into
the kernel child's input, re-runs both interpreters, and gates its own final
claims. No child verdict is inherited.

## Rank 1: the new canonicalization

The rank-1 listing picks the first nonzero diagonal `g = G_ii`, sets `u = e_i`,
computes the same two kernel vectors `v1, v2` as the kernel-basis rank-1
branch, and forms

```text
P = [u, v1, v2]        D' = diag(g, 0, 0)
```

This is an invertible congruence because `u` is not in the kernel and
`v1, v2` span it. The listing verifies `Pᵀ G P = D'`, `det P`, `g ≠ 0`, and
`G·v1 = G·v2 = 0`.

Three payloads cover the branches:

| run | `G` | `u` | `D'` | `det P` | inertia | kernel columns |
|---|---|---|---:|---:|---|---|
| `canonicalize3-rank1-ballroot` | `[[20,40,0],[40,80,0],[0,0,0]]` | `e1` | `diag(20,0,0)` | 400 | `(1,0,2)` | `(-40,20,0), (0,0,20)` |
| `canonicalize3-rank1-e2` | `[[0,0,0],[0,1,1],[0,1,1]]` | `e2` | `diag(1,0,0)` | −1 | `(1,0,2)` | `(1,0,0), (0,-1,1)` |
| `canonicalize3-rank1-negative` | `diag(0,0,-1)` | `e3` | `diag(-1,0,0)` | 1 | `(0,1,2)` | `(1,0,0), (0,1,0)` |

Ten claims each: `rank`, `nullity`, `g_nonzero`, `congruence`, `det`,
`annihilate_1`, `annihilate_2`, `n_pos`, `n_neg`, `n_zero`.

## Rank 0: the zero canonicalization

`canonicalize3-zero` sets `P = I`, `D' = 0`, and gates the zero payload
(`zero_matrix`), the identity congruence, `det P = 1`, and the inertia
`(0,0,3)`. Eight claims.

## The nullity-2 chain

On the raw `ball-root` embedding:

```text
G = [[20,40,0],[40,80,0],[0,0,0]]

link0 canonicalize3-rank1-ballroot:
  P = [[1,-40,0],[0,20,0],[0,0,20]]
  D' = diag(20,0,0), det P = 400
  rank 1, nullity 2
  kernel columns = (-40,20,0), (0,0,20)

link1 kernel-basis-nullity2-ballroot-vectors:
  rank 1, nullity 2
  v1 = (-40,20,0), v2 = (0,0,20)
```

The final claims compare both kernel columns componentwise:

```text
nullity_agree        link0.NULLITY     = link1.NULLITY    2 = 2
rank_agree           link0.RANK        = link1.RANK       1 = 1
canonical_kernel_dim link0.N_ZERO      = link1.NULLITY    2 = 2
kernel1_x/y/z        link0.P12/P22/P32 = link1.V1_1/2/3   exact
kernel2_x/y/z        link0.P13/P23/P33 = link1.V2_1/2/3   exact
kernel_image1/2      link0.IMG1/IMG2   = link1.KERN1/2    0 = 0
```

All eleven pass. The two kernel columns are the kernel basis exactly, not up
to sign, because both listings use the same rank-1 branch.

## The endpoint chains

- **Nullity 0**: `canonicalize3-positive` (identity) + `kernel-basis-identity`
  agree on rank 3, nullity 0, and `N_ZERO = 0`.
- **Nullity 3**: `canonicalize3-zero` + `kernel-basis-nullity3-zero` agree on
  rank 0, nullity 3, and `N_ZERO = 3`.

These are dimension agreements; the kernels are empty and the full space,
respectively.

## Certificates

```text
canonicalize3-rank1-ballroot          683fdd6add99c81b264112c9206931770b042190909bd8633e5abff7fdb96424
canonicalize3-rank1-e2                aa04cf0cd88f5fe4a60594ec8966967a77ac3beaf1749a252a7b15ea4f778696
canonicalize3-rank1-negative          e475f00cf3e8f4bb6c1094f0c4eb930b7cd0e7aa5b81a693d58b34f11ac50670
canonicalize3-zero                    3cb93d5237729b237065fbc9aeae809c6a4b855051884661d767f83673bce96e
kernel-basis-nullity2-ballroot-vectors 94d6f1cbc8b201054c882ef102d0be25aa2acbc1b9acd6894efc480d864be366
kernel-basis-identity                 67a4dcdbb0a501b216ae6426290fdfb9d16fd504bc1408849b0e8c3c5f46cb69
ballroot-nullity2-chain               3d741f5772f79cfa47b4a1399bbd066f8959993fc528e1dc097a4a4704c327c2
identity-nullity0-chain               5b859d15d11798ca83dd576b30f7a15c4df37f11cafbfa1a049294753aeae464
zero-nullity3-chain                   7bbcceb49625aaf1d1e88db5f1071eeef8e9f50d877d43be54bb5ea69f934ed6
```

## What this establishes

- Every rank class (0, 1, 2, 3) now has a canonicalization child and a
  kernel-basis child, and a chain certificate that gates their agreement.
- For nullity 2, the canonicalization's two kernel columns are exactly the
  kernel-basis vectors. This is the case the earlier single-column
  canonicalization could not represent.
- The canonical form and the fiber are carried together at every rank.

## Boundary

- Symmetric 3×3 integer matrices only.
- The rank-1 `P` uses the first nonzero diagonal and the kernel-basis branch;
  it is a valid basis, not a canonical representative up to scaling.
- The nullity-0 and nullity-3 chains are dimension agreements; the kernel
  content is trivial (empty or full space).
- The rank-2 chain covers the zero-diagonal block case only. A rank-2
  block-diagonal matrix with one nonzero diagonal is not in that chain.
- The chains re-run the children on the composed payload; they do not re-run
  the child emitted artifacts in sequence.
- `IMAX` remains unclassified in the registry; the emission-parity gate
  covers it.
