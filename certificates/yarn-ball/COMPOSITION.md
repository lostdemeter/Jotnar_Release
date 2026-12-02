# Composition: canonical form and kernel basis in one certificate

Status: 2026-12-02, post-freeze v1.7. This is the composition step: the
isometry class and the fiber are carried by one chain certificate, with the
children re-run and the final claims gated by the chain itself.

## The payload

```text
G = [[0, 1, 1],
     [1, 0, 0],
     [1, 0, 0]]
```

This is the zero-diagonal block-pivot payload `.2`, which has rank 2,
nullity 1, and kernel line `(0,-1,1)`.

## Link 0 — the isometry class

`block-pivot-zero-diag-2-kernel` is the block-pivot certificate with the
third column exposed as streams. With `a = G12 = 1`, `b = G13 = 1`,
`c = G23 = 0`:

```text
M = [[ a,  a, -c],      [[1, 1,  0],
     [ a, -a, -b],  =    [1,-1, -1],
     [ 0,  0,  a]]       [0, 0,  1]]

Mᵀ G M = D' = diag(2, -2, 0)
det M  = -2
inertia = (1,1,1),  rank 2,  nullity 1
third column = (0, -1, 1)
```

## Link 1 — the fiber

`kernel-basis-block2` computes the rank and the kernel basis for the same
`G`:

```text
rank 2, nullity 1
v1 = (0, -1, 1)
G·v1 = (0, 0, 0)
```

## The seam

The six `G` entries are passed from the first link's input to the second
link's input:

```text
link0.input.G11 -> link1.input.G11   match
link0.input.G12 -> link1.input.G12   match
link0.input.G13 -> link1.input.G13   match
link0.input.G22 -> link1.input.G22   match
link0.input.G23 -> link1.input.G23   match
link0.input.G33 -> link1.input.G33   match
```

## The final claims

```text
nullity_agree          link0.NULLITY      = link1.NULLITY      1 = 1
rank_agree             link0.RANK         = link1.RANK         2 = 2
canonical_kernel_dim   link0.N_ZERO       = link1.NULLITY      1 = 1
kernel_x               link0.M13          = link1.V1_1         0 = 0
kernel_y               link0.M23          = link1.V1_2        -1 = -1
kernel_z               link0.input.G12    = link1.V1_3         1 = 1
kernel_image           link0.KCOL_SCORE   = link1.KERN1        0 = 0
```

The first three say the two independent rank/nullity computations agree and
the canonical diagonal has exactly as many zeros as the kernel dimension.
The next three say the block pivot's third column is **exactly** the
kernel-basis vector `(0,-1,1)`, not just parallel. The last says the
third-column image and the basis annihilation score are both zero.

## Certificates

```text
block-pivot-kernel-chain          8cb03ca92fc92207ad43831ab6e0415ad90443d57a5552b50fdbf66e9e56ab64
  link0 block-pivot-zero-diag-2-kernel  023dd12a53746e9d36110f89bd588b790725bde6fdc336b775425faf4e4aa6bd
  link1 kernel-basis-block2             de910f24c575a0f3839b8196b045ebdf95c0478d0de4497b5bcbea8580ce776d
```

The chain certificate cites the child copies and re-runs them; it does not
inherit a child verdict. `verify_chain` re-ran from the cited copies and
passed all seven claims.

## What this establishes

- One certificate now carries both the canonical form (`M`, `D'`, inertia)
  and the fiber (`V1`).
- The canonicalization's kernel column and the kernel basis agree exactly
  on this payload.
- The two independent rank/nullity routes agree.

## Boundary

- This is one payload: a nullity-1 zero-diagonal block. It does not prove the
  composition for every 3×3 matrix.
- The raw rank-1 `ball-root` embedding has nullity 2. The block-pivot child
  does not cover it; only the kernel-basis child does. A composition for
  nullity 2 needs a canonicalization that handles that case, or a
  canonicalization built on the kernel basis.
- The chain re-runs the children on the composed payload. It does not re-run
  the child **emitted artifacts in sequence**, and it does not inherit their
  verdicts.
- The exact equality `M[:,3] = V1` is a property of this payload's sign
  convention. Another payload may give `M[:,3] = -V1`; the kernel line is
  the invariant, not the sign.
- Integer lane only; `IMAX` remains unclassified in the registry.

## Next

1. A canonicalization that handles the nullity-2 case, so the composition
   covers the raw rank-1 `ball-root` embedding.
2. A glue link that compares the two kernel vectors up to sign (cross
   product zero) for payloads where the signs differ.
3. Lift the rank case split and the chain to `r` strands.
