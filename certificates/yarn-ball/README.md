# Yarn ball — certified frame/section/signal suite

Status: 2026-12-02. Exact integer lane (`I/U8/Bool`), `nonfpu` parity.
This directory preserves the certified runs and their emitted sources. The
canonical run directories live under the Jotnar MCP repo at
`runs/<name>/`; the certificates below are copied here for a local commit.

## Visual guide

[`DIAGRAMS.md`](DIAGRAMS.md) is the one-page visual companion: the left/right
duality (canonical form vs kernel basis), the canonicalization pipeline, the
rank case split, the four rank-class chains, the two-strand ball, and the
cross-project bridge to `whisper_reverse`. It uses Mermaid diagrams with
ASCII fallbacks, so it renders on GitHub and reads as plain text.

[`SUMMARY.md`](SUMMARY.md) is the retrospective and forward plan: the three
moves, what is certified now, the invariants, the boundary, and the ranked
next steps.

## Layers

| run | claims | what it establishes | certificate sha |
|---|---:|---|---|
| `section-laws` | 12 | orthogonality, decomposition, readout split, idempotence, gauge invariance, homogeneity under two metrics | `18e94390dd2aca9c52fd0062d5af895bc59e7dfe78701df2e711099ef4217445` |
| `gauge-stable-rank` | 10 | the section score is invariant under `d -> d + alpha u`; the raw score is not | `bfbf6b49380519b2576df5125094895688e9d4796cf3eb8dd8c118cbd414229f` |
| `metric-sweep` | 15 | the section is invariant under the representative gauge for each fixed metric, but changes with the metric | `e177537e1a89739ea841e607d975d131c6c4b30b1f79ed66b78c51914e299ac6` |
| `frame-matrix-detector` | 9 | a section paired with a foreign metric is detected: three diagonal zeros, six nonzero off-diagonals | `271456fb7d49eefd5f0cbd687dfb916dfeaa969a3ce697a77eb68baecb0ae8c4` |
| `frame-contract` | 4 | one `FRAME` selects the metric and readout; the frame-indexed query is correct | `4adb423db674202cf7c6dc6e39e621b28ee74488ef788e777c904928093acada` |
| `yarn-link-frame-v2` | 2 | link 0: `FRAME -> G, W` | `ba192e272c038c6b11259fcb4aae1cb4b84fee5d7cc2e42417e1ca0ce184dd12` |
| `yarn-link-section` | 2 | link 1: `D, U, G -> R, ORTH` | `33557f7839064eac202ec2144b696d692becdda8d47c21d6cdc79e07664133c6` |
| `yarn-link-signal` | 1 | link 2: `R, W, EXPECT -> SIGNAL` | `75df92d397dd76e2b365507943d2eb227665f3afb588f3e7a5313423a5ef6c78` |
| `yarn-ball-chain` | 2 | the composition: `FRAME -> section -> signal`, seams injected | `20e41a4b30a7689684fd610754df23b293589a36998fb9d5e2bb410c75c530c3` |
| `atlas-entries` | 9 | the 3x3 frame × concept atlas entries | `dafb59340a92d49f90b67f7f889a6ae540bfaab1696c081ef8124f8cdf0b495e` |
| `atlas-frame-query` | 1 | the frame-indexed query selects the metric and returns the expected signal | `117c7470570acf751169073a686683d3fa61aeda7435619d9505c7c8579a0fd4` |
| `atlas-frame-gate` | 2 | same-frame composition accepted; cross-frame composition refused | `4acbcbfb2b1cfaa1f88b98c78dc2faae1e4ef8635eef0ad153e8ca49514f7d18` |
| `edit-ball` | 6 | two section edits stay in the frame, add as vectors, and compose additively in signal | `98da99e128b65c290253156486be7b20ff8beac18f4ec779aa9f485f2cef7ae5` |
| `edit-ball-two-strand` | 7 | two distinct sections in one frame compose; the linear signal is additive and the quadratic norm carries the cross-term `-80` | `3e90b0bdf79c0f605610c3645eacd0402fdb1fd5e02a859e1ff95af45e54d389` |
| `ball-root` | 5 | the collinear two-strand ball: Gram discriminant `0`, doses `2,-1` cancel to the zero vector | `df435d433bd85aace70cac1a08000683749d4b8df80f975b511be1ff852389ef` |
| `ball-no-root` | 5 | the non-collinear pair: discriminant `500`; the same construction gives `[0,0,-5]`, not zero | `35d3647a6d6e848b56111d3244ffd5460278ddba444abd0383dd1c2a6b73ed37` |
| `ball-null-cone` | 7 | indefinite `g=[1,-1,1]`, `D=-1`; two real null lines with nonzero lightlike edits | `788051626d9d40509737d2d847966e31b50f65cfb1814b4ac8d0433c9b9a1851` |
| `regime-definite` | 4 | classifier: `D=500`, sign `1`, regime `0`, zero null lines | `be7bde5135a56f2c3cb0d35faf9e7619f82b28d22d23b074ff862da26c4b7857` |
| `regime-degenerate` | 4 | classifier: `D=0`, sign `0`, regime `1`, one null line | `ea34e9eeab7cd1669aa8df3943e3fb198f7dbce955488ba35ac2f853a867011b` |
| `regime-indefinite` | 4 | classifier: `D=-1`, sign `-1`, regime `2`, two null lines | `ada193ecdf3d240ac1d4ec821709d919ff8769ccade2e0c301f1c71415031cfe` |
| `inertia3-positive` | 5 | rank-3 inertia `(3,0,0)`, rank 3, nullity 0 | `8011734f5343d8b9b674c9016b9c81dabd13315faade57e0a7f025bd735d30b6` |
| `inertia3-mixed` | 5 | rank-3 inertia `(2,1,0)`, rank 3, nullity 0 | `f8527d61b2d439552090f6aa5d417cdac3d9d8822951ebc71d2ed2d58f5787fe` |
| `inertia3-mixed2` | 5 | rank-3 inertia `(1,2,0)`, rank 3, nullity 0 | `de487c9f90f77ac26fc9e93cb2dfec0c9d4b4b4e46c6cdcc75e4f8bf9f6d53a5` |
| `inertia3-degenerate` | 5 | rank-3 degenerate `(2,0,1)`, rank 2, nullity 1 | `ed95258ef5e3c0ef593022d59e6bbbd8e6485768a8691fe037fd87661389cc05` |
| `canonical-positive` | 8 | explicit congruence to `diag(1,1,1)`; inertia `(3,0,0)` | `15497c81e1e9d67e08ecf55ee74869d9492b6d8d0a034e98069a18ca10d2a51f` |
| `canonical-mixed` | 8 | explicit congruence to `diag(1,1,-1)`; inertia `(2,1,0)` | `70d4c781e6347496cd5cfe22924aee871e879299dfa4ec5c415f9667be4d3dbf` |
| `canonical-mixed2` | 8 | explicit congruence to `diag(1,-1,-1)`; inertia `(1,2,0)` | `c883d645a065014599da1fb15523ff4b53fcff15cffe28fb7058f8dfb370195c` |
| `canonical-degenerate` | 8 | congruence to `diag(1,1,0)`; kernel `[1,1,-1]`, inertia `(2,0,1)` | `daba2a6d11bb93b19fcaca546e3a7f4ca1f54ab4dcd91d5ff7d2748cbf9a0e84` |
| `canonicalize3-positive` | 8 | computes `P` and `D'=I` from `G=I`; inertia `(3,0,0)` | `28122c63e823613a0e9883a3b2de2962b0ae47d4f9f1b00507d273fbbb1a7f3d` |
| `canonicalize3-mixed` | 8 | computes `P` and `D'=diag(1,1,-1)`; inertia `(2,1,0)` | `f461f9ce672454cfe06d0beb14dffc040cf2858ba07bb70cd2d76a071794af17` |
| `canonicalize3-mixed2` | 8 | computes `P` and `D'=diag(1,-1,-1)`; inertia `(1,2,0)` | `f965c43515826e1ed0381cc9daf7c2b70025c840635492ec85587f2566873f05` |
| `canonicalize3-degenerate` | 8 | computes `P` and `D'=diag(1,1,0)`; kernel `[-1,-1,1]` | `b899e3b582399ca8da3959c9b17d98c6a2ddb489d2cc6063f4d67edf4d5c5eb2` |
| `canonicalize3-pivot` | 9 | pivots to code 2 `(2,1,3)`; `D'=diag(1,-1,1)`, det 1, kernel image `[0,0,-1]` | `a7995372d9e186bfe3af9c51036e6f5665776bda810e6cfa4fe4801e0cdc87a0` |
| `canonicalize3-pivot-regression` | 9 | non-pivot `G=I` stays at code 0; `D'=I`, det 1 | `163ddf5411c56e879b9712ef603f6cfc1df41594fc9272cb6aa863541bc85537` |
| `block-pivot-zero-diag-1` | 10 | zero diagonal, `D'=diag(2,-2,-4)`; inertia `(1,2,0)`, det `-2` | `276a5341ec03a9044c6e1d55e7de75046b324b04217c55c6f254b72e3e51b0d2` |
| `block-pivot-zero-diag-2` | 10 | zero diagonal, `D'=diag(2,-2,0)`; kernel `[0,-1,1]`, inertia `(1,1,1)` | `1b89c9fc76ce6786ce79ecebf02eb63a140f6ed8f4573788ded59f523e87167a` |
| `block-pivot-zero-diag-3` | 10 | zero diagonal, `D'=diag(2,-2,4)`; inertia `(2,1,0)`, det `-2` | `91ac6d843826e92b22b69f73bc431c2ab4dcacc0fdd8ee2ca2eaa471e51298e1` |
| `kernel-basis-nullity0` | 6 | rank 3, nullity 0; empty kernel basis | `754ecd195b6a8188b72e7403f0c92d80a6c96fef2d265ed7d72987cdf04c80f7` |
| `kernel-basis-nullity1-pivot` | 6 | rank 2, nullity 1; basis `(80,-40,0) ∝ (2,-1,0)` | `d77e2683b9827fdbc7f98f24319215b04d87ad05068bb445c14dd394ed4b888a` |
| `kernel-basis-nullity1-cross` | 6 | rank 2, nullity 1; basis `(0,0,-1)` | `6d09cdd9d40581e59af3111818749e0e0ae8252e25995b70a335076f41273978` |
| `kernel-basis-nullity2-ballroot` | 6 | rank 1, nullity 2; basis `(-40,20,0),(0,0,20)` | `792390a9d5a68c37a4fa02e7182aa3e6a1dc45a2b43ca70f1098dfba653536a1` |
| `kernel-basis-nullity2-ones` | 6 | rank 1, nullity 2; basis `(-1,1,0),(-1,0,1)` | `289aebd78c658eea6e121fdbaa67fde2c02dd42c0824d80d80f8c6c9cd5fea48` |
| `kernel-basis-nullity3-zero` | 6 | rank 0, nullity 3; standard basis | `390c66e38252a5e0bd107682a44d21e797344cd2d4198343e04230384d340f8f` |
| `block-pivot-zero-diag-2-kernel` | 10 | block pivot with the third column exposed as streams | `023dd12a53746e9d36110f89bd588b790725bde6fdc336b775425faf4e4aa6bd` |
| `kernel-basis-block2` | 6 | kernel basis with `V1` exposed; `(0,-1,1)` | `de910f24c575a0f3839b8196b045ebdf95c0478d0de4497b5bcbea8580ce776d` |
| `block-pivot-kernel-chain` | 7 | chain: canonical third column `=` kernel basis `(0,-1,1)`; rank/nullity agree | `8cb03ca92fc92207ad43831ab6e0415ad90443d57a5552b50fdbf66e9e56ab64` |
| `canonicalize3-rank1-ballroot` | 10 | rank 1, `P=[u,v1,v2]`, `D'=diag(20,0,0)`, det 400 | `683fdd6add99c81b264112c9206931770b042190909bd8633e5abff7fdb96424` |
| `canonicalize3-rank1-e2` | 10 | rank 1, `u=e2`, `D'=diag(1,0,0)`, det -1 | `aa04cf0cd88f5fe4a60594ec8966967a77ac3beaf1749a252a7b15ea4f778696` |
| `canonicalize3-rank1-negative` | 10 | rank 1, `u=e3`, `D'=diag(-1,0,0)`, inertia `(0,1,2)` | `e475f00cf3e8f4bb6c1094f0c4eb930b7cd0e7aa5b81a693d58b34f11ac50670` |
| `canonicalize3-zero` | 8 | zero matrix; `P=I`, `D'=0`, inertia `(0,0,3)` | `3cb93d5237729b237065fbc9aeae809c6a4b855051884661d767f83673bce96e` |
| `kernel-basis-nullity2-ballroot-vectors` | 6 | kernel basis with `V1,V2` exposed | `94d6f1cbc8b201054c882ef102d0be25aa2acbc1b9acd6894efc480d864be366` |
| `kernel-basis-identity` | 6 | identity, rank 3, nullity 0 | `67a4dcdbb0a501b216ae6426290fdfb9d16fd504bc1408849b0e8c3c5f46cb69` |
| `ballroot-nullity2-chain` | 11 | rank-1 `P` columns `=` kernel basis `V1,V2`; nullity 2 | `3d741f5772f79cfa47b4a1399bbd066f8959993fc528e1dc097a4a4704c327c2` |
| `identity-nullity0-chain` | 3 | rank 3 canonical + kernel basis agree; nullity 0 | `5b859d15d11798ca83dd576b30f7a15c4df37f11cafbfa1a049294753aeae464` |
| `zero-nullity3-chain` | 3 | zero canonical + kernel basis agree; nullity 3 | `7bbcceb49625aaf1d1e88db5f1071eeef8e9f50d877d43be54bb5ea69f934ed6` |

Every run is `verdict: pass`, `parity.exact: true`; every claim was
re-evaluated from the artifact with `verify_claims`.

## The atlas

Rows are frames, columns are concepts. The same concept has different
signals in different frames.

|  | concept 0 | concept 1 | concept 2 |
|---|---:|---:|---:|
| **frame 0** (`g1`) | 3 | 1 | -1 |
| **frame 1** (`g2`) | 9 | 4 | -1 |
| **frame 2** (`g3`) | 6 | 1 | -4 |

The query at frame 1 / concept 0 is `9`; the same-frame gate passes, the
cross-frame gate returns `0` (refused).

## The chain

```text
link0.G              -> link1.input.G       3e2d0684016d21c1  match
link0.W              -> link2.input.W       ce9258c42c2dbcbb  match
link1.R              -> link2.input.R       f4c454ec0410cef9  match
link0.input.EXPECT   -> link2.input.EXPECT  81a3697174a540ac  match
```

Final claims:

- `frame_seam`: `link0.G == link0.input.G_EXPECT` (`3e2d0684016d21c1`)
- `signal_seam`: `link2.SIGNAL == link0.input.EXPECT` (`81a3697174a540ac`)

The chain certificate cites child copies under `yarn-ball-chain/children/`;
`verify_chain` re-ran from those copies and passed. No child verdict is
inherited.

## The edit ball

The section is `R = [4,-1,0]` in frame 1, with `SIG0 = <R,W> = 9`.
Two edits along the same section:

```text
DOSE1 = 2   E1  = 2R = [8,-2,0]    R1  = 3R = [12,-3,0]   SIG1  = 27
DOSE2 = 3   E2  = 3R = [12,-3,0]   R2  = 4R = [16,-4,0]   SIG2  = 36
E12 = E1 + E2 = 5R = [20,-5,0]     R12 = 6R = [24,-6,0]   SIG12 = 54
```

Certified:

```text
g(R, u) = 0, g(R1, u) = 0, g(R2, u) = 0, g(R12, u) = 0
E12 = E1 + E2
SIG12 = SIG1 + SIG2 - SIG0
```

So the edit stays in the frame and the ball composes additively. A
cross-frame edit is refused by `atlas-frame-gate`; this certificate is the
same-frame law.

Boundary: both edits are scalar multiples of the **same** section. Two edits
along different directions need a separate composition law; this one is the
additive ball along a single strand.

## The two-strand edit ball

Two distinct sections in the same frame:

```text
R0 = [4,-1,0]    SIG0 = 9
RA = [-4,1,0]    SIGA = -9
RB = [4,-1,5]    SIGB = 29
doses: dose_a = 1, dose_b = 2
R_edit = R0 + dose_a RA + dose_b RB = [8,-2,10]
SIG_edit = 58
```

Certified:

```text
g(R0,u)=0, g(RA,u)=0, g(RB,u)=0, g(R_edit,u)=0
SIG_edit = SIG0 + dose_a SIGA + dose_b SIGB
NORM_edit = N0
          + 2 dose_a <R0,RA> + 2 dose_b <R0,RB>
          + dose_a^2 <RA,RA> + 2 dose_a dose_b <RA,RB>
          + dose_b^2 <RB,RB>
```

The quadratic cross-term is

```text
2 dose_a dose_b <RA,RB> = 2 * 1 * 2 * (-20) = -80
```

and the certificate claims that exact value. The linear signal has no
cross-term; the interaction is visible in the norm. This is the difference
between the single-strand ball and the two-strand ball.

Cross-frame composition is still refused by `atlas-frame-gate`; both
strands here share frame `g2`.

## The root as a cancellation

Full write-up: [`ROOT_AS_CANCELLATION.md`](ROOT_AS_CANCELLATION.md).
Shared program: [`root-cancellation.asm`](root-cancellation.asm).

Two strands `R_a`, `R_b` in the same frame define the Gram data

```text
A = <R_a,R_a>    B = <R_a,R_b>    C = <R_b,R_b>
D = A C − B²
Q(α,β) = <α R_a + β R_b, α R_a + β R_b>
       = A α² + 2 B α β + C β²
```

`D` is the discriminant of the two-strand quadratic form. A nontrivial
cancellation `α R_a + β R_b = 0` exists exactly when `D = 0`.

**`ball-root`** — collinear strands `R_a = [4,-1,0]`, `R_b = 2 R_a = [8,-2,0]`:

```text
A=20, B=40, C=80, D=20·80 − 40² = 0
doses 2, -1  ->  E = 2 R_a - R_b = [0,0,0]
Q = 0
```

The null line is `2 R_a - R_b = 0`. The root is a cancellation.

**`ball-no-root`** — non-collinear strands `R_a = [4,-1,0]`, `R_b = [4,-1,5]`:

```text
A=20, B=20, C=45, D=20·45 − 20² = 500
doses 1, -1  ->  E = R_a - R_b = [0,0,-5]
Q = 25
```

The same construction does **not** cancel. `D ≠ 0` says the only real
null is the trivial `(0,0)`; the chosen doses leave a nonzero edit.

**`ball-null-cone`** — indefinite metric `g = [1,-1,1]`,
`R_a = [1,0,0]`, `R_b = [0,1,0]`:

```text
A=1, B=0, C=-1, D = 1·(-1) − 0² = -1
Q(α,β) = α² − β²
null lines: α = β and α = -β

(1, 1)  -> E = [1, 1, 0],  Q = 0
(1, -1) -> E = [1,-1, 0],  Q = 0
```

The edits are nonzero; their norm is zero. The root is a norm
cancellation, not an edit cancellation.

The full quadratic classification is now covered:

| signature | `D` | null set | edit on the null |
|---|---:|---|---|
| positive definite | `> 0` | only `(0,0)` | none |
| degenerate | `0` | one line | `E = 0` |
| indefinite | `< 0` | two lines | `E ≠ 0`, lightlike |

That is the concrete ball-model version of the quadratic formula: `D` is
the discriminant; `D=0` is the tangency/double-root boundary; `D<0` is the
hyperbolic cone; the root is the null set of the strand sum. The three
certificates are the same program on three shapes.

The same three payloads are the regression suite for the
[`regime-classifier`](REGIME_CLASSIFIER.md) (`regime-classifier.asm`),
which turns the sign of `D` into `SIGN`, `REGIME`, and `NULL_LINES` — a
validity check for the structure itself, not just a number.

Post-freeze v1.1: the [`inertia-classifier`](INERTIA_CLASSIFIER.md)
(`inertia-classifier.asm`) extends the idea from two strands to three,
reading the inertia `(n+, n−, n0)`, rank, and nullity of the 3×3 Gram
matrix. Four payloads cover `(3,0,0)`, `(2,1,0)`, `(1,2,0)`, and the
degenerate `(2,0,1)`.

Post-freeze v1.2: the [`canonical-ball`](CANONICAL_BALL.md)
(`canonical-ball.asm`) exhibits the explicit congruence
`Pᵀ G P = D_CANON`, checks `det P`, and reads the kernel column. The
four canonical payloads prove the isometry class and the minimal ball;
the degenerate case carries the kernel `[1,1,-1]`.

Post-freeze v1.3: [`canonicalization`](CANONICALIZATION.md)
(`canonicalization.asm`) computes `P` and `D'` from `G` itself. The
payload supplies only the six Gram entries; the program computes the
basis change, the integer-scaled Sylvester diagonal, the determinant,
the kernel column, and the inertia. Four payloads, 32 claims.

Post-freeze v1.4: [`symmetric-pivoting`](SYMMETRIC_PIVOTING.md)
(`symmetric-pivoting.asm`) removes the `D1 ≠ 0`, `D2 ≠ 0` assumption.
It tries the six coordinate permutations in order, selects the first whose
leading minors are both nonzero, reports that pivot code, and then runs the
same canonicalization in pivot coordinates. Two payloads: a genuine pivot
(`(2,1,3)`) and the `G=I` regression. Eighteen claims.

Post-freeze v1.5: [`block-pivot`](BLOCK_PIVOT.md)
(`block-pivot-zero-diag.asm`) certifies the all-zero-diagonal 2×2 block
pivot. With `G = [[0,a,b],[a,0,c],[b,c,0]]` and `a ≠ 0`, it forms
`M = [[a,a,-c],[a,-a,-b],[0,0,a]]` and verifies
`Mᵀ G M = diag(2a³, −2a³, −2abc)`, `det M = −2a³`. Three payloads cover
`(1,2,0)`, `(1,1,1)` with a kernel, and `(2,1,0)`; 30 claims. The note also
records why a 2×2 block pivot alone does not close the 3×3 gap, and names
the remaining branches.

Cross-check with `whisper_reverse`: [`CROSS_CHECK_WHISPER.md`](CROSS_CHECK_WHISPER.md)
embeds the two-strand `ball-root` Gram and the `ball-null-cone` metric in
3×3 and runs them through `symmetric-pivoting.asm`. The `ball-root` kernel
column is `(-800,400,0) ∝ (2,-1,0)`, matching the documented
`identify::kernel` basis. The raw rank-1 embedding exposes the nullity-2
gap: a single column is not a basis. `ball-null-cone` is a null cone
(isotropic dose directions), not a kernel; its correct kernel nullity is 0,
not 2.

Post-freeze v1.6: [`kernel-basis`](KERNEL_BASIS.md) (`kernel-basis.asm`)
closes the nullity-2 gap. It computes the rank from the determinant and the
six 2×2 minors, then constructs an exact integer kernel basis by rank case
split: standard basis for rank 0, two vectors orthogonal to a nonzero row for
rank 1, a nonzero row cross product for rank 2, empty for rank 3. The gates
are `rank`, `nullity`, three annihilation scores, and a conditional
independence score. Six payloads cover nullity 0, 1, 2, and 3, including the
raw rank-1 `ball-root` embedding; 36 claims.

Post-freeze v1.7: [`composition`](COMPOSITION.md) chains the block pivot
and the kernel basis on the nullity-1 payload
`G=[[0,1,1],[1,0,0],[1,0,0]]`. The chain re-runs both children, injects
the six `G` entries as seams, and gates seven final claims: rank and
nullity agree, the canonical zero count equals the kernel dimension, the
block pivot's third column equals the kernel basis vector `(0,-1,1)`
componentwise, and both the third-column image and the basis annihilation
score are zero. This is the first certificate that carries both the
isometry class and the fiber.

Post-freeze v1.8: [`rank-class-composition`](RANK_CLASS_COMPOSITION.md)
closes the rank-1 case and chains all four rank classes. The new
`canonicalize3-rank1.asm` picks the first nonzero diagonal `g=G_ii`, sets
`u=e_i`, uses the same two kernel vectors as the kernel-basis rank-1 branch,
and forms `P=[u,v1,v2]` with `D'=diag(g,0,0)`. On the raw `ball-root`
embedding the two kernel columns are exactly `(-40,20,0)` and `(0,0,20)`,
matching `kernel-basis-nullity2-ballroot-vectors` componentwise. The zero
case is a separate 25-instruction `canonicalize3-zero.asm`. Chains now cover
nullity 0 (identity), 1 (zero-diagonal block), 2 (raw rank-1 ball-root), and
3 (zero).

## Representation note

The atlas is stored as nine named scalar entries, not a single 2D tensor.
The nonfpu exact emitter refuses `CONCAT` on `I` (`CONCAT needs same-kind
F/T`), `TRANSPOSE` on `I` (`F-only`), and F-indexed `IGET`. The semantics is
the same table; the certificate is about the entries, not the presentation.

## Boundary

- Integer lane only; no floating point, no unit-normalised section signal
  (the `sqrt` frame conversion is a definition, not an exact identity here).
- The metrics are diagonal positive; indefinite and non-diagonal metrics
  are not covered.
- `frame-contract` is a contextual contract (one `FRAME`), not a static
  dependent type. A second frame named `FRAME2` is still writable; the
  `frame-matrix-detector` is the run-time backstop.
- The atlas is one 3×3 payload; the query uses a directly supplied concept
  readout.
- `parity.exact` is emission parity, not a proof of rounding-free floating
  evaluation. This suite has no floating point.
