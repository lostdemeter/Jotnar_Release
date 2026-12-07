# Yarn-ball foundations v1 — freeze

Status: 2026-12-02. Tag: `yarn-ball-foundations-v1`.

This freezes the exact-lane skein/yarn-ball suite: the laws, the
composition, the atlas, the edit balls, the root-as-cancellation
classification, and the discriminant regime classifier. The canonical run
directories live under the Jotnar MCP repo at `runs/`; the local preserved
copies are in this directory.

## What is frozen

- the section / gauge / metric / frame laws;
- the three-link chain (`FRAME → section → signal`) with seam checks;
- the 3×3 frame × concept atlas and its frame gate;
- the one-strand and two-strand edit balls;
- the root-as-cancellation pair and the indefinite null cone;
- the discriminant regime classifier.

## Inventory

| run | claims | certificate sha |
|---|---:|---|
| `section-laws` | 12 | `18e94390dd2aca9c52fd0062d5af895bc59e7dfe78701df2e711099ef4217445` |
| `gauge-stable-rank` | 10 | `bfbf6b49380519b2576df5125094895688e9d4796cf3eb8dd8c118cbd414229f` |
| `metric-sweep` | 15 | `e177537e1a89739ea841e607d975d131c6c4b30b1f79ed66b78c51914e299ac6` |
| `frame-matrix-detector` | 9 | `271456fb7d49eefd5f0cbd687dfb916dfeaa969a3ce697a77eb68baecb0ae8c4` |
| `frame-contract` | 4 | `4adb423db674202cf7c6dc6e39e621b28ee74488ef788e777c904928093acada` |
| `yarn-link-frame-v2` | 2 | `ba192e272c038c6b11259fcb4aae1cb4b84fee5d7cc2e42417e1ca0ce184dd12` |
| `yarn-link-section` | 2 | `33557f7839064eac202ec2144b696d692becdda8d47c21d6cdc79e07664133c6` |
| `yarn-link-signal` | 1 | `75df92d397dd76e2b365507943d2eb227665f3afb588f3e7a5313423a5ef6c78` |
| `yarn-ball-chain` | 2 | `20e41a4b30a7689684fd610754df23b293589a36998fb9d5e2bb410c75c530c3` |
| `atlas-entries` | 9 | `dafb59340a92d49f90b67f7f889a6ae540bfaab1696c081ef8124f8cdf0b495e` |
| `atlas-frame-query` | 1 | `117c7470570acf751169073a686683d3fa61aeda7435619d9505c7c8579a0fd4` |
| `atlas-frame-gate` | 2 | `4acbcbfb2b1cfaa1f88b98c78dc2faae1e4ef8635eef0ad153e8ca49514f7d18` |
| `edit-ball` | 6 | `98da99e128b65c290253156486be7b20ff8beac18f4ec779aa9f485f2cef7ae5` |
| `edit-ball-two-strand` | 7 | `3e90b0bdf79c0f605610c3645eacd0402fdb1fd5e02a859e1ff95af45e54d389` |
| `ball-root` | 5 | `df435d433bd85aace70cac1a08000683749d4b8df80f975b511be1ff852389ef` |
| `ball-no-root` | 5 | `35d3647a6d6e848b56111d3244ffd5460278ddba444abd0383dd1c2a6b73ed37` |
| `ball-null-cone` | 7 | `788051626d9d40509737d2d847966e31b50f65cfb1814b4ac8d0433c9b9a1851` |
| `regime-definite` | 4 | `be7bde5135a56f2c3cb0d35faf9e7619f82b28d22d23b074ff862da26c4b7857` |
| `regime-degenerate` | 4 | `ea34e9eeab7cd1669aa8df3943e3fb198f7dbce955488ba35ac2f853a867011b` |
| `regime-indefinite` | 4 | `ada193ecdf3d240ac1d4ec821709d919ff8769ccade2e0c301f1c71415031cfe` |

Totals: **20 certificates, 111 claims, all pass**, exact lane
(`I/U8/Bool`), `nonfpu` parity. Each certificate was re-evaluated from
its artifact with `verify_claims`; the chain was re-run from its cited
child copies with `verify_chain`.

## Programs and notes

```text
root-cancellation.asm       the shared two-strand root/cancellation program
regime-classifier.asm       the shared discriminant classifier
ROOT_AS_CANCELLATION.md     the root-as-kernel / gauge write-up
REGIME_CLASSIFIER.md        the discriminant as a validity check
README.md                   the suite index
```

## What is not frozen

- scale: 3D vectors, two strands, three frames, small integer payloads;
- the rank-`r` inertia/canonical-form classification (Sylvester);
- identification / deconstruction of an arbitrary ball (the inverse problem);
- the model bridge: the Qwen2 agreement-lane experiments are separate and
  are not part of this certificate suite;
- general modification: only scalar strands in one frame, with cross-frame
  composition refused;
- build-to-spec synthesis from a target invariant or regime;
- static frame types: the surface contract is contextual plus a run-time gate.

## Verification

Use the canonical run directories under the Jotnar MCP repo:

```text
jotnar_verify_claims   runs/<name>/certificate.json
jotnar_verify_chain    runs/yarn-ball-chain/certificate.json
jotnar_verify_toolchain runs/<name>/certificate.json
```

The local copies under `certificates/yarn-ball/<name>/` contain the
certificate, listing, payload, outputs, declaration, claims, evaluation,
toolchain record, and emitted nonfpu source.

## Next phase

1. Generalize the classifier to `r` strands: the `r × r` Gram matrix,
   inertia `(n₊, n₋, n₀)`, rank, and nullity.
2. Define a canonical / minimal ball: quotient by the kernel, choose a
   basis, and prove the isometry class.
3. Build one certified bridge to the model, or a clearly typed agreement
   lane, so the exact ball and the model-facing measurement touch.
