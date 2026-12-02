# Diagrams: how the yarn-ball machinery fits together

Status: 2026-12-02, post-freeze v1.8. A visual companion to the certified
suite. Every box is a real stream or certificate in this repo; the diagrams
are explanations, not claims.

![One-page mental model](DIAGRAMS/one-page.svg)

The SVG above is standalone. The sections below add the Mermaid flows and
ASCII fallbacks.

---

## 1. The one-page mental model

The whole thing is two dual computations on the same symmetric Gram `G`:

```text
                         G  (3×3 symmetric integer Gram)
                         │
             ┌───────────┴───────────┐
             │                       │
      canonical form              kernel basis
      (isometry class)            (the fiber)
             │                       │
      D1, D2, D3 minors         rank from minors + det
             │                       │
      P, D'  with                v1, v2, v3
      Pᵀ G P = D'                G·vi = 0
             │                       │
      inertia, rank, nullity     independence
             │                       │
             └───────────┬───────────┘
                         │
                  chain certificate
             (one claim carries both)
```

The left side answers **"what is `G` up to congruence?"** The right side
answers **"what does `G` lose?"** A chain certificate carries both.

```mermaid
flowchart TB
  G["G: 3×3 symmetric<br/>integer Gram"]

  subgraph CAN["Canonical form — isometry class"]
    C1["minors<br/>D1 = G11<br/>D2 = G11G22 − G12²<br/>D3 = det G"]
    C2["pivot search / rank case split"]
    C3["P and D'<br/>Pᵀ G P = D'"]
    C4["inertia (n+, n−, n0)<br/>rank, nullity"]
    C1 --> C2 --> C3 --> C4
  end

  subgraph KER["Kernel basis — the fiber"]
    K1["rank from<br/>det + six 2×2 minors"]
    K2["basis v1, v2, v3"]
    K3["G·vi = 0"]
    K4["independence"]
    K1 --> K2 --> K3 --> K4
  end

  G --> C1
  G --> K1
  C3 --> CH["chain certificate"]
  K2 --> CH
  CH --> OUT["one certificate:<br/>canonical form + kernel"]
```

---

## 2. The canonicalization pipeline

The canonicalization computes `P` and `D'` from `G`, then verifies the
congruence exactly.

```mermaid
flowchart LR
  G["G11 … G33"] --> M["D1 = G11<br/>D2 = G11G22 − G12²<br/>D3 = det G"]

  M --> Q{"valid 1×1 pivot?<br/>D1 ≠ 0 and D2 ≠ 0"}
  Q -- yes --> P["upper-triangular P<br/>D' = diag(D1, D1D2, D1²D2D3)"]
  Q -- no --> CASE{"rank / shape"}

  CASE -- "zero diagonal" --> B["2×2 block pivot<br/>M = [[a,a,−c],[a,−a,−b],[0,0,a]]<br/>D' = diag(2a³, −2a³, −2abc)"]
  CASE -- "rank 1" --> R["P = [u, v1, v2]<br/>D' = diag(g, 0, 0)"]
  CASE -- "rank 0" --> Z["P = I<br/>D' = 0"]

  P --> V["verify Pᵀ G P = D'<br/>entrywise sum of absolute differences"]
  B --> V
  R --> V
  Z --> V

  V --> I["read inertia (n+, n−, n0)<br/>rank = n+ + n−<br/>nullity = n0"]
  V --> K["kernel columns of P"]
```

The verification is the gate: a single wrong entry makes the score nonzero.
The diagonal is the integer-scaled Sylvester form, not the unit `±1` form.

---

## 3. Rank cases and the kernel basis

The rank is computed exactly from the determinant and the six independent
2×2 minors. The kernel basis is then built by a rank case split.

```mermaid
flowchart TB
  G["G"] --> R{"rank G"}

  R -- "3" --> R3["nullity 0<br/>kernel: empty"]
  R -- "2" --> R2["nullity 1<br/>kernel: cross product of two independent rows"]
  R -- "1" --> R1["nullity 2<br/>kernel: two vectors orthogonal to a nonzero row"]
  R -- "0" --> R0["nullity 3<br/>kernel: e1, e2, e3"]

  R3 --> V["verify G·vi = 0<br/>and independence:<br/>v1 ≠ 0 (n=1)<br/>v1 × v2 ≠ 0 (n=2)<br/>det(v1,v2,v3) ≠ 0 (n=3)"]
  R2 --> V
  R1 --> V
  R0 --> V
```

The rank-1 case is the one the original single-column canonicalization could
not represent. It has two kernel directions, so it needs a basis:

```text
rank 1, G = [[20, 40, 0],
             [40, 80, 0],
             [ 0,  0, 0]]

v1 = (−40, 20, 0)  ∝ (2, −1, 0)      the two-strand null line
v2 = (  0,  0, 20)                   the independent direction
```

---

## 4. Composition across all four rank classes

Each rank class has a canonicalization child and a kernel child, joined by a
chain certificate. The six `G` entries are the seam.

```mermaid
flowchart TB
  subgraph N0["rank 3 · nullity 0"]
    A0["canonicalize3-positive"] --> B0["kernel-basis-identity"]
  end
  subgraph N1["rank 2 · nullity 1"]
    A1["block-pivot-zero-diag-2-kernel"] --> B1["kernel-basis-block2"]
  end
  subgraph N2["rank 1 · nullity 2"]
    A2["canonicalize3-rank1-ballroot"] --> B2["kernel-basis-nullity2-ballroot-vectors"]
  end
  subgraph N3["rank 0 · nullity 3"]
    A3["canonicalize3-zero"] --> B3["kernel-basis-nullity3-zero"]
  end
```

| rank | nullity | canonicalization | kernel basis | chain certificate |
|---:|---:|---|---|---|
| 3 | 0 | `canonicalize3-positive` | `kernel-basis-identity` | `5b859d15…aeae464` |
| 2 | 1 | `block-pivot-zero-diag-2-kernel` | `kernel-basis-block2` | `8cb03ca9…e56ab64` |
| 1 | 2 | `canonicalize3-rank1-ballroot` | `kernel-basis-nullity2-ballroot-vectors` | `3d741f57…c327c2` |
| 0 | 3 | `canonicalize3-zero` | `kernel-basis-nullity3-zero` | `7bbcceb4…f934ed6` |

The nullity-2 chain compares both kernel columns componentwise:

```text
link0.P12/P22/P32  =  link1.V1_1/V1_2/V1_3
link0.P13/P23/P33  =  link1.V2_1/V2_2/V2_3
```

They are equal, not just parallel, because both sides use the same rank-1
branch.

---

## 5. The two-strand ball: a root is a cancellation

The rank-1 base case is the two-strand Gram.

```mermaid
flowchart TB
  RA["strand R_a"] --> G2["G2 = [[A, B],<br/>      [B, C]]"]
  RB["strand R_b"] --> G2
  G2 --> D["D = AC − B²"]

  D -- "D > 0" --> DEF["definite<br/>no null line<br/>doses unique"]
  D -- "D = 0" --> DEG["degenerate<br/>one null line<br/>E = 0 for nonzero doses"]
  D -- "D < 0" --> IND["indefinite<br/>two null lines<br/>E ≠ 0 but Q(E) = 0"]
```

```text
ball-root      A=20, B=40, C=80, D=0     null line (2,−1)
ball-no-root   A=20, B=20, C=45, D=500   no null line
ball-null-cone A=1,  B=0,  C=−1, D=−1    isotropic lines α=±β
```

The last line is a **null cone**, not a kernel: the dose→edit map is
injective, so the kernel nullity is 0. That distinction is why the
`ball-null-cone` expectation is nullity 0, not 2.

---

## 6. Cross-project bridge: 2×2 ball → 3×3 → `identify::kernel`

The `whisper_reverse` two-strand Gram embeds in the 3×3 machinery.

```mermaid
sequenceDiagram
  participant Ball as 2×2 ball-root
  participant Emb as 3×3 embedding
  participant Can as canonicalize3-rank1
  participant Ker as kernel-basis
  participant Id as identify::kernel

  Ball->>Emb: G2 = [[20,40],[40,80]]
  Emb->>Can: G3 = [[20,40,0],[40,80,0],[0,0,0]]
  Can->>Can: P = [u, v1, v2]<br/>kernel columns
  Emb->>Ker: same G3
  Ker->>Ker: v1 = (−40,20,0)<br/>v2 = (0,0,20)
  Can-->>Id: kernel columns ∝ (2,−1,0), (0,0,1)
  Ker-->>Id: same basis
  Note over Can,Id: exact algebraic and finite-difference<br/>routes agree on the null line
```

The two routes are dual:

```text
canonicalize3-rank1   exact integer algebra, analytic kernel
identify::kernel      finite-difference Jacobian, RREF null space
```

They agree on `ball-root` (nullity 1) and both extend to nullity 2 with a
basis.

---

## 7. The claim anatomy

Every certificate has the same shape: exact gates, a lane, a witness, and a
boundary.

```mermaid
flowchart LR
  subgraph GATES["exact gates (assert_zero)"]
    G1["congruence<br/>Pᵀ G P = D'"]
    G2["det<br/>det P = expected"]
    G3["inertia<br/>(n+, n−, n0)"]
    G4["annihilation<br/>G·vi = 0"]
    G5["independence<br/>v1, v2, v3"]
  end

  G1 --> CERT["sealed certificate"]
  G2 --> CERT
  G3 --> CERT
  G4 --> CERT
  G5 --> CERT

  CERT --> LANE["lane: I/U8/Bool"]
  CERT --> WIT["witness: payload + artifact hashes"]
  CERT --> DNP["does_not_prove:<br/>the boundary"]
```

The important discipline:

- a claim is admissible only if a gate produced it;
- a composition is not certified by inheriting child verdicts;
- a chain re-runs the children and gates its own claims;
- `parity.exact` is emission parity, not rounding-free float evaluation.

---

## 8. Where the pieces live

```text
canonicalization.asm            P and D' from G (valid 1×1 pivot)
symmetric-pivoting.asm          pivot search over six permutations
block-pivot-zero-diag.asm       zero-diagonal 2×2 block
canonicalize3-rank1.asm         rank-1 P = [u, v1, v2]
canonicalize3-zero.asm          zero matrix, P = I
kernel-basis.asm                rank + kernel basis for all ranks

CANONICALIZATION.md             the P/D' algorithm and four payloads
SYMMETRIC_PIVOTING.md           the pivot search
BLOCK_PIVOT.md                  the zero-diagonal block and the gap
KERNEL_BASIS.md                 the rank case split
COMPOSITION.md                  nullity-1 chain
RANK_CLASS_COMPOSITION.md       all four chains
CROSS_CHECK_WHISPER.md          2×2 ball vs 3×3 kernel
```

If you only show one picture, show diagram 1. If you show two, add diagram 4:
the left/right duality and the four rank-class compositions are the whole
story.
