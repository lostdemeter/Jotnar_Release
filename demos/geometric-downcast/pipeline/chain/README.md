# Composition: the pipeline as a certified chain

The downcast rewrites in `../` are single-listing transformations. This
directory demonstrates the other half of the discipline: a **composition** of
certified children, gated by the chain itself.

Each child is certified normally (`declare` → `certify`). The chain then re-runs
the reference interpreter on the *chained* payload, injects the seam into the
next link's inputs, and evaluates a final claim. It cites the child certificate
hashes but **never inherits a child verdict**.

## Why `link0.Z`

A chain claim is `left == right` (or a bounded `max|Δ|`). There is no literal
zero, so child 0 emits one: `Z = SUB(A, A)`, the canonical zero. The claim is
`link1.R == link0.Z` — a real equality, not a tautology: if the seam residual is
nonzero, the hashes differ and the claim fails.

## The two laws

| chain | child 0 emits | seam | claim |
|---|---|---|---|
| φ-scale fold | `A = X·φ⁵`, `B = X·φ²·φ³`, `Z` | `A,B` → `R = A−B` | `R == Z` |
| φ-block round-trip | `U = upcast(downcast(X))`, `Z` | `U` and the input `X` → `R = U−X` | `R == Z` |

`fold_bad.asm` is the control: it emits `B = X·φ³`, so `A ≠ B`. The same chain
must come back `verdict: fail`. A gate that cannot say no is not a gate.

## Run

```sh
cargo build -p jotnar-mcp --bin jotnar-mcp-v2
python3 demos/geometric-downcast/pipeline/chain/run_chain.py
```

The driver uses `JOTNAR_ROOT` (inferred from the script path) and writes runs to
`target/geometric-chain` (override with `JOTNAR_OUT`). It exits non-zero unless
the positive chains pass **and** the control fails.

## Boundary

The chain re-runs the reference interpreter for each link. The children's
emitted artifacts are cited, not re-run in sequence; that boundary is stated in
the chain certificate's `does_not_prove`.
