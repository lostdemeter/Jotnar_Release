# Geometric downcast pipeline — first slice

`jotnar downcast` applies a **declared, lane-qualified rewrite** to a listing,
the compiler-side counterpart of `jotnar fusion`. The plan names the rewrite;
the tool re-assembles the reduced listing and writes a provenance sidecar. It is
the first buildable slice of `docs/GEOMETRIC_PIPELINE.md`.

## φ-scale moment (exact)

```sh
jotnar downcast phi_chain.asm --plan phi_chain.plan.json --out /tmp/phi_chain.reduced.asm
jotnar check /tmp/phi_chain.reduced.asm
jotnar run /tmp/phi_chain.reduced.asm --payload phi_chain.payload.json --outputs Y2
```

Reduces `MUL(MUL(X,K2),K3)` to `MUL(X,K5)` and drops the intermediate — exact on
the φ-lattice because the exponents add (`φ²·φ³ = φ⁵`).

## φ-block round-trip (exact on the declared subspace)

```sh
jotnar downcast roundtrip.asm --plan roundtrip.plan.json --out /tmp/roundtrip.reduced.asm
jotnar run /tmp/roundtrip.reduced.asm --payload roundtrip.payload.json --outputs R
```

Reduces `SUB(GATHER(GATHER(X)),X)` to `SUB(X,X)` and drops the GATHER chain.
`R` is the canonical zero on the declared piecewise-constant subspace.

## Lanes / gates

- **phi_scale** — exact on the φ-lattice (order additivity). Safe unconditionally.
- **roundtrip_elide** — exact **only on the declared subspace**; the plan asserts
  it. Off the subspace the round-trip is not the identity.
- **precompose** — implemented too (`MATMUL(MATMUL(X,R),W) → MATMUL(X,RW)`);
  exact in the integer lane, an agreement rewrite in float. Re-gate by lane.

The provenance sidecar records each group's `lane`; the caller re-assembles and
**re-certifies** (never inherit a child verdict). The reduced text must assemble
or the pass fails.
