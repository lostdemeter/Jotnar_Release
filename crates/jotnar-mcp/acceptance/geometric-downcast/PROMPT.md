# Acceptance test — Jotnar v2 geometric downcast

You are testing the **Jotnar v2 MCP** on an exact φ-lattice downcast/upcast
round-trip. Use the MCP tools for every numeric claim; do not hand-compute.

## Fixed paths (relative to the repository root)

```text
listing     demos/geometric-downcast/phi_block_roundtrip.asm
payload ok  crates/jotnar-mcp/acceptance/geometric-downcast/roundtrip_ok.json
payload off crates/jotnar-mcp/acceptance/geometric-downcast/roundtrip_off.json
```

## What to prove

The listing computes `R = upcast(downcast(X)) − X`. On the declared subspace
(`X` piecewise-constant on the 3:5 φ blocks) `R` is the canonical zero. Off that
subspace `R` is nonzero.

Note: `verify` may report the `GATHER` outputs `D`/`U` as `UNKNOWN`
(dynamic-output shape inference is conservative). `check` must pass and
`run`/`certify` resolve the values at parity; use those for the claim.

## Steps

1. `scope` with shape `map`; confirm `mcp_variant: "v2"`.
2. `declare` with claim `roundtrip_exact` on stream `R`; invariant: the φ-block
   downcast/upcast round-trip is the exact identity on the declared
   piecewise-constant subspace.
3. `certify` the **ok** payload: `assert_zero` on `R` → pass.
4. `certify` the **off** payload: `assert_zero` on `R` → certified negative
   (the zero-gate is refused; record `first_nonzero`).

## Report

- the two certificate verdicts and hashes;
- `first_nonzero` for the off payload;
- one sentence on why the off case is a certified negative, not a tool error.
