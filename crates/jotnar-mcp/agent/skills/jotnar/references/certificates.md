# Certificates

`jotnar_certify` writes `runs/<name>/certificate.json` and re-verifies it with
`jotnar-lab`. A certificate is a claim plus its boundary.

## Three independent fields

| field | values | meaning |
| --- | --- | --- |
| `outcome` | `solved`, `refused`, `blocked`, `not_tested` | what the process did |
| `verdict` | `pass`, `fail`, `bottom` | what the gate decided |
| `status` | `current`, `stale`, `historical`, `blocked`, `superseded` | whether this is a current claim |

`bottom` means the gate could not decide. It is never a pass.

## Required shape

- `proves` — the positive claim (derived from stages and claims, never authored);
- `does_not_prove` — the boundary (an empty list is an overclaim);
- `assumptions` — what the claim relies on;
- `gate.can_say_no` — must be `true`;
- `falsifiers` — at least one row; `not_caught: true` is honest, not fatal;
- `nulls` — at least one control; `not_tested` is allowed but is not a pass;
- `artifacts` — paths and SHA-256 hashes, not just names.

## Claims

A claim-bearing certificate also carries `claims[]`, `assertions`, and
`boundary`. Each claim is a predicate over a stream and is re-evaluated
independently of its stored status. `status` is `pass`, `fail`, or
`not_tested`; a `fail` forces `verdict: fail`, a `not_tested` forces
`verdict: bottom`. Unclaimed output streams are listed in `boundary` and in
`does_not_prove` automatically. See `claims.md`.

Predicates: `assert_zero` (exact) and `assert_max_abs` (acceptance, requires
`bound` + `bound_source`). A bound must be predicted before the run; if
`derivation.bridge_ops` is present it must match the graph. A bounded pass is
never described as exact.

## Toolchain identity

Every new certificate carries `toolchain` and a hash-checked `toolchain.json`:
upstream commit, mnemonic-registry hash/count, MCP version, and applied-ops
ledger hash/count. `jotnar-mcp --verify-toolchain <cert>` compares it to the
running binary. A mismatch means the certificate was produced by different
numeric semantics; it is historical, not a claim about this toolchain.

The claim fields sit outside the sealed `jotnar-lab` core, so they are bound by
`space.hashes.claims.json` and a hash-checked `claims.json` artifact. The
inline array is compared by value to that artifact. `jotnar-mcp
--verify-claims <certificate.json>` checks both and re-reads `parity.out.*`,
not the stored status.

## Evaluation

Every certificate carries an `evaluation` object and a hash-checked
`evaluation.json`. It names the arithmetic class of the graph:

```json
{"lane": "T2", "rounding": "bridge_quantized",
 "bridge_ops": ["ADD", "SUB"], "lattice_closed_ops": ["MUL"],
 "parity_exact": true,
 "rule": "parity-exact means the emission added no spurious error; it does not mean the evaluation was rounding-free."}
```

`ADD`, `SUB`, `DIV`, `MATMUL`, and the transcendentals are bridge-quantized;
`MUL`, `CONCAT`, `SLICE`, `RESHAPE`, and the integer lane are lattice-closed.
A certificate with an `ADD` is not claiming the same thing as one with only
`MUL`. When the listing sets `CONFIG common_e E`, `evaluation.common_e` is `E`
and `evaluation.common_exponent_range` records the wider `[0,2)` range; the
exactness claim is then conditional on every operand sharing `E`.

## Chains

A chain certificate has `chain_schema: "jotnar.chain"` plus `links`, `seams`,
`claims`, and `assertions`, and a hash-checked `chain.json`. It cites child
certificate SHA-256s and copies the children into `children/<i>/`.

- A child verdict is **cited, not inherited**. The chain's own claims are
  evaluated on the chained payload.
- `links[i].inputs` maps an input to a reference like `link0.P`; that is the
  seam. The injected value is recorded with its kind, shape, and exact hash.
- Final claims are `assert_zero` or `assert_max_abs` over references such as
  `link1.U` and `link0.input.U`.
- The child emitted artifacts are not re-run in sequence; the chain executes
  the reference interpreter. That boundary is in `does_not_prove`.
- `jotnar-mcp --verify-chain <cert>` re-runs from the child copies.

## How to read a run

1. `verify` must be `PASS` (or `REFUSED (valid)`). `FAIL (certified negative)`
   is a valid negative result, not a pass.
2. `stages.parity.exact` is `true` only for exact kinds (`I`, `U8`, `Bool`,
   `T2`) whose emitted non-FPU bytes match the interpreter exactly. This is
   **emission parity**, not a rounding-free evaluation; read `evaluation` for
   the bridge-quantized ops in the graph.
3. For float outputs, read `stages.agreement`. `pass: true` means the measured
   `corr`/`max_abs`/`mean_abs` are within the declared bounds. It does **not**
   mean bit equality.
4. `stages.falsifier` must be `caught`; `not_caught` means the gate could not
   reject a wrong output.
5. `stages.null` must be `pass`; `not_tested` weakens the claim and must be
   repeated in `unknowns`.
6. For each `claims[]` row, `status: pass` is a claim; `fail` is a certified
   negative; `not_tested` is not a pass. `assertions.not_run` must be empty for
   a pass.

## The rule

> If the gate cannot say no, it is not a gate.

When you cannot produce a certificate, say so and mark the claim unverified.
A refusal is a result. A blocked run is not a pass.
