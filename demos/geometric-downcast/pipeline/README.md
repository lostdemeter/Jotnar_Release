# Geometric downcast pipeline — first slice

`jotnar downcast` applies a **declared, lane-qualified rewrite** to a listing,
the compiler-side counterpart of `jotnar fusion`. The plan names the rewrite;
the tool re-assembles the reduced listing, writes a provenance sidecar, and can
**gate** the rewrite on a payload. It is the first buildable slice of
`docs/GEOMETRIC_DOWNCAST.md` (§2/§3).

The pass is a *proposal*, not a certificate: each group names a precondition the
rewriter cannot check from the listing alone. A group is only a claim after a
gate.

## φ-scale moment (exact, given `C = A·B`)

```sh
jotnar downcast phi_chain.asm --plan phi_chain.plan.json \
  --out /tmp/phi_chain.reduced.asm --provenance /tmp/phi_chain.prov.json \
  --payload phi_chain.payload.json
```

Reduces `MUL(MUL(X,K2),K3)` to `MUL(X,K5)` and drops the intermediate. This is
exact **provided `C = A·B`** on the φ-lattice; `C` is plan-supplied and the
rewriter checks the *shape*, not the constant. The gate checks it on the
payload: `--payload` runs the original and the reduced listing and requires byte
parity (`max|Δ| = 0`). A wrong `c` fails the gate with a non-zero exit and
nothing written.

## φ-block round-trip (exact only on the declared subspace)

```sh
jotnar downcast roundtrip.asm --plan roundtrip.plan.json \
  --out /tmp/roundtrip.reduced.asm --provenance /tmp/roundtrip.prov.json \
  --payload roundtrip.payload.json
```

Reduces `SUB(GATHER(GATHER(X)),X)` to `SUB(X,X)` and drops the GATHER chain.
The tool **checks** that `D = GATHER(X, ..)` and `U = GATHER(D, ..)` really are
the select/broadcast chain (an `ADD` chain is refused), but the declared
subspace — `X` piecewise-constant on the 3:5 φ blocks — is a plan precondition.
On an off-subspace payload the gate refuses the rewrite (`R` is not zero).

## Lanes and the gate

- `lane` is **required** and validated: unknown strings are refused.
  `phi_scale`/`roundtrip_elide` are `exact` only; `precompose` is `acceptance`
  (or `exact` only with a payload gate).
- `exact` ⇒ byte parity of the output planes. `acceptance` ⇒
  `max|Δ| ≤ bound` with matching shapes, and the bound is declared in the plan
  (`bound` + `bound_source`) or via `--bound`.
- Gate outputs are the plan's list **plus** every stream the original listing
  leaves unconsumed. `--outputs` only *adds* streams; it cannot narrow the gate
  past the rewritten stream.
- Provenance records `gate`, `verified`, source/plan/reduced `sha256` (including
  the plan file hash), the protected outputs, and each group's precondition (and
  the subspace condition).
- Protected outputs default to the plan's `outputs` **plus** every stream the
  original listing leaves unconsumed, so a plan cannot silently drop one.
- Matching is order-sensitive: `MUL(K2, X)` does not match `MUL(X, K2)`.

## Composition: a certified chain

`chain/` certifies two children per law and gates the composition with
`certify_chain`: child 0 emits both routes (or the downcast/upcast pair) plus a
canonical zero `Z = SUB(A,A)`; child 1 forms the seam residual `R = A−B`; the
claim is `link1.R == link0.Z`. The φ-scale law and the round-trip seam pass, and
a control (`B = X·φ³`) fails, so the gate can say no.

```sh
python3 chain/run_chain.py     # needs target/{debug,release}/jotnar-mcp-v2
```

## Whole-graph precompose (`--opt 2`)

`precompose/` folds `OP(OP(X,R),W)` to `OP(X,R·W)` with the weight values from
the payload. `IMATMUL` is exact and byte-parity gated; `MATMUL`/`MATMUL_F16` are
acceptance rewrites that require a declared `--precompose-bound`. The pass prunes
the dead `R`/`W` inputs and writes the extended payload that the reduced artifact
expects. See `precompose/README.md`.

`qwen/` ties in the rank: a real Qwen2.5-1.5B layer-14 activation set and `q_proj`
slice, a rank chosen from the measured neighbour margin, then the fold and the
emitted C artifact. See `qwen/README.md`.

## `downcast` plan rewrite: `precompose`

The plan-driven `jotnar downcast` also has a `precompose` group
(`MATMUL(MATMUL(X,R),W) → MATMUL(X,RW)`), where `RW` is **supplied by the plan**.
That is a trusted-plan rewrite, not a value fold: use `lane: "acceptance"` with a
declared bound, or `lane: "exact"` plus `--payload`. The optimizer's
`precompose/` pass above is the one that computes `RW` from the payload.
