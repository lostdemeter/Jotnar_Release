# Claims and assertions

A claim is a predicate over a produced stream. It is evaluated by the gate and
it can fail the certificate. Two predicates:

- `assert_zero` — exact lane: every element is exactly zero.
- `assert_max_abs` — acceptance: every element is within a declared bound.

> A gate that cannot say no is not a gate. An assertion that was not evaluated
> is `not_tested`, never a pass.

## Request

`jotnar_certify` accepts a `claims` array. A claim's `stream` is added to the
gated outputs automatically, so it is emitted and parity-checked.

```json
"claims": [
  {
    "id": "section_law",
    "stream": "CHECK",
    "predicate": "assert_zero",
    "expected": 0,
    "subject": "U == U0 after unproject then reproject"
  }
]
```

- `id` — stable name; default `claim_<i>`.
- `stream` — the produced stream the predicate reads.
- `predicate` — `assert_zero` or `assert_max_abs`.
- `expected` — documentation; `assert_zero` expects zero.
- `subject` — a human note. It is not part of the gate.

`assert_max_abs` requires a bound and its source:

```json
{
  "id": "roundtrip_bound",
  "stream": "CHECK",
  "predicate": "assert_max_abs",
  "bound": 6.247,
  "bound_source": "13 bridge-op occurrences x rung_rel 0.0009403 x scale 511",
  "derivation": {"bridge_ops": 13, "rung_rel": 0.0009403, "scale": 511.0}
}
```

The bound must be predicted **before** the run. A bound fitted to the measured
residual is refused by the schema: `bound_source` is required, and if
`derivation.bridge_ops` is present it must equal the listing's bridge-op
occurrence count. A worst-case bound from the op count is a claim; a bound
chosen after seeing the residual is not.

`proves` prose is **refused**. Pass a claim, not a sentence.

## Certificate

A claim-bearing certificate carries three extra top-level keys. They are
outside the sealed `jotnar-lab` core, so they are bound by
`space.hashes.claims.json` and a hash-checked `claims.json` artifact. Do not
edit them without resealing. The inline `claims` array is compared by value to
the `claims.json` artifact, whose file hash the lab verifies.

```json
"claims": [
  {"id": "section_law", "stream": "CHECK", "predicate": "assert_zero",
   "status": "pass", "gate": "assert_zero", "can_say_no": true,
   "evaluated_against": "nonfpu", "total": 4, "nonzero": 0,
   "first_nonzero": null}
],
"assertions": {
  "declared": 1, "evaluated": 1, "passed": 1, "failed": 0, "not_tested": 0,
  "ran": ["section_law"], "not_run": [], "evaluated_against": "nonfpu"
},
"boundary": {
  "derived": true,
  "claimed_streams": ["CHECK"],
  "unclaimed_streams": [],
  "statements": []
}
```

`status` is `pass`, `fail`, or `not_tested`. A `fail` forces `verdict: fail`
even when parity passes. A `not_tested` forces `verdict: bottom` (and
`outcome: not_tested`). Neither is ever a pass.

Streams not named by a claim are listed in `boundary.unclaimed_streams` and in
`does_not_prove` automatically. An unclaimed stream with an empty boundary is
refused (`boundary is empty ... refusing to seal an overclaim`).

## Verify independently

```text
jotnar-mcp --verify-claims runs/<name>/certificate.json
```

Exit `0` all claims pass; `2` a consistent certified negative; `1` a mismatch,
a missing claim file, a hash mismatch, or any `not_tested`. The verifier
re-reads the artifact output files (`parity.out.*`), not the stored status.

`scripts/verify-certificates.sh` runs this for every certificate that has a
`claims` key, so the drift gate re-evaluates claims too.

## Passing example

`runs/assert_section_i64/` — an exact integer section:

```text
Y   = IADD(X, ONE)
X2  = ISUB(Y, ONE)
CHECK = ISUB(X2, X)
```

`assert_zero(CHECK)` passes on the non-FPU artifact (0 of 4 nonzero),
`verdict: pass`, `CLAIMS-PASS`.

## Failing example: `j2_roundtrip_t2`

`runs/j2_roundtrip_t2/` adds `CHECK = SUB(U, U0)` and claims
`assert_zero(CHECK)`. The claim is evaluated on the non-FPU artifact:

```text
section_law: fail — 4 of 8 elements nonzero, first at index 1
decoded 6.0916595468777976e-05 (T2 residual, planes e=22441, m=0, z=0)
verdict: fail
verify: FAIL (certified negative)
```

This is not a tool failure. `U` does not come back exactly equal to `U0` on
this lattice artifact. The residual is isolated seam by seam, each check
relative to its own input so upstream error cancels:

| Seam | Run | Result |
| --- | --- | --- |
| translation | `seam1_translation` | **fail** 4/8 |
| focal scale | `seam2_scale` | **pass** 0/8 |
| rotation | `seam3_rotation` | **fail** 17/24 |

The first failing leg is translation: `ADD(CX, SUB(U0, CX))` loses absolute
precision on the log-φ lattice. The rotation also loses, but at `8.57e-08`.
The scale leg is exact on this payload. `m=0` in the residual means a clean
one-rung event, not accumulated drift.

This is a property of the **realization**, not of the geometric map. The
section law `f ∘ r = id` can be exact as a statement about the map while the
artifact cannot witness it exactly. At pixel scale the residual is about
`1.2e-7` relative; a bounded claim is legitimate only if the bound is predicted
from the bridge-op count before the run, never fitted afterwards.

The certificate records the distinction in `evaluation`:

```json
{"lane": "T2", "rounding": "bridge_quantized",
 "bridge_ops": ["ADD", "SUB"],
 "lattice_closed_ops": [],
 "rule": "parity-exact means the emission added no spurious error; it does not mean the evaluation was rounding-free."}
```

`ADD`, `SUB`, `DIV`, `MATMUL`, and the transcendentals are bridge-quantized;
`MUL`, `CONCAT`, `SLICE`, `RESHAPE`, and the integer lane are lattice-closed.
`ops` / `explain` report `residual_class` per op.

## Bounded example: `j2_roundtrip_t2_bounded`

The exact claim fails on the general camera round trip, but a predicted bound
holds. `runs/j2_roundtrip_t2_bounded/` uses the same listing and payload as
`j2_roundtrip_t2`, with:

```text
bound = 13 bridge-op occurrences × rung_rel(0.0009403) × scale(511) = 6.247
measured max_abs = 6.0916595468777976e-05
status: pass
```

The derivation is recorded and its `bridge_ops` count is checked against the
graph. The bound is the worst case before the run, not a tolerance widened
after it. The certificate also states that an `assert_max_abs` pass is an
acceptance bound, not exact equality.

## What the probes showed

- **Centered frame:** hoisting `+CX/−CX` out of the listing drops the residual
  from `6.09e-05` to ~`7e-06`. Centered + identity rotation + zero eye is
  exactly zero. The translation wrap is a formulation artifact.
- **Signed-permutation rotation:** `MATMUL` with entries `0, ±1` is exactly
  zero (0/24). General `R` fails because the dot product is canonicalized at
  the final encode, not because the lowering wastes a rung.
- **Width sweep:** the residual shrinks with `bridge_f` and `M` but does not
  vanish (M=28/f=48, re-encoded: translation `2.3e-07`, rotation
  `4.4e-08`). A wider bridge is not a fix; exactness needs a common-exponent
  result that does not canonicalize between the inverse pair.
- **Exact case available today:** `runs/assert_section_exact_centered` passes
  exactly for centered coordinates, camera at the origin, axis-aligned
  (signed-permutation) rotation.
- **B1a — exact ADD/SUB at a common exponent:** `runs/b1_translation_common`
  uses `CONFIG common_e E` with inputs encoded at `E`; `SUB` then `ADD` is
  exactly zero (0/8) and the nonfpu artifact parities. The mode uses the wider
  `[0,2)` mantissa range and refuses out-of-range operands/results. It is
  ADD/SUB only; general `MATMUL` still canonicalizes.

## The rule

> A claim is admissible only if a gate produced it. If the gate cannot say no,
> it is not a gate.
