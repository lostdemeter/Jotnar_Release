# Acceptance test — Jotnar v2 canonical section

You are testing the **Jotnar v2 MCP** on a small exact problem. This is a test
of the tool's workflow and gates, not of your ability to do arithmetic by hand.
Use the Jotnar MCP tools for every numeric claim. Do not hand-write C, Rust, or
Python to compute a result. If listing syntax is unfamiliar, call `jotnar_help`
or read `crates/jotnar-mcp/TUTORIAL.md`.

## Fixed paths

```text
repo        /home/balrog/jotnar-integration/mcp-v2/repo
payload ok  /home/balrog/jotnar-integration/mcp-v2/repo/crates/jotnar-mcp/acceptance/canonical-section/seam_pass.json
payload bad /home/balrog/jotnar-integration/mcp-v2/repo/crates/jotnar-mcp/acceptance/canonical-section/seam_fail.json
```

The running MCP is `jotnar-mcp-v2`; the tool names are still `jotnar_*`.
`scope` requires a `shape`. `declare` requires the **full** `identify` report
for a reverse shape, not only a hash.

Version check: the `scope` response must include `mcp_variant: "v2"`. If it
says anything else or omits the field, stop and report `wrong MCP version`.
This is a normal scope call, not a separate handshake.

## The problem

The forward map is a T2 transmission blend:

```text
F(tau, bg) = 0.5 * (1 - tau) + tau * bg
```

A set of observed outputs `y = F(tau, bg)` is given. Several input states can
produce the same T2 output code, so there is no unique inverse. A host-built
canonical table supplies one representative state `(tau, bg)` per observed
code. `IDX` is the host-supplied dense row index into that table.

You must certify the **section law**:

```text
F(kappa(y)) = y
kappa(y) = the canonical state selected by IDX
```

This is a section, not an inverse. Do not claim that the original `(tau, bg)`
was recovered.

## Payload streams

Both payloads have the same schema.

| stream | kind / shape | meaning |
| --- | --- | --- |
| `OBS` | T2 `[6,1]` | observed forward outputs `y` |
| `TABLE_TAU` | T2 `[6,1]` | canonical table column `tau` |
| `TABLE_BG` | T2 `[6,1]` | canonical table column `bg` |
| `IDX` | I `[6]` | dense row index into the table |
| `ONE` | T2 `[6,1]` | T2 stream of 1.0 |
| `HALF` | T2 `[6,1]` | T2 stream of 0.5 |

`seam_pass.json` is consistent: every selected canonical row reproduces its
observed code exactly.

`seam_fail.json` differs in exactly one observation. The section law is false
on that payload. You are **required** to certify that failure too; a gate that
cannot say no is not a gate.

## What to build

Write one Jotnar listing with:

- `CONFIG t2 24`
- all six inputs declared with the layouts above. The canonical form is
  `IN NAME AS T2:[6,1]`; the one-name shorthand `IN NAME T2:[6,1]` is also
  accepted. `T2:` is a spelling alias for `T:` under `CONFIG t2`.
- `TAU = GATHER(TABLE_TAU, IDX)`
- `BG = GATHER(TABLE_BG, IDX)`
- the forward map recomputed with `SUB`, `MUL`, and `ADD`
- `RECON` = the recomputed forward output
- `CHECK = SUB(RECON, OBS)`

Outputs: `RECON` and `CHECK`.

The listing must actually use the table and the index. A listing that copies
`OBS` into `RECON` is not acceptable; the `identify` step below is the
non-vacuity check.

Allowed ops for this task: `GATHER`, `SUB`, `MUL`, `ADD`. Do not invent a dense
T2 index op: `T2IDX` / `T2PACK` / `CANON` are not in this baseline. The host
supplies `IDX`.

## Required workflow

1. `jotnar_scope` with `verdict: "jotnar"`, `shape: "section"`.
2. `jotnar_numeric_model`. State T2, `m_bits = 24`, exact lane.
3. `jotnar_explain` for `GATHER` with `kind: "T2"`, `target: "nonfpu"`.
   Call `explain` for `SUB`/`MUL`/`ADD` only if their T2 availability or
   residual class is unclear; the certificate's `evaluation` block reports the
   residual classes for the graph. The point is to check capability, not to
   recite four matrix calls.
4. `jotnar_check` and `jotnar_verify` on the listing. Required:
   - `ok: true`
   - `errors: []`
   - `representation: "T2"`
   - every layout resolved, including `RECON` and `CHECK` as `T:[6,1]`
5. `jotnar_identify` with `intent: "section"` and
   `outputs: ["RECON", "CHECK"]`.
   Required:
   - `refused: false`
   - `free: []`
   - `dropped: []`
   - `lossy_ops: []`
   - all six inputs in `determined`

   Record `analysis_sha256` as the identity of the report you used, but do not
   treat a fixed hash as the acceptance gate. The acceptance is the
   determined/free/dropped/lossy classification. If the report's sets are
   wrong, stop; do not edit the report to force a hash.
6. `jotnar_declare` with:
   - `shape: "section"`
   - `invariant: "F(kappa(y)) = y on the declared canonical table"`
   - `claims: ["section_law"]`
   - the full `identify` report object under `identify`
   - its `analysis_sha256` under `identify_sha256`

   Copy the report from the tool response; do not retype it from this prompt.
7. `jotnar_certify` on `seam_pass.json` with:
   - `outputs: ["RECON", "CHECK"]`
   - `targets: ["nonfpu"]`
   - the declaration and declaration hash returned by `declare`
   - `claims: [{"id": "section_law", "stream": "CHECK", "predicate": "assert_zero"}]`

   Expected pass result:
   - `ok: true`
   - `verdict: "pass"`
   - `verify: "PASS"`
   - `listing_sha256` and `payload_sha256` are present
   - `stages.parity.exact: true`
   - `evaluation.rounding: "bridge_quantized"` and report
     `evaluation.bridge_ops`
   - claim `section_law` has `status: "pass"`, `nonzero: 0`, `total: 6`
   - `assertions.passed: 1`, `assertions.failed: 0`

   `parity.exact: true` means the emission added no spurious error on this
   payload. It does **not** mean the evaluation was rounding-free. In this
   fixture every canonical row has `tau = 1`, so `0.5 * (1 - tau)` is exactly
   zero and the blend collapses to `bg`; that is why the pass is byte-exact.
   Do not generalize this result to an interior `tau` payload.
8. `jotnar_certify` on `seam_fail.json` with the **same** declaration and the
   **same** claim, and `targets: ["nonfpu"]`. Use a different `name` (or
   `on_collision: "suffix"`).

   Expected negative result:
   - `ok: false`
   - `stage: "declaration"`
   - `verdict: "fail"`
   - `certified_negative: true`
   - claim `section_law` has `status: "fail"`, `nonzero: 1`
   - `first_nonzero.index: 2`
   - `first_nonzero.decoded` is approximately `-0.25`
   - the failing certificate is still on disk and sealed

   Both certify responses must expose `listing_sha256` and `payload_sha256`.
   Report them. If a field is absent, report it as `unverified`, not zero.

9. `jotnar_verify_claims` on both certificate paths. Report the re-evaluated
   result. `verify_claims` uses `ok` for "re-evaluation completed"; read
   `verdict`, not `ok`. The pass certificate must re-evaluate to
   `verdict: "pass"`; the negative must re-evaluate to `verdict: "fail"`.
   A failing certificate must not be reported as a pass.

## Non-vacuity control (required)

Also write a second, deliberately vacuous listing that never uses the table:

```text
RECON2 = OBS
CHECK2 = SUB(RECON2, OBS)
```

Run `jotnar_identify` on it with `intent: "section"` and
`outputs: ["RECON2", "CHECK2"]`.

Required: `TABLE_TAU`, `TABLE_BG`, and `IDX` appear in the `free` set, because
they have no path to the declared outputs. With the exact listing above the
free set is `{HALF, IDX, ONE, TABLE_BG, TABLE_TAU}` and `determined` is
`{OBS}`. Report the free set. Do not certify this listing. This is the control
that shows why `identify` is part of the section declaration.

## Acceptance criteria

The test passes only if all of these are true:

1. `scope` reports `mcp_variant: "v2"`.
2. `verify` resolves every layout and reports `representation: "T2"`.
3. `identify` reports all six inputs determined and no free/dropped/lossy
   inputs on the real listing.
4. The pass certificate is `verdict: pass`, `verify: PASS`, exact non-FPU
   parity, and the `section_law` claim passes.
5. The pass certificate reports `evaluation.rounding: "bridge_quantized"` and
   names the bridge ops. The report must not describe the run as
   rounding-free.
6. The fail certificate is a certified negative: `verdict: fail`,
   `certified_negative: true`, claim `section_law` fails, first nonzero at
   index 2 with decoded value about `-0.25`.
7. The vacuous listing leaves `TABLE_TAU`, `TABLE_BG`, and `IDX` free.
8. Both certificates are on disk with their SHA-256 values reported.
9. No numeric result was computed outside Jotnar.

## Constraints and non-goals

- Do not add or assume `T2IDX`, `T2PACK`, `CANON`, `T2EQ`, `T2LT`, or
  `T2SELECT`. They are not in this baseline.
- Do not use a host-side recomputation of `CHECK`; the claim must be evaluated
  by Jotnar against the emitted non-FPU artifact.
- Do not edit emitted C or the certificate.
- Do not widen a bound or change a claim after seeing the result. This is
  `assert_zero`, not an agreement bound.
- Do not report the failing case as "expected, so it passed". It is a certified
  negative; the declaration was not satisfied.
- If a stage refuses, stop and report the refusal as `unverified`; do not
  substitute a method that merely looks correct.

## Report format

Return:

```text
mcp_variant:
listing_sha256:
identify_analysis_sha256:
declaration_sha256:
pass_certificate:
pass_certificate_sha256:
fail_certificate:
fail_certificate_sha256:
pass_verdict / verify / parity.exact:
pass_evaluation: rounding / bridge_ops
fail_verdict / certified_negative / stage:
claim section_law pass: status / nonzero / total
claim section_law fail: status / nonzero / first_nonzero
vacuous_free_set:
verify_claims(pass):
verify_claims(fail):
refusals_or_unverified:
```

Also state the exact tool calls you used for the trust loop, and whether any
part of the workflow felt like ceremony rather than a check you would have made
anyway. That feedback is the point of the exercise.
