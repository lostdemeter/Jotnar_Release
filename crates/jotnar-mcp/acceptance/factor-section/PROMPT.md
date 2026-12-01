# Acceptance test — T2 canonical section of a factor map

You are testing **Jotnar v2** on a problem in the class it claims: an exact,
many-to-one T2 map where the deliverable is a **canonical section**, not an
inverse.

This prompt states the problem and the acceptance parameters. It does **not**
give the listing, the claim structure, or the tool sequence. The v2 trust loop
and listing syntax are documented in:

```text
/home/balrog/jotnar-integration/mcp-v2/repo/crates/jotnar-mcp/TUTORIAL.md
```

If that path is outside your readable workspace, call `jotnar_help`; it returns
the listing syntax and the trust loop from inside the MCP.

Use the Jotnar MCP tools for every numeric claim. Do not hand-write C, Rust, or
Python to compute a result.

## Fixed paths

```text
repo        /home/balrog/jotnar-integration/mcp-v2/repo
payload ok  /home/balrog/jotnar-integration/mcp-v2/repo/crates/jotnar-mcp/acceptance/factor-section/seam_pass.json
payload bad /home/balrog/jotnar-integration/mcp-v2/repo/crates/jotnar-mcp/acceptance/factor-section/seam_fail.json
```

## The map

The forward map is a T2 factor-GELU:

```text
F(a, b) = GELU(a * b)
```

using the T2 registry `GELU` on the T2 product.

The canonical table was built from a 36-state grid. That grid produced **20
distinct output codes**, with fibers of size 1 to 3. The payload gives:

| stream | kind / shape | meaning |
| --- | --- | --- |
| `OBS` | T2 `[20,1]` | the 20 distinct observed output codes |
| `TABLE_A` | T2 `[20,1]` | canonical representative `a` for each observed code |
| `TABLE_B` | T2 `[20,1]` | canonical representative `b` for each observed code |
| `IDX` | I `[20]` | dense row index into the canonical table |

The table is host-built data, not a hint about the listing. Its rows are in a
different order from `OBS`; `IDX` is the mapping you must honor.

## The claim

The section law is:

```text
F(kappa(y)) = y
kappa(y) = the canonical state selected by IDX
```

This is a section, not an inverse. Do not claim that the original `(a, b)` was
recovered. The original state is not uniquely determined: the 36-state grid
collapsed to 20 output codes.

The deliverable is a **declaration-bound, claim-gated certificate**, not a
number typed into the chat.

## Acceptance parameters

You choose the listing and the claim structure. The result is accepted only if
all of the following hold.

### Server and representation

- `scope` reports `mcp_variant: "v2"`.
- `verify` reports `representation: "T2"`, no errors, and no unresolved
  layouts that matter.
- The certificate lane is T2 with `m_bits = 24`.

### Non-vacuity

- `identify` on the real listing reports `refused: false`, `free: []`,
  `dropped: []`, `lossy_ops: []`, and all four inputs (`OBS`, `TABLE_A`,
  `TABLE_B`, `IDX`) in `determined`.
- A deliberately vacuous control that copies `OBS` instead of using the table
  must leave `TABLE_A`, `TABLE_B`, and `IDX` in `free`. Report the free set.
  Do not certify the control. A bare alias is textual and does not create a
  stream; use a real identity op if you want the copied stream to appear as an
  output.

### Pass certificate

On `seam_pass.json`:

```text
verdict: pass
verify: PASS
parity.exact: true
claim on the zero residual: status pass, nonzero 0, total 20
evaluation.rounding: bridge_quantized
evaluation.bridge_ops: reported
listing_sha256: present
payload_sha256: present
```

### Certified negative

On `seam_fail.json`, using the same declaration and the same claim:

```text
verdict: fail
certified_negative: true
stage: declaration
claim on the zero residual: status fail, nonzero 1, total 20
first_nonzero.index: 0
first_nonzero.decoded: approximately -0.09265138720007729
```

The failing certificate must be sealed and retained. A gate that cannot say no
is not a gate.

### Claim re-check

`verify_claims` on both certificates:

- the pass certificate re-evaluates to `verdict: "pass"`, no mismatches;
- the negative re-evaluates to `verdict: "fail"`, no mismatches.

Remember that `verify_claims` uses `ok` for "re-evaluation completed"; read
`verdict`.

## Constraints

- Do not add or assume `T2IDX`, `T2PACK`, `CANON`, `T2EQ`, `T2LT`, or
  `T2SELECT`. They are not in this baseline.
- Use the supplied canonical table and index. Do not rebuild the table.
- Do not compute the residual outside Jotnar. The claim must be evaluated
  against the emitted non-FPU artifact.
- Do not edit emitted C or the certificate.
- Do not widen a claim or change it after seeing the result.
- Do not report the negative as "expected, so it passed". The declaration was
  not satisfied.
- If a stage refuses, stop and report the refusal as `unverified`; do not
  substitute a method that merely looks correct.

## Report format

Return:

```text
mcp_variant:
listing_sha256:
payload_sha256 pass:
payload_sha256 fail:
identify_analysis_sha256:
declaration_sha256:
pass_certificate:
pass_certificate_sha256:
fail_certificate:
fail_certificate_sha256:
pass_verdict / verify / parity.exact:
pass_evaluation: rounding / bridge_ops
pass_claim: status / nonzero / total
fail_verdict / certified_negative / stage:
fail_claim: status / nonzero / first_nonzero
vacuous_free_set:
verify_claims(pass):
verify_claims(fail):
refusals_or_unverified:
```

Also state the exact tool calls you used, and whether any part of the workflow
felt like ceremony rather than a check you would have made anyway. That
feedback is the point of the exercise.
