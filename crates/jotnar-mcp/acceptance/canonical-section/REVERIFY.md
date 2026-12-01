# Re-verification — canonical-section test, round 2

This note is for the developer session that ran the first acceptance test.
Four changes came directly from your feedback. Please re-run `PROMPT.md` and
check these specific points.

## 1. No hard-coded identify hash as an acceptance gate

Removed. `analysis_sha256` is now recorded as the identity of the report you
used, but the acceptance condition is the classification:

```text
refused: false
free: []
dropped: []
lossy_ops: []
all six inputs determined
```

A harmless report-field change no longer fails a correct run. The prompt no
longer gives you an expected hash to match.

## 2. The version handshake is now a real field

The separate `scope`-without-shape probe is gone. A normal `scope` call now
returns:

```json
"mcp_variant": "v2",
"mcp_version": "0.1.0"
```

The prompt says to stop if `mcp_variant` is not `"v2"`. The `initialize`
response also reports `serverInfo.variant: "v2"` and
`serverInfo.implementation: "jotnar-mcp-v2"`.

## 3. Fewer ritual capability calls

The prompt now requires one `explain` for `GATHER` on T2/nonfpu. It says to
call `explain` for `SUB`/`MUL`/`ADD` only if their availability or residual
class is unclear, and points at the certificate's `evaluation` block for the
graph's residual classes.

## 4. Rounding disclosure is explicit

The pass result now requires:

```text
evaluation.rounding: "bridge_quantized"
evaluation.bridge_ops: [...]
```

The prompt and README state that `parity.exact: true` is emission parity, not
a rounding-free evaluation, and that this fixture's `tau = 1` rows make the
blend collapse. The result must not be generalized to an interior-`tau`
payload.

## What did not change

- The section law and the full `identify` report in `declare`.
- The certified negative on `seam_fail.json`.
- The vacuous-listing control.
- The `assert_zero` claim and `verify_claims` re-check.

## Re-run checklist

```text
[ ] scope returns mcp_variant: "v2"
[ ] no separate scope-without-shape probe
[ ] identify classification is the acceptance check, not a fixed hash
[ ] at most one required explain call (GATHER)
[ ] pass certificate reports evaluation.rounding: "bridge_quantized"
[ ] pass certificate is not described as rounding-free
[ ] fail certificate is still a sealed certified negative at index 2
[ ] vacuous listing still leaves TABLE_TAU / TABLE_BG / IDX free
```

Report the same fields as before, plus `mcp_variant` and
`pass_evaluation: rounding / bridge_ops`.

## Commits

- `e54bb52` — `declare` accepts the full `identify` report; claim failure is a
  structured negative.
- `cf14783` — acceptance prompt and payloads.
- The round-2 commit on `mcp-v2` — `mcp_variant`, no fixed-hash gate, reduced
  explain ritual, and the rounding disclosure.

## Round 3 — verifier friction

Two more changes came from the re-verification report.

### Input declaration spelling

The canonical form is still `IN NAME AS KIND:GEOM`. The one-name shorthand
`IN NAME KIND:GEOM` (and `IN NAME: KIND:GEOM`) is now accepted. A missing `AS`
in a multi-name declaration is a loud error that names the `AS` form; it no
longer creates junk names such as `OBS T2:[6` and `1]`.

Re-verify:

```text
[ ] `IN OBS AS T2:[6,1]` still assembles
[ ] `IN OBS T2:[6,1]` assembles the same single input
[ ] `IN A, B F:HW` is refused with the `IN NAME AS KIND:GEOM` hint
```

### Listing identity is exposed

`jotnar_certify` now returns `listing_sha256` and `payload_sha256` directly.
A verifier with no filesystem access can report the listing identity without
reading `runs/`.

Re-verify:

```text
[ ] pass certify returns listing_sha256 and payload_sha256
[ ] fail certify returns listing_sha256 and payload_sha256
[ ] report the hashes; do not report an absent field as zero
```

The section-law outcomes, the certified negative, and the vacuous control are
unchanged.

## Round 3 verification result

Verified independently on 2026-12-01 against the redeployed v2 server.

```text
mcp_variant: v2
listing_sha256: 587c69a69ac4243ed5c0e55a4e4bf06e67c3f6030dd887647022b6832bb48dfc
payload_sha256 pass: ac136ef48c501e6e020f80f4e8951a10d7b2c336c61666f2c763d2f7c889c5e1
payload_sha256 fail: 7be53710b1350c8a5d50c0f7a7b3a188460da448abed063249464badb7f3dc11
pass_certificate_sha256: a70d30e172b225cb8e28bc37a088ca7ddbb6d6fb356e8eade8ca241de4efdcbb
fail_certificate_sha256: 0104b51f0df6a6a7d2d57f318eb60a005c8fc773383b04ea76c04c778d748a77
pass: verdict pass / verify PASS / parity.exact true / claim 0 of 6
fail: verdict fail / certified_negative true / claim 1 of 6 / index 2 / decoded -0.2500000005533339
vacuous free set: {HALF, IDX, ONE, TABLE_BG, TABLE_TAU}
```

The round-3 checks passed:

- `IN OBS T2:[6,1]` and `IN OBS: T2:[6,1]` assemble as one input.
- `IN A, B F:HW` is refused and names the canonical `IN NAME AS KIND:GEOM` form.
- Both certify responses expose `listing_sha256` and `payload_sha256`.
- The pass/fail section-law behavior and the vacuous control are unchanged.

No acceptance gate was refused or left unverified.

## Round 4 verification result

Verified independently on 2026-12-01 after the T2 naming polish.

```text
representation: T2
resolved: 13/13
unresolved: []
layout_note: resolved T layouts are displayed as T2 because CONFIG t2 is active;
             the engine stores them as T plus the mantissa plane
layouts: every T stream -> T2:[6,1] ; IDX -> I:[6]
T: leaks: none
```

The pass/fail gates were unchanged:

```text
pass: verdict pass / verify PASS / parity.exact true / claim 0 of 6
      rounding bridge_quantized / bridge_ops [ADD,SUB]
fail: verdict fail / certified_negative true / stage declaration / claim 1 of 6
      first_nonzero index 2 / decoded -0.2500000005533339
listing_sha256: 587c69a69ac4243ed5c0e55a4e4bf06e67c3f6030dd887647022b6832bb48dfc
payload pass:   ac136ef48c501e6e020f80f4e8951a10d7b2c336c61666f2c763d2f7c889c5e1
payload fail:   7be53710b1350c8a5d50c0f7a7b3a188460da448abed063249464badb7f3dc11
```

The verifier could not read `TUTORIAL.md` because its workspace denies
`external_directory`; that is an environment boundary, not a gate failure.

The first round-4 certificates recorded toolchain `a3e7e5c` because the binary
was built just before the polish commit. The server was rebuilt from `0626faf`
and post-commit runs now record:

```text
jotnar_commit: 0626fafca777
pass: verdict pass / verify PASS / parity.exact true / claim 0 of 6
      certificate sha256 9d70eeec789dd7489889eaf855938762a195d719d77f94ff42a8ff8a28f7b1d5
fail: verdict fail / certified_negative true / stage declaration / claim 1 of 6
      first_nonzero index 2 / decoded -0.2500000005533339
      certificate sha256 b196525597dfe80e7d8c7364b04ff9bfede8ab04f6390de9fb10cfa480dceafc
```

No acceptance gate was refused or left unverified.
