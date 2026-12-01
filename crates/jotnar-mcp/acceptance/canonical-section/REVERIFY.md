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
