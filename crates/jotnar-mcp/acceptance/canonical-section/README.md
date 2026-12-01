# Canonical-section acceptance assets

These files accompany `PROMPT.md`. They are test assets, not a certificate.

## Provenance

- T2 planes generated with the MCP `t2_encode` tool, `m_bits = 24`, shape `[6,1]`.
- `seam_pass.json`: six observations, canonical table rows are the same codes in
  reverse order, `IDX = [5,4,3,2,1,0]`, and every selected row has `tau = 1`.
  Therefore `F(tau, bg) = bg` exactly on every row.
- `seam_fail.json`: identical except observation index `2` is changed from the
  code for `1.0` to the code for `1.25`. The residual at index 2 should decode
  to about `-0.25`.

## Expected identify report

For the required listing with inputs

```text
OBS TABLE_TAU TABLE_BG IDX ONE HALF
```

and outputs

```text
RECON CHECK
```

`identify` should report:

- `refused: false`
- `determined`: all six inputs
- `free`, `dropped`, `lossy_ops`: empty

Record `analysis_sha256` as the report identity, but do not use a fixed hash as
the acceptance gate. The acceptance is the determined/free/dropped/lossy
classification; a harmless report-field change should not fail a correct run.

## Expected outcomes

| payload | verdict | certified_negative | claim `section_law` | first nonzero |
| --- | --- | --- | --- | --- |
| `seam_pass.json` | `pass` | `false` | `pass`, `nonzero = 0` | none |
| `seam_fail.json` | `fail` | `true` | `fail`, `nonzero = 1` | index `2`, decoded ≈ `-0.25` |

The failing certificate is a valid result. It must be retained; it is the
evidence that the gate can reject.

`jotnar_certify` exposes `listing_sha256` and `payload_sha256` alongside the
certificate, so a caller does not need to read the run directory to report the
listing identity.

## Input declaration form

The canonical form is `IN NAME AS KIND:GEOM`. The one-name shorthand
`IN NAME KIND:GEOM` is accepted. A missing `AS` in a multi-name declaration is
a loud error, not a set of junk names such as `OBS T2:[6`.

## Lane and rounding disclosure

The pass certificate is exact-lane and `parity.exact: true`, but it is **not**
a rounding-free evaluation. `SUB` and `ADD` are bridge-quantized ops, so the
certificate reports `evaluation.rounding: "bridge_quantized"` and names the
bridge ops. This fixture uses `tau = 1` on every canonical row, so
`0.5 * (1 - tau)` is exactly zero and the blend collapses to `bg`; that is why
the pass is byte-exact. Do not generalize the result to an interior `tau`
payload without re-certifying it.

## Non-vacuity control

The vacuous listing in the prompt (`RECON2 = OBS`) must leave
`TABLE_TAU`, `TABLE_BG`, and `IDX` free. The exact free set for that listing is
`{HALF, IDX, ONE, TABLE_BG, TABLE_TAU}` with `determined = {OBS}`.

## Why the reference listing is not here

The test is whether a fresh developer session can derive the listing and the
declaration through the tool. Shipping the answer next to the prompt would test
copying, not the workflow. The maintainer's reference run is kept outside this
directory.
