# Standing laws

`scripts/laws.sh` is the repo-level, machine-checkable law gate. A law is a
command with a witness and a negative control. A law that cannot say no is not a
law, and a blocked or skipped law is never reported as a pass.

The manifest is `laws/laws.json`; the driver is `laws/run_laws.py`.

```sh
./scripts/laws.sh                 # local laws + negative controls; external blocked
./scripts/laws.sh --list          # id, status, witness, boundary
./scripts/laws.sh --external      # include device laws if the device is present
./scripts/laws.sh --law bounds    # run one law
./scripts/laws.sh --no-self-test  # skip negative controls (not a merge gate)
```

Exit codes: `0` every required law ran and passed and every negative control
rejected its input; `1` a required law failed/was blocked or a negative control
did not reject; `2` invalid invocation.

## Status vocabulary

| status | meaning |
| --- | --- |
| `pass` | the command ran and exited 0, and its negative control rejected the corruption |
| `fail` | the command exited nonzero, or the negative control accepted the corruption |
| `blocked` | an external/device law that was not run (never a pass) |
| `future` | a law the current surface cannot express (never a pass) |

## Laws

### `registry-docs` (local, required)

- **Proves:** the registry count, `manual/data/ops.tsv` rows, generated HTML
  rows, PDF cover/register text, and PDF page count agree. Reuses
  `tests/registry_docs.rs`; it does not duplicate the registry test logic.
- **Witness:** `cargo test --test registry_docs`.
- **Negative control:** `laws/checks/generated_artifacts.py --corrupt` drops one
  op row from an HTML copy and requires the check to reject it.
- **Does not prove:** that the PDF was built from this exact HTML at this
  commit; it proves the committed artifacts agree with the register source.
- **Boundary:** generated output must be regenerated from the press, never
  hand-edited.

### `capability-witnesses` (local, required)

- **Proves:** every supported cell in the first capability slice has an
  executable witness; every refused cell rejects its falsifier; a synthetic
  supported cell without a witness is a failure; a witness pointed at the wrong
  op fails.
- **Witness:** `tests/capability_witness.rs` over
  `jotnar::capability::slice_cells()`.
- **Negative control:** the two negative-control tests inside that file.
- **Does not prove:** the full 126 × kinds × targets matrix. The boundary is
  `capability::SLICE_BOUNDARY`: T2/vulkan arithmetic, T2 selection ops on
  interpreter/nonfpu, and F32/F64 for MATMUL/CONV2D/DECONV2D/SOFTMAX/GELU on
  locally runnable targets. Device-only and deferred cells are `unknown`, not
  claimed.

### `bounds` (local, required)

- **Proves:** `T2IDX`'s `-1` sentinel through `GATHER` exits nonzero and writes
  no output instead of reading before the table.
- **Witness:** `tests/nonfpu_t2.rs::nonfpu_t2_gather_refuses_a_missing_code`.
- **Negative control:** the same test feeds the missing code; a guard that read
  before the table would abort it.
- **Does not prove:** that every emitted index/length op is guarded. This is one
  guarded read, named explicitly.

### `lane-width` (local, required)

- **Proves:** `CONFIG lane` and `CONFIG f_width` resolve into a lane/width/target
  record; a target that cannot realize the declared width refuses before
  emission; a float `exact` lane refuses; a certificate with no lane record is
  `not_recorded`, not current; a recorded lane is checked against the emitted
  manifest.
- **Witness:** `tests/lane_width.rs` and the `toolchain::tests` lane checks.
- **Negative control:** the mismatch and historical-certificate tests.
- **Does not prove:** device lane behavior; those are external.

### `generated-artifacts` (local, required)

- **Proves:** the TSV row count, HTML op rows, PDF cover/register markers and
  page count agree, and `manual/out` is clean (no hand-edited generated output).
- **Witness:** `laws/checks/generated_artifacts.py`.
- **Negative control:** `--corrupt` drops an HTML row and requires rejection.
- **Does not prove:** that the press is deterministic byte-for-byte.

### `postcheck-no-sealed-pass` (future, optional)

- **Status:** `future`, never `pass`.
- **Why:** the current MCP surface cannot express "a failed postcheck must not
  leave a sealed pass". This is tied to the MCP resubmission. It is recorded
  here so the gap is visible, not silently treated as covered.

### `vulkan-parity` (external, optional)

- **Proves:** Vulkan T/T2/F parity on 20 cases.
- **Witness:** `scripts/parity_vulkan.py --bin target/release/jotnar`.
- **Availability:** `vulkaninfo` must exist.
- **Status:** `blocked` unless `--external` is supplied and the device is
  present. A blocked device law is never a pass.

## Adding a law

1. Add an entry to `laws/laws.json` with `id`, `required`, `external`,
   `witness`, `command`, `falsifier`, and `boundary`.
2. The falsifier must exit 0 only when the gate rejected a corrupted input.
3. If the law cannot say no in this environment, mark it `future` or `external`
   and write the boundary. Do not label it a pass.
