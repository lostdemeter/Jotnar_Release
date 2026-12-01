# Standing laws

`scripts/laws.sh` is the repo-level, machine-checkable law gate. A law is one
command with a witness, a boundary, and a negative control. A law that cannot
say no is not a law. A blocked, future, or uncontrolled law is never a pass.

The manifest is `laws/laws.json`; the driver is `laws/run_laws.py`.

```sh
./scripts/laws.sh                 # local laws + negative controls; external blocked
./scripts/laws.sh --list          # id, status, witness, boundary
./scripts/laws.sh --external      # include device laws if the device is present
./scripts/laws.sh --law bounds    # run one law
./scripts/laws.sh --no-self-test  # uncontrolled; required laws fail, exit 1
```

Exit codes: `0` every required law ran and passed and every negative control
rejected its input; `1` a required law failed, was blocked, was uncontrolled, or
a control did not reject; `2` invalid invocation or manifest.

## What the driver enforces

- A `cargo test` law must run at least `min_tests` tests and must not ignore
  any. Libtest exits 0 when a filter matches nothing or a test is `#[ignore]`d;
  the count is the gate.
- `--no-self-test` marks every selected law `uncontrolled`; a required law is
  then a failure. It is not a merge gate.
- The manifest is validated: every `required_ids` entry exists once, is marked
  required, is not `future`, has a real command, a witness, and a falsifier.
  A required `future` law is a manifest error.
- A `requires` tool (for example `glslc`) must be present; otherwise the law is
  `blocked` (and a required blocked law fails).
- An external law is `blocked` unless `--external` is supplied and its
  availability probe succeeds.
- `law-gate-selftest` runs the driver's own negative controls: zero-test
  detection, minimum-test detection, manifest validation, and the
  `--no-self-test` status.

## Laws

| id | required | proves | negative control | boundary |
| --- | --- | --- | --- | --- |
| `registry-docs` | yes | registry count, TSV rows, HTML rows, PDF cover/register, page count agree (`tests/registry_docs.rs`) | drop an HTML row and require rejection | does not rebuild the PDF; committed artifacts must agree |
| `capability-witnesses` | yes | every supported cell runs a bound witness; every refused cell rejects; borrowed/refused/mistyped witnesses are rejected | a borrowed ADD witness for MATMUL and a supported cell citing a refusal must fail | first slice only; Vulkan T2 source lowering is local, device execution is external |
| `capability-drift` | yes | descriptor T2 claims are a subset of the declared sets; every declared Vulkan T2 op has a cell | a synthetic foreign T2/Vulkan cell must be rejected | declared T2 sets only |
| `bounds` | yes | `T2IDX -1` through `GATHER` exits nonzero and writes no output | the test feeds the missing code | one guarded read |
| `lane-width` | yes | lane/width resolve, target mismatch refusal, `rust-step` f32 refusal, T2+F refusal, F32 payload detection | mismatch and `rust-step` controls | locally runnable targets |
| `lane-certificate` | yes | an implicit-F64 payload seals `acceptance`/`F64`, never `exact`; an f32 run seals `F32` with the F32 boundary (`tests/e2e_certify.rs`) | the implicit-F64 adversarial case itself | one rust target |
| `lane-toolchain` | yes | lane records are checked against their own manifest; `integer_exact` over an f64 manifest is a mismatch; empty/absent lane is `not_recorded`; no manifest is a mismatch | false-lane and unrecorded-lane tests | manifest checks, not an artifact re-run |
| `neon-lane` | yes | the f32 NEON lane requires `CONFIG accept f32` and emits a coherent scalar path | NEON without f32 acceptance must refuse | host config gate; device kernels external |
| `generated-artifacts` | yes | TSV/HTML/PDF counts and markers agree; `manual/out` is not dirty | `--corrupt` drops an HTML row | does not rebuild the PDF |
| `law-gate-selftest` | yes | the driver rejects zero tests, too few tests, bad manifests, and uncontrolled runs | each probe runs inside the law | tests the driver, not the subjects |
| `postcheck-no-sealed-pass` | no | not expressible on the current MCP surface | none | `future`, never a pass |
| `vulkan-parity` | no | Vulkan T/T2/F parity, 20 cases | device-only | external; `blocked` unless `--external` and a device |

## Adding a law

1. Add one entry to `laws/laws.json` with `id`, `required`, `external`,
   `witness`, `command`, `falsifier`, `boundary`, and `min_tests` for a cargo
   law.
2. The falsifier must exit 0 only when the gate rejected a corrupted input or a
   specific rejection test ran.
3. Add the id to `required_ids` if it is a merge gate.
4. If the law cannot say no in this environment, mark it `future` or `external`
   and write the boundary. Do not label it a pass.
