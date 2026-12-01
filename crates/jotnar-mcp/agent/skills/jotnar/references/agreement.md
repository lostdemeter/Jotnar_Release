# Agreement

An agreement is a **float claim**, not exactness. Conventional hardware computes
IEEE-754; it cannot reproduce the phi lattice bit-for-bit. So a float output is
gated against an independent reference within declared bounds:

```text
corr >= corr_min
max_abs <= max_abs
mean_abs <= mean_abs
```

The bounds are the claim. A pass means "within these bounds on this payload,"
not "equal."

## Certifying

`jotnar_certify` needs two extra arguments:

```json
"agreement": {
  "OUT": {"corr_min": 0.999, "max_abs": 0.015, "mean_abs": 0.001,
          "label": "torch-float32-baseline"}
},
"reference": {
  "streams": {"OUT": {"kind": "F32", "shape": [1, 518, 518], "data": [...]}}
}
```

- The reference must be independent. Do not use the interpreter's own output as
  the reference; that restates the proposal.
- `targets` should name the float target being claimed (for example `cuda`).
- The gate is `agreement:corr_max_mean`, level `agreement_class`.
- The certificate records the measured values in `stages.agreement` and in
  `witness.trace`.
- `verdict: pass` means the bounds held. It never means bit equality.

## Publishing

`jotnar_publish` refuses a float output with no agreement. The interface carries
it:

```json
{"name": "OUT", "dtype": "F32", "shape": [1, 518, 518],
 "agreement": {"label": "...", "corr_min": 0.999, "max_abs": 0.015,
               "mean_abs": 0.001,
               "measured": {"corr": 0.99972, "max_abs": 0.0145, "mean_abs": 0.00078},
               "pass": true}}
```

The host gate rejects any published interface whose float output has no
agreement.

## Pre-built artifacts

For a graph too large to re-run through the interpreter, use
`jotnar_certify_artifact`. It runs the existing artifact, compares its output
to a raw f32 reference, and writes the same agreement certificate.

The real DAV2-S adapter is the example:

```text
corr 0.999719665   max_abs 1.453e-02   mean_abs 7.770e-04
bounds: corr_min 0.9995, max_abs 0.02, mean_abs 0.001
verdict: pass
```

The certificate states that interpreter parity was **not** run, and that the
claim covers one staged frame. `MIGRATION_CUDA.md` has the full path.

## In a host

```python
from published import hello_f64

out = hello_f64.call(A=[1.5, 2.25], B=[0.5, 1.0, -1.0, 2.0])
print(hello_f64.agreement())                  # declared bounds
print(hello_f64.check_agreement({"OUT": [-1.5, 6.0]}, out))
# {'OUT': {'corr': ..., 'max_abs': ..., 'mean_abs': ..., 'pass': True}}
```

Do not describe an agreement pass as exact, deterministic, or bit-identical.
If the host needs exactness, the computation must be T2 or integer.

## The honest boundary

- one payload, not a property sweep;
- the reference's independence is an assumption, and it is recorded as one;
- the bounds are chosen by the caller, not by the tool;
- a passing agreement does not transfer to inputs outside the payload.
