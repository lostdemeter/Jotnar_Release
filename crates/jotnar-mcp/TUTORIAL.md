# Jotnar v2 tutorial — one section, one certificate

This is the front door for the v2 MCP. It walks one small problem from a listing
to a sealed certificate. The reference files for the same problem live under
`crates/jotnar-mcp/acceptance/canonical-section/`.

If this file is outside your session's readable workspace, call `jotnar_help`;
it returns the same syntax rules and trust loop from inside the MCP.

The short version:

```text
scope -> numeric_model -> check -> verify -> identify -> declare -> certify
```

`certify` is the deliverable. A pass is not a proof that the listing implements
what you meant; it is a proof that the declared claim survived the gate on the
supplied payload, plus a boundary that says what it did not test.

## When to use this

Use Jotnar for typed dataflow where you need an exact or agreement-gated result
and a certificate that names its boundary. The canonical case is a **section**:
a lossy forward map has no unique inverse, so you choose a representative and
prove that the forward map returns the observation.

```text
F: S -> I
kappa: I -> S
F(kappa(y)) = y
```

`kappa(y) = x` is usually not true and must not be claimed. The section law is
checkable; recovering the original input is a different, stronger claim.

Do not use Jotnar for general programming, glue, GUI, orchestration, or a task
whose answer is "compute it and compare floats."

## The worked example

The forward map is a T2 transmission blend:

```text
F(tau, bg) = 0.5 * (1 - tau) + tau * bg
```

The payload contains observed outputs `OBS`, a host-built canonical table
`TABLE_TAU` / `TABLE_BG`, and a dense index `IDX`. `ONE` and `HALF` are T2
streams because T2 arithmetic does not implicitly broadcast a scalar.

```asm
CONFIG t2 24

IN OBS AS T2:[6,1]
IN TABLE_TAU AS T2:[6,1]
IN TABLE_BG AS T2:[6,1]
IN IDX AS I:[6]
IN ONE AS T2:[6,1]
IN HALF AS T2:[6,1]

TAU = GATHER(TABLE_TAU, IDX)
BG  = GATHER(TABLE_BG, IDX)

D     = SUB(ONE, TAU)
SURF  = MUL(D, HALF)
TRANS = MUL(TAU, BG)
RECON = ADD(SURF, TRANS)

CHECK = SUB(RECON, OBS)
```

The section law is `CHECK == 0`. `RECON` is the recomputed forward value; it is
not claimed separately, so the certificate boundary will say it is gated by
parity only.

## Listing syntax that matters

### Inputs and layouts

The canonical declaration is `IN NAME AS KIND:GEOM`.

```asm
IN OBS AS T2:[6,1]
IN IDX AS I:[6]
```

A single-name shorthand is accepted: `IN OBS T2:[6,1]` or
`IN OBS: T2:[6,1]`. A multi-name declaration still needs `AS`:
`IN A, B AS F:HW`. A missing `AS` is an error, not a set of junk names.

Outputs are implicit on the left of `=`:

```asm
OUT = ADD(A, B)
```

`OUT NAME AS KIND:GEOM` is **not** a declaration; the parser returns a
targeted error pointing at the implicit-output rule. Layouts are declared on
inputs. Shape and axis parameters are bare integer literals, for example
`RESHAPE2(X, 20, 1)`.

`KIND` is `F`, `T`, `I`, `U8`, or `Bool`. `T2` is a **spelling alias** for `T`
plus `CONFIG t2 <bits>`; it is not a second numeric universe. When `CONFIG t2`
is active, `verify` displays resolved `T:GEOM` layouts as `T2:GEOM` so the
listing and the report agree. Internally the engine stores the representation as
`T` plus the mantissa plane.

### Expressions and names

Calls nest. The assembler expands the inner call into a synthetic temporary, so
one line can read like the math:

```asm
OUT = DIV(SUB(A, B), C)
```

`CONST NAME = 1.0`, `LET NAME = OTHER`, and a bare `NAME = OTHER` expand
textually at parse time. They add no stream kind. A constant is a scalar
argument, not an implicit broadcast: elementwise ops still require matching
stream layouts.

For a typed T2 constant, use `CONST NAME AS T2:[M,N] = value`. This emits a
real `T2CONST` stream of the declared shape, not a scalar substitution, and it
requires `CONFIG t2`. `CONST NAME AS T2 = value` is the `[1,1]` form.

For code-level table selection, `T2IDX(OUT, CODES)` returns one flat dense
index per T2 element. `CODES` is an `I` table of packed T2 codes. Use
`GATHER(TABLE, IDX)` to select the canonical row. A code that is not in the
table returns `-1`; `GATHER` refuses a negative index, so the table must cover
the codes the claim will exercise.

`SELECT(mask, A, B)` copies all four T2 planes exactly, so a T2 branch keeps its
residual. `GT(A, B)` compares T2 values numerically (`negative < zero <
positive`) and returns an integer `0/1` mask (`I:*`). The comparison is exact
within the phi-ladder integer model; when the bridge-scale comparison ties, the
larger exponent is treated as larger, which is a deterministic tie-break.

There is no separate `CANON` op. `T2IDX` + `GATHER` already covers dense
code-level selection; a `CANON` would only duplicate that seam.

A bare alias also adds no instruction; it is not a stream. If you need a
declared output that is a real stream, use an identity op such as `RESHAPE2`,
or name the input directly. This matters for non-vacuity controls: a control
that copies an input through an alias is not the same graph as one that copies
it through an instruction.

Aliases and constants must use a fresh name. Rebinding a declared input or a
prior output is refused, and names beginning with `__` are reserved for
generated temporaries. A later instruction output also cannot reuse an alias or
constant name: the textual substitution would otherwise replace it.

### T2 rules

- State `CONFIG t2 <m_bits>` before a T2 listing.
- `T2:` is accepted in `IN` declarations and `DEF` formals/returns. A `DEF`
  formal that uses `T2:` also requires `CONFIG t2`.
- T2 arithmetic is exact on the four integer planes `(s, e, m, z)`.
- `parity.exact: true` means the emitted artifact added no spurious error on the
  payload. It does **not** mean the evaluation was rounding-free.
- `ADD`/`SUB` are `bridge_quantized`; `MUL` and `GATHER` are `lattice_closed`.
  The certificate's `evaluation` block reports both.
- A T2 stream must not pass through an op that is not in the T2 capability set.
  `explain {mnemonic, kind:"T2", target:"nonfpu"}` is the authority.

## The trust loop

### 1. Scope

```text
jotnar_scope {verdict:"jotnar", shape:"section"}
```

V2 requires a shape: `map`, `section`, `retraction`, or `inference`. The response
also carries `mcp_variant: "v2"`. If that field is missing or says something
else, stop; you are on the wrong server.

### 2. Numeric model

```text
jotnar_numeric_model {}
```

Confirm T2, `m_bits = 24`, exact lane, and the supported T2 op set. The model
card also states the scale contract and the `bridge_f` caveat.

### 3. Capability

```text
jotnar_explain {mnemonic:"GATHER", kind:"T2", target:"nonfpu"}
```

Call `explain` for any op whose kind/target support is not obvious. One call is
usually enough; the certificate reports the graph's residual classes.

### 4. Assemble and verify

```text
jotnar_check  {listing}
jotnar_verify {listing, target:"nonfpu"}
```

Required in the response: `ok: true`, `errors: []`, `representation: "T2"`, and
a resolved layout for every stream that matters. If `UNKNOWN` remains, read
`unresolved` and `resolved_note`; a partial ratio is not a pass.

### 5. Identify the fiber

```text
jotnar_identify {listing, intent:"section", outputs:["RECON","CHECK"]}
```

This is the non-vacuity gate. For the real listing, all six inputs must be
`determined`, with `free`, `dropped`, and `lossy_ops` empty. A listing that
copies `OBS` into `RECON` leaves the table and index in `free`; that is the
control that catches "it uses the table" as a claim rather than a fact.

### 6. Declare

```text
jotnar_declare {
  shape:"section",
  invariant:"F(kappa(y)) = y on the declared canonical table",
  claims:["section_law"],
  identify:<the full report from identify>,
  identify_sha256:<its analysis_sha256>
}
```

A reverse shape requires the **full** report, not only a hash. The declaration
hash returned by `declare` is what `certify` reconciles. Do not edit the report
afterward.

### 7. Certify the pass

```text
jotnar_certify {
  name:"canonical-section-pass",
  listing,
  outputs:["RECON","CHECK"],
  payload_path:".../seam_pass.json",
  targets:["nonfpu"],
  declaration:<from declare>,
  declaration_sha256:<from declare>,
  claims:[{id:"section_law", stream:"CHECK", predicate:"assert_zero"}]
}
```

Read the response, not just `ok`:

- `verdict: "pass"`, `verify: "PASS"`
- `stages.parity.exact: true`
- `evaluation.rounding` and `evaluation.bridge_ops`
- claim row: `status`, `nonzero`, `total`
- `listing_sha256` and `payload_sha256`

### 8. Certify the negative

Run the same declaration and claim against a payload with one observation
perturbed. A declared claim that fails is a **certified negative**, not a tool
error:

```text
ok: false
stage: "declaration"
verdict: "fail"
certified_negative: true
claim.status: "fail"
claim.nonzero: 1
claim.first_nonzero: {index: 2, decoded: -0.2500000005533339, ...}
```

Keep the certificate. A gate that cannot say no is not a gate.

### 9. Re-check the claims

```text
jotnar_verify_claims {certificate:"runs/<name>/certificate.json"}
```

`verify_claims` uses `ok` for "re-evaluation completed". Read `verdict`: the
pass certificate must re-evaluate to `pass`; the negative must re-evaluate to
`fail`, with no stored/measured mismatch.

## Reading the certificate

The certificate is a claim plus its boundary.

- `verdict`: `pass`, `fail`, or `bottom`. `bottom` is never a pass.
- `gate.can_say_no` must be true.
- `does_not_prove` is required; an empty boundary is an overclaim.
- `falsifiers` and `nulls` are controls, not decoration.
- `parity.exact` is emission parity, not a rounding-free evaluation.
- `evaluation.rounding` and `bridge_ops` say what the exactness actually means.
- Unclaimed outputs appear in the `boundary` block automatically.

If you cannot produce a certificate, say so and mark the claim unverified. Do
not substitute a method that merely looks correct.

## Error guide

| symptom | meaning | next call |
| --- | --- | --- |
| `missing 'shape'` | v2 needs the problem shape | `scope` with `map`/`section`/`retraction`/`inference` |
| `unknown mnemonic` | the op is not in the registry | `ops` / `explain`; do not invent one |
| `bad IN name` | missing `AS` or a malformed name | `IN NAME AS KIND:GEOM` |
| `T2: layout needs CONFIG t2` | the representation was not opted in | add `CONFIG t2 <m_bits>` |
| `layout conflict` | one `$VAR` bound to two layouts | make the shapes agree or name the reshape |
| `T2: no non-FPU reference` | unsupported op on T2 | `explain` the op; choose a supported op or report the refusal |
| `declared claim ... is 'fail'` | the gate rejected the claim | keep the negative certificate; do not widen the claim |
| `declaration.identify is required` | reverse declared without a fiber | run `identify` and pass the full report |

## Where to go next

- `crates/jotnar-mcp/V2.md` — protocol and declaration rules.
- `crates/jotnar-mcp/acceptance/canonical-section/PROMPT.md` — the full
  acceptance test, with a pass and a certified negative.
- `crates/jotnar-mcp/references/` — layouts, numeric model, certificates,
  agreement, and mnemonics.
- `manual/` — the language manual.

The rule that keeps the tool honest:

> A claim is admissible only if a gate produced it. If a gate cannot say no, it
> is not a gate.
