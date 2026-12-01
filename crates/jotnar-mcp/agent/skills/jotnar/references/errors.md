# Errors and repairs

Jotnar refuses loudly. Every message below is a real assembler diagnostic.
The repair is always structural: change the listing, never the meaning.

| diagnostic | cause | repair |
| --- | --- | --- |
| `line N: unknown mnemonic: FOO (known: 105 ops)` | invented or misspelled op | `jotnar_ops` with a filter, then `jotnar_explain` |
| `line N: FOO wants 2 args, got 1` | wrong arity | `jotnar_explain FOO`; add the missing stream |
| `line N: FOO produces 1, got 2 outs` | wrong LHS count | one output per line unless the op says otherwise |
| `line N: FOO: input stream 'x' not defined yet` | use-before-def | define `x` earlier, or reorder the listing |
| `line N: duplicate IN x` | declared twice | declare each input once |
| `layout conflict: $A is F:HW, got F:CH` | one `$VAR` bound to two layouts | fix the geometry names, or split into two ops |
| `layout mismatch: want F:HW, got I:HW` | kind disagrees with the signature | use the right kind of op, or declare the stream correctly |
| `layout kind mismatch: want I:*, got F:*` | integer op on a float stream | use the float op, or keep the data integer |
| `IMPORT cannot read ...` | missing module | pass the module in `--stdlib`, or inline it |
| `CALL of unknown DEF 'x'` | macro not defined before use | `DEF` before `CALL` |
| `Rust build failed` / `T refused` | target subset | choose a target that supports the kinds, or refuse the claim |
| `frozen T (no m plane) is not publishable yet; use T2` | T without the mantissa plane | add `CONFIG t2 M` and supply `m` |
| `publish supports I64 and T2 streams in this slice` | unsupported dtype at the seam | keep the published data exact, or extend the binding |
| `T2 stream needs planes ['m']` | host passed a list to a T2 input | pass `{s,e,m,z}` |
| `T2: no reference for ARGMAX` | not certifiable | use a different reduction or host sort |
| `capability preflight: X not available` | op/kind/target mismatch | `jotnar_explain` with `kind` and `target`; restructure or change target |
| scale saturation | values exceed `m_acc`/`m_cov` | raise the scale or keep values in range |
| `bridge_f` did not improve precision | it is not a precision knob | use `CONFIG t2 M` and the T2 ops |
| `m_bits` mismatch | payload and listing disagree | match `CONFIG t2` and the payload `m_bits` |
| `output 'X' is F64 and has no agreement` | a bare float claim | certify with an `agreement` block |
| `'agreement' requires 'reference'` | bounds without a reference | supply independent reference outputs |
| `agreement: 'X' is not a float stream` | agreement on an exact kind | use parity/exactness for `I`/`T2` |
| `agreement: reference is missing 'X'` | reference does not cover the output | add the output to the reference |
| `constant 'X' passed as 'Y'` | a cached handle used for the wrong stream | pass the handle for that stream |
| `reference is N bytes, expected M` | reference shape disagrees with `shape` | check the output shape |
| `manifest has no shape for input 'X'` | manifest is incomplete | rebuild the artifact or supply a complete manifest |
| `serve input 'X' is not in manifest inputs` | serve block and inputs disagree | fix the manifest |
| `artifact exited with ...` | target/toolchain or GPU failure | inspect stderr; do not claim a pass |
| `unknown stream 'X'` | not declared in the interface | check `describe()` |
| `emitted T2 planes do not decode to [...]` | plane lengths or `m_bits` disagree | check the shape and `CONFIG t2` |
| `nonfpu ... exited with ...` | emitted program rejected payload | payload shapes/kinds do not match the declaration |

## Rules

- Do not "fix" a diagnostic by changing the payload to hide it.
- Do not hand-write target code to work around a refusal.
- If two stages disagree (for example the interpreter runs but an emitted
  target refuses), that disagreement is the finding. Report it.
- If `jotnar_certify` returns `ok: false`, nothing was certified. Do not
  describe the run as a success.
