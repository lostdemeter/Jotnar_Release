# Factor-section session record

This records the first independent developer run and the polish that followed.

## First run — accepted

The session developer chose its own listing and claim; the gates passed.

```text
mcp_variant: v2
listing_sha256: 0651272f6c7fe87d67d7b59b6ad2e0bfc0318c05ee58e6b5dc07c6061eb679ee
payload pass:   af90ba2cc9af524a1560dd5d345f20260331b91e0fd776dd26844cd4e5d400a6
payload fail:   7706f1bfea431f1b5d5a4f3b8019314a04f9814c6d57f10e81d7e2d62348e31a
identify:       d67e4170beab91bed063591305a1af948d8570f41da833e70db209697098f301
declaration:    7df6e179ecc229ff2a8f9b80b5cd157722dfced98e7b80174a7a606f13fe8327
pass cert:      80b75def0e4919d8c61be0fbd02c8cdd264394b82d49bcd2d05ee32764de1ffb
fail cert:      4cb41687ac257c2055c0154855f841dcb8f7d985b73b9a5a9829ff9861865a05

pass: verdict pass / verify PASS / parity.exact true / claim 0 of 20
      rounding bridge_quantized / bridge_ops [GELU, SUB]
fail: verdict fail / certified_negative true / stage declaration / claim 1 of 20
      first_nonzero index 0 / decoded -0.09265138720007729
vacuous free set: [IDX, TABLE_A, TABLE_B]; determined [OBS]
verify_claims: pass -> pass, fail -> fail, mismatches []
```

The session used `GATHER`, `MUL`, `GELU`, and `SUB`; the exact choice was its
own. The certificate boundary correctly left the recomputed output unclaimed.

## Feedback that led to the polish

1. The session's file sandbox denied `TUTORIAL.md`, the payload files, and the
   skill references. The payloads were reachable through `payload_path`, but
   listing syntax had to be reverse-engineered.
2. `OUT NAME AS KIND:GEOM` failed with only "unparseable"; outputs are implicit
   on the left of `=`.
3. A bare alias (`RES = OBS`) adds no instruction, so the copied input is not a
   stream; this was surprising for the vacuity control.
4. Shape/axis literals such as `RESHAPE2(X, 20, 1)` worked but were not
   documented.

## Round-2 polish

- `jotnar_help` is now a tool-accessible front door. It returns input syntax,
  implicit outputs, nested calls, constants/aliases, literals, T2 spelling, the
  trust loop, and acceptance paths. A session with no readable workspace can
  use it.
- `OUT NAME AS KIND:GEOM` now returns a targeted error naming the implicit
  output rule and the input `AS` form.
- `TUTORIAL.md`, `jotnar_help`, and the acceptance prompts document that a bare
  alias is textual and not a stream, and that shape/axis parameters are bare
  integers.
- The canonical-section and factor-section prompts point at `jotnar_help` as a
  fallback when the tutorial file is unreadable.

## Re-check

```text
[ ] jotnar_help returns the syntax and trust loop
[ ] OUT RES AS ... is refused with the implicit-output hint
[ ] bare alias and bare-integer literal rules are documented
[ ] factor-section pass/fail gates unchanged
[ ] vacuous control still leaves TABLE_A / TABLE_B / IDX free
```

The reference listing remains outside this directory; the first run's listing
was the session's own.

## Round-2 delta verification

The same session verified all four polish items and re-ran the gates.

```text
jotnar_help:        inputs, implicit outputs, nested calls, CONST/LET/alias,
                    bare-integer literals, T2 spelling, trust loop, acceptance paths
OUT RES AS ...:     targeted error naming the implicit-output rule and IN ... AS
alias/literal docs: present in help and TUTORIAL.md
pass:               verdict pass / verify PASS / parity.exact true / claim 0/20
                    rounding bridge_quantized / bridge_ops [GELU, SUB]
fail:               certified_negative true / stage declaration / claim 1/20
                    first_nonzero index 0 / decoded -0.09265138720007729
identify:           all four inputs determined; free/dropped/lossy empty
control:            determined [OBS]; free [IDX, TABLE_A, TABLE_B]
verify_claims:      pass -> pass, fail -> fail, mismatches []
```

The session's round-2 certificates were produced at toolchain `c2fc488`.
After the final cosmetic help-text fix, the server was rebuilt at `7c51fda`
and re-certified:

```text
jotnar_commit: 7c51fda1f147
pass cert:     17f17f2e4f804b68a15bc958ee02bbfe58884b05fc413fe31b41cb840d357e1c
fail cert:     38063178d6d6a5922a5a9a5832329f27f86adc5477d8f4b4cb74b914e22dcf62
```

The final help text now says the parser returns a targeted error, not an
"unparseable" one.

File-read denial (`external_directory`) remains an environment boundary, not a
gate failure. With `jotnar_help` in the tool surface, the syntax is available
without reading a file. A deploy invalidates prior seals by design; re-certify
against the current toolchain before treating an old certificate as current.
No gate was refused or left unverified.
