# Kernel certification — the exact half, tested rather than asserted

`llm/tools/frame_kernel_certify.py`. Certificate: `kernel_certificate.json`.

The kernel is the reference implementation the pipeline leans on, so it gets property tests, not a
few spot checks. `python llm/tools/frame_kernel_certify.py --n 200000`:

| property | test | result |
|---|---|---|
| differential | `kernel(a,b) == a*b` on 200k random cases, 1–8 digits, zeros allowed inside | **200000/200000** |
| commutativity | `kernel(a,b) == kernel(b,a)`, 20k pairs | 0 failures |
| distributivity | `kernel(a,b+c) == kernel(a,b)+kernel(a,c)`, 20k triples | 0 failures |
| shift | `kernel(10a,b) == 10·kernel(a,b)`, 20k pairs | 0 failures |
| length | exact rate at 1…10 digits, 2000 samples each | **100% at every width** |
| edge cases | 0, 1, 9, 10ᵏ, operands with interior zeros, 10⁹×10⁹ | 13/13 |
| **depth** | parallel prefix-scan form (function composition over the bounded carry domain, Hillis–Steele) vs the sequential scan, 5000 cases | **5000/5000 match** |
| corpus | seed 20261210, n 200000, max digits 8 | sha256 `5142c69c93f9c781…` |

**RESULT: PASS.**

## Why the depth test matters

The claim "the carry is a prefix scan of depth O(log d)" is only useful if it is a *property of the
implementation*, not a slogan. The test builds the scan as a composition of per-position functions
`c ↦ (carry_out, digit)` over the bounded carry domain and folds them with a Hillis–Steele prefix
scan (`⌈log₂ d⌉` rounds), then checks it against the sequential recurrence. It matches exactly.

This is also the module that makes the split real: the network is an approximate multiplier
(`../arithmetic/`), and **this** is what exact looks like — reproducible, width-general, and
checkable without a model in the loop.

## The bug the test caught

The first parallel implementation applied each prefix-composed function to the *running* carry
instead of the *initial* carry, double-counting the prefix. It passed on small cases and failed
421/5000. A property test found it in one run; reading the code had not.

## What this is not

This is not a Jotnar certificate and carries no formal proof. It is a randomized differential and
property test suite over this specific Python implementation. It says the kernel agrees with
arbitrary-precision integer multiplication on 200k cases and satisfies the stated identities up to
the tested widths — which is the standard a reference implementation should meet, and no more.
