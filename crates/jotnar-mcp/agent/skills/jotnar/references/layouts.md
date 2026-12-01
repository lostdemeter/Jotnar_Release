# Layouts

A stream's layout is `KIND:GEOM`.

| part | meaning |
| --- | --- |
| `KIND` | `F` (float), `T` (triple), `I` (integer) |
| `GEOM` | a shape token, or a symbolic name such as `HW`, `SCALAR` |

Declare an input's layout with `AS`:

```asm
IN N2 AS F:HW
IN RES AS F:HW
IN W1 AS F:HW
```

Undeclared integer streams are inferred as `I:*` when produced by an op.
Undeclared inputs stay `UNKNOWN` until an op's signature binds them.

## Signature patterns

An op's registry signature is one pattern per input and per output.

| pattern | matches |
| --- | --- |
| `*` | anything; binds nothing |
| `$VAR` | a whole layout string; unifies across the instruction |
| `$VAR^T` | the transpose-derived form of `$VAR` |
| `KIND:GEOM` | exactly that layout |
| `KIND:*` | that kind, any geometry (for example `I:*`) |

Unification is per instruction. The same `$VAR` must resolve to one layout; a
second, different resolution is a `layout conflict` and is an error.

The transpose form is how a shared operand is checked: if `$A` binds to
`F:HW`, then `$A^T` expects `F:HW^T`.

## What `verify` reports

```json
{"ok": true, "resolved": 5, "total": 9, "errors": [], "layouts": {...}}
```

`resolved/total` counts patterns that actually bound. A listing with undeclared
inputs can legitimately report `5/9` with zero errors: the remaining four are
`UNKNOWN`, not failures. **Read `errors`, not the ratio.**

## Rules of thumb

- Declare layouts for every input whose geometry matters.
- Prefer `I:*` for exact integer dataflow when geometry is free.
- Do not invent geometry names; reuse a name (`HW`, `N`, `C`) to force the
  rows to agree.
- If a shape changes, make that a named op (`RESHAPE`, `TRANSPOSE`), not an
  implicit assumption.
