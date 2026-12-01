# Forward maps, fibers, and canonical sections

This is the reasoning behind the certificate and claim machinery in
`crates/jotnar-mcp`, and the way the project intends to approach problems that
run backwards. It is a design note, not an API.

## The map

A Jotnar listing is a map `f: X → Y` between typed streams. Forward work is
ordinary: name the space, connect the graph, realize it, gate it. The listing is
the computation; the certificate is what lets you keep it.

## The fiber

For an observation `y`, the **fiber** is the set of inputs that produce it:

```text
f⁻¹(y) = { x : f(x) = y }
```

A renderer, a projection, a quantizer, or a trained model usually has fibers
with more than one element. Depth is not recoverable from a single view; a
quantized value stands for an interval; a sort with ties forgets the tie order.
That is not a defect in the listing. It is a property of the map.

## Section, inverse, retraction

Three different claims get confused, and only one of them is usually available:

| name | law | when it exists |
| --- | --- | --- |
| inverse | `s = f⁻¹` | only when `f` is bijective |
| section | `f(s(y)) = y` | whenever you can *choose* a representative per fiber |
| retraction | `r(f(x)) = x` | only when `f` is injective |

`f(s(y)) = y` is checkable exactly. `s(y) = x` — recovering the original input —
is a retraction, and it fails as soon as the fiber has more than one member. So
"reverse the renderer" is a section, not an inverse, and the honest claim is
about the section law.

A **canonical** section is one chosen by a declared rule: minimal change, a
smoothness prior, a gauge fixing. The rule is the invariant. It is supplied by
the caller, not discovered by the tool.

## What is checkable, and what is not

Checkable:

- `f(s(y)) = y`, exactly or within a declared bound;
- that a candidate is *a* section of the observed `y`;
- which inputs the observation determines (the identifiable set);
- which ops on the path destroyed information.

Not checkable, and therefore never claimed:

- that `s(y)` is the `x` that generated `y`;
- the error of that choice, because there is no reference to measure against.

This is why a reverse does not get its own lane. It is an exact-lane or
acceptance-lane claim with a narrower subject: the section law, not the input.

## Declaring the fiber first

Before authoring a reverse, split the inputs:

| set | status |
| --- | --- |
| determined by the observed outputs | certifiable |
| free, but needed | each one bound by a named assumption |
| unobservable and unneeded | dropped |

A model supplies assumptions for free inputs. That makes a model a source of
priors, not of certified values; every assumption it supplies belongs in
`does_not_prove`. The `identify` tool reports the split and refuses a section or
inverse request over a path with lossy ops, naming the op that destroyed the
information.

## Two lanes

| | exact | acceptance |
| --- | --- | --- |
| kinds | `I`, `U8`, `Bool`, `T2` | `F` |
| gate | interpreter/artifact parity | agreement bounds |
| error | none from the emission | bounded, declared, measured |

*Exact* means the emission added no spurious error. It does not mean the
evaluation was rounding-free: the φ-ladder snaps, the common-exponent mode has a
step, and the fixed-point bridge quantizes. Those are named residuals, carried
in the certificate, not hidden.

The lane is a property of the claim, not of the machine. Choosing a GPU moves
you to acceptance; it does not make the claim weaker or stronger, only different.

## Claims are gates

A claim is a predicate over a produced stream, evaluated by the gate:

- `assert_zero` for an exact law (for example `SUB(U, U0)`);
- `assert_max_abs` for an acceptance law, with the bound predicted before the
  run from the ops in the graph, not chosen after seeing the residual.

A claim that was not evaluated is `not_tested`, never a pass. A bound wide
enough to admit any answer is not a gate.

## Composition does not inherit

A certificate names the listing it covers. It says nothing about a graph that
embeds it, a macro that expands it, or a driver that calls it twice. Composing
certified parts does not produce a certified whole: certify the composition, and
cite the children by hash rather than adopting their verdicts.

## Reversibility and the error budget

A round trip is as exact as its least exact leg. Going out through an
acceptance-realized emitter and back does not recover what the forward pass
lost. Where the inverse is ill-conditioned — a near-singular rotation, a depth
near zero, ties in a sort — the backward error amplifies without a bound, so the
conditioning sweep is part of the claim, not an optional probe.

## What this does not solve

- A general matrix multiply is not exact on a fixed lattice; the dot product
  needs a wider result. Signed permutations are the exact special case.
- Underdetermined inference has no reference, so it has no error bound. It has a
  declared prior and a stated non-identifiability.
- Iteration and search belong to the host. Jotnar adjudicates a candidate; it
  does not search for one.

## Why the shape

There is no processor that evaluates the φ-lattice natively, so the exact lane is
carried by integer-free-of-FPU emission, and GPUs are built for floating point,
so the fast lane is acceptance. The design is a response to hardware, but the
boundary is epistemic: the lane is named, the claim is gated, and the naming and
the gating are the same act.
