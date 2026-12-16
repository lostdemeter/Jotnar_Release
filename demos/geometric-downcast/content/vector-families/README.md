# Vector and field families — the data foundation for L2 and L4

L2's second half (a type-aware metric beats a scalar) is untestable on the current actuator because
selection saturates at lr 1e-6: there is no contract that costs real learning, so there is no
task-progress tradeoff to measure. L4 needs families with per-cell power. Both want the same thing:
exact integer kernels that the base model neither already solves nor cannot solve at all.

The candidates are the primitives a 2D field theory is written in, so a later Maxwell-style test and
this foundation share machinery instead of being two piles.

| family | question | exact kernel |
|---|---|---|
| `dot2` | u · v | `a*c + b*d` |
| `det2` | determinant of 2×2 / z of u × v | `a*d - b*c` |
| `div2` | divergence of `F = (a*x+b*y, c*x+d*y)` | `a + d` |
| `curl2z` | z-component of curl of the same field | `c - b` |
| `grad2d` | gradient dotted with a vector, `V = a*x+b*y` | `a*c + b*d` |
| `ceil_ctrl` | hours and minutes to minutes (harness control) | `h*60 + m` |
| `det3` | determinant of a 3×3 (floor control) | six terms |

`grad2d` deliberately shares `dot2`'s kernel and expression. It differs only in surface, so the pair
measures whether the physics dressing is free at fixed kernel.

## v1 is INVALID and is not interpreted

The first run (`--draw probe`, expression contract only) failed its own pre-registered control:
`ceil_ctrl >= 0.95` came out at Mistral 0.60 and Qwen 0.883, and Mistral had 60/60 parse failures on
`div2`, `grad2d` and `det3`. Under P58 that makes the probe invalid, so the candidate accuracies
(`dot2` 0.333, `det2` 0.050, …) are **not** results. The artifacts are kept here:
`vecprobe_*_probe_*.json`, `vecprobe_*.txt`.

Raw-completion capture (`vecdiag_*.txt`) showed both causes were mine, not the models':

- **Mistral formalises symbolically instead of substituting.** It writes
  `u[0]*v[0] + u[1]*v[1]`, `divergence(F)`, `determinant(...)`, `directional_derivative(...)`. The
  exact evaluator cannot run any of those, so they scored as parse failures. The prompt had not
  forbidden variables or function calls.
- **`grad2d` was ambiguous.** "Directional derivative along (c, d)" conventionally means along the
  *unit* vector, so the normalised reading is correct and the kernel's unnormalised dot is not.
  Qwen tried to normalise — which is the right instinct. This was a defect in the question.
- **`det2` w2 invited "0".** For 2D vectors the z-component of the cross product was not stated as
  embedded in 3D, and Qwen answered 0. Partly a real conceptual error, partly provoked wording.

This is the control doing its job: the probe refused to produce a difficulty ranking from a broken
instrument, and the failure named the defect.

## v2 pre-registration

v2 keeps P55–P58 and their thresholds unchanged, repairs only the instrument, and adds P59. It runs on
a **fresh draw** (seeds 11000) that no earlier run has seen; the v1 draw (7000) is retired and the
`reserve` draw (9000) stays untouched for a later training arm.

- `expr` contract: "using only the given numbers (no variable names, no function calls)".
- `grad2d` asks for `grad V` dotted with the vector — same kernel, unambiguous.
- `det2` w2 states the 3D embedding with `z = 0`.
- both contracts run on the same items.

| prediction | claim | falsifier |
|---|---|---|
| P55 | some of {dot2, det2, div2, curl2z} has `acc_expr` in 0.10–0.90 on Mistral | all ≥ 0.95 or all ≤ 0.05 |
| P56 | `dot2` > `curl2z` and `dot2` > `div2` on both models | either operator ≥ `dot2` |
| P57 | \|`grad2d` − `dot2`\| ≥ 0.10 on at least one model | < 0.10 on both |
| P58 | `ceil_ctrl` ≥ 0.95 and `det3` ≤ 0.50, else INVALID | either control fails |
| P59 | every family with `acc_int` ≥ 0.50 has `acc_int − acc_expr` ≤ 0.30 | any such family below 0.70·`acc_int` |

P59 is the measurable form of the project's central division of labour. If a family is computable but
not formalisable, the model can answer the integer but cannot emit the expression that an exact kernel
would run — and that family cannot carry the exactness lane no matter how accurate the integer path is.

## Reproduce

```
python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw probe \
    --contracts expr --run-tag vec-probe          # v1 (INVALID; duplicate only)
python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw probe \
    --n-per-wording 5 --dump-raw 2 --run-tag diag  # raw-completion diagnosis
python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw v2 \
    --contracts expr,int --run-tag vec-v2
python llm/tools/frame_vector_family_probe.py --model qwen25-7b-instruct --draw v2 \
    --contracts expr,int --run-tag vec-v2
```

## What this does not establish

- The families are *candidate* inventory. Until P55 passes on the fresh draw there is no family with
  measured headroom, and L2's metric claim stays blocked.
- Integer kernels only. These are the primitives of a 2D field theory, not that theory; a Maxwell test
  would add composition, and composition is what the reverse-direction work already showed must be
  re-gated rather than inherited.
- `acc_int` is not a capability statement in the project's sense: it is the model computing, which is
  the thing the architecture is meant to avoid. It is measured only as the denominator of P59.
- One block per model, greedy decode, small models. Selection is acceptance; no certificate applies.
