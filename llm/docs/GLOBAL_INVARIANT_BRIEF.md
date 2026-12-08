# The global invariant problem — a brief for a certified FPGA lane

Status: research brief. Nothing in this document is a Jotnar listing, a gate, or
a certificate. It states what one lane measured, the question that survived, and
what an exact hardware lane could contribute. Numbers are measurements on
Qwen2.5-1.5B; they are not claims about all transformers.

## 1. The lane, in one page

A transformer is a chain of layers. At layer `L`:

```
RES_L   residual state entering the layer
D_L     what the layer writes (its message)
OUT_L   RES_L + D_L
```

Measured facts (144 prompts, all-token rows, Qwen2.5-1.5B-Instruct):

| quantity | value |
|---|---|
| write magnitude `‖D‖/‖OUT‖` | 0.4–0.7 % |
| layer write effective rank (`k99` / `k999`) | 322–364 / 551–574 of 1536 |
| write frame shared across depth (held-out layer) | 24–53 % (random 8 %) |
| write frame shared base↔instruct | 88–94 %, top direction `|cos| = 0.993` |
| frame projection preserves top-1 (L14–L19) | 0.84–1.00 (L14 best: 1.00) |
| linear state→write store preserves top-1 | 0.93, flat across rank 64–384 |
| linear store across checkpoints | 0.93 / 0.91 (no further loss) |

The object that survived is the **write frame**: the low-dimensional subspace
the layer writes into. It is shared between depth and between fine-tune
checkpoints, and projecting the write onto it preserves most decisions.

What did **not** survive:

- the task vector `ΔW = W_instruct − W_base` is high-rank and nearly isotropic
  with respect to the visited activation subspaces (r=727 visited input subspace
  captures 0.506 of WGU row energy vs 0.473 for a random subspace);
- a **linear** map from state to write captures ~30–50 % and plateaus at top-1
  0.93 regardless of rank or checkpoint — the nonlinearity (`SWIGLU`) is the
  addressing;
- the cross-checkpoint transfer is **layer-local**, not a stable containment
  order (the L14 asymmetry reverses with depth).

The working picture:

```
state       RES       a gauge (≈99.5 % of the norm; changes slowly)
write       D         the navigation (small, low-dimensional)
frame       U         the candidate invariant (shared, but data-dependent)
addressing  S(RES)    the active part (nonlinear; the MLP is the address)
```

## 2. The global invariant problem

**Definition.** Given a chain of local systems `L_1 … L_n`, each with state
`s_i` and write `d_i`, and a declared probe set of observables (next-token
logits), find an object `I` such that:

1. **Canonical:** `I` does not depend on arbitrary choices (SVD basis, rank cut,
   probe distribution) beyond a declared gauge.
2. **Preserved:** `I` is preserved under composition of local systems, and under
   a declared class of parameter changes (here, base→instruct).
3. **Exact:** `I` can be stated and gated exactly, not only measured as a
   statistical overlap on a finite prompt set.
4. **Generative:** the local frames and/or coefficients follow from `I`, or are
   bounded by it.

**Current status.** We have a *data-dependent* frame `U` (top singular vectors
of activations). It is shared, but it is a **gauge**: any orthonormal basis of
the same subspace is equally valid, and the subspace depends on the prompt set.
It is not canonical and not exact. The linear addressing fails. So we have a
strong candidate invariant (the frame) and no proof that it is the shadow of a
canonical global object.

**Four failure modes, each a real possibility:**

- **(a) distribution artifact.** The frame is a property of the probe set, not
  of the system.
- **(b) gauge/section, not a subspace.** The invariant is a section or a gauge
  choice, not a single subspace. The prior 7B work found a triangular transport
  (`alpha' = g·alpha`, `r' = P_perp J r + alpha·c`) with a live gauge and
  isolated `Z2` degeneracies; there was no clean eigen-strand.
- **(c) bounded exactness.** The invariant holds in an ideal representation but
  fails at a bound (`Gap_B`: same ideal class, different `B`-bit image). Float
  f16 is such a bound.
- **(d) no global invariant.** The chain is a gauge all the way down; the shared
  frame is a useful local shadow with no global object behind it.

The problem is to distinguish (a)–(d), exactly.

## 3. Why an exact hardware lane is a good place to look

An FPGA lane has properties the float lane lacks:

- **Exact semantics.** Integer/boolean state transitions can be gated exactly;
  "does this invariant hold" is decidable, not a KL number on 43 prompts.
- **Physical state.** A pipeline has registers, a clock, and a carried state
  between stages. The *minimal carried state* across a cut is a well-defined
  object — the natural analog of "what must be preserved between layers."
- **Gauge symmetries are physical.** Lane permutations, bit orderings, and
  layout choices are exact gauge transformations; an invariant is what survives
  them. This is the cleanest place to separate a gauge from an invariant.
- **Composition with seams.** Certified modules can be composed, and the seam is
  explicit. The question "does the invariant survive the seam" becomes a gate.
- **Counterexamples are constructible.** Two configurations with the same
  interface but different interiors (the Borromean shape: same boundary, zero
  pairwise linking, different higher-order invariant) can be built and gated.
  That is the cleanest test of failure mode (d).
- **Resource = rank.** Area, DSP slices, and BRAM are a physical cost for
  dimension. "Rank is the cost" becomes a measurable hardware budget.

If the transformer's shared frame is the shadow of a physical invariant, the
hardware lane is where the exact object can be exhibited first and transported
back.

## 4. Candidate correspondences (for the FPGA session to react to)

These are analogies to test, not claims:

| hardware object | transformer candidate | what to check |
|---|---|---|
| minimal state carried across a pipeline cut | residual stream `RES` / `OUT` | is the frame the minimal carried state, or is it smaller? |
| transition relation across a clock | layer map `RES → OUT` | is the invariant the kernel/fixed subspace of the transition? |
| gauge symmetry (lane permutation, bit order) | frame basis choice, section | does the invariant survive the gauge exactly? |
| seam invariant between certified modules | layer interface transport `S` | does the shared frame compose across seams? |
| same interface, different interior | base vs instruct; merge family | find two interiors with the same declared boundary |
| resource cost of a dimension | effective rank `k99/k999` | is the invariant dimension the physical resource? |
| bounded representation (`B`-bit) | f16 `Gap_B` | what relation holds ideally but fails at the bound? |

## 5. Questions for the FPGA session

Please answer from your certified lane:

1. **What invariants do you already exhibit exactly?** State carried across
   stages, resource invariants, layout/gauge equivalences, fixed points,
   conservation laws, protocol invariants, clock-domain relations. Give one
   concrete example with what is gated and what is explicitly *not* proven.
2. **What is your notion of "certified"?** What is the exact lane (integer,
   boolean, fixed-point), what is the manifest/toolchain, and how does a claim
   carry its `does_not_prove`?
3. **Can you compose two certified modules and preserve an invariant across the
   seam?** How do you represent the interface, and what does the seam gate?
4. **Can you exhibit a same-boundary/different-interior witness** — two
   configurations with identical interface behavior but different internal
   invariant — and gate it?
5. **Can you compute the minimal carried state across a cut exactly?** If so,
   what is its dimension for a small pipeline, and how does it behave when the
   pipeline is composed?
6. **Can you gate an algebraic store contract** — add/remove by recomputation,
   empty = base, remove-all = base — and a section identity (orthogonality in a
   declared metric)?
7. **What are your resource costs as a function of dimension** (area, latency,
   memory), so we can compare a hardware budget to the transformer's rank cost?

## 6. What this lane can provide

- **Data:** L14–L19 `RES`, `D`, `OUT` activations over 144 prompts; the shared
  write frame `U`; the linear store `(K, V, G)`; base and instruct checkpoints.
- **Behavioral harness:** a Python path that replaces a layer's write in the
  graph and measures top-1 / KL on held-out prompts (the harness that produced
  the numbers above).
- **Definitions and negatives:** the exact object table, the failure modes, and
  the measurements that rejected `ΔW`, the linear store, and a global
  containment order.
- **A test for any proposed invariant:** given a candidate `I` from the hardware
  lane, we can ask whether it is preserved across depth and checkpoints in the
  transformer, and whether it predicts the frame or the behavior.

## 7. Joint experiments, in order of value

1. **Minimal carried state vs write frame.** FPGA: compute the exact minimal
   carried state across a cut for a small composed pipeline. Transformer: is
   the write frame the analog, or is the frame strictly larger/smaller? A
   mismatch is informative either way.
2. **Same-boundary/different-interior.** FPGA: build and gate a pair with the
   same interface and different internal invariant. Transformer: use the
   base/instruct (or merge) family as the pair; find the interior invariant that
   separates them even when top-1 agrees. This directly tests failure mode (d).
3. **Gauge vs invariant.** FPGA: certify an invariant under a physical gauge
   (lane permutation). Transformer: is the write frame gauge-invariant, or does
   the frame change with the basis/probe set? This tests failure mode (b).
4. **Bounded exactness.** FPGA: state a relation that holds in the exact lane
   and fails at a declared `B`-bit bound. Transformer: identify the f16 `Gap_B`
   analog and gate the relation that survives.
5. **Resource = rank.** FPGA: area/DSP vs dimension. Transformer: `k99/k999` vs
   behavioral top-1. If the curves match, the invariant's dimension is a
   physical resource, not a statistical choice.

## 8. What would count as progress

- A candidate `I` that is (a) exactly gated in the hardware lane, (b) measurable
  in the transformer, (c) predicts the frame or the behavior better than the
  data-dependent SVD frame, and (d) has a stated falsifier.
- Or a **negative with a witness**: a pair of systems that the hardware lane can
  prove have the same declared boundary and different interiors, showing that no
  invariant of the declared kind exists (failure mode (d)), plus the smallest
  augmentation that restores one.

Both outcomes are useful. The second is more likely if the transformer's chain
is a gauge all the way down.

## 9. Vocabulary (so we mean the same things)

- **invariant:** a property preserved under a declared class of transformations
  (composition, checkpoint change, gauge choice, probe set).
- **gauge:** a choice of coordinates that leaves the invariant unchanged; not
  itself observable.
- **section:** a choice of representative in a fiber (a way to pick one point
  from each equivalence class).
- **frame:** a basis of a subspace; data-dependent here (top singular vectors of
  activations).
- **certified lane:** an exact-arithmetic lane with a manifest, a toolchain, and
  claims that carry an explicit non-claim.
- **`Gap_B`:** the set of pairs that are equivalent in the ideal object but
  differ after truncation to `B` bits.
- **global invariant problem:** find a canonical, preserved, exact `I` as in §2,
  or prove that none exists for the declared class.
