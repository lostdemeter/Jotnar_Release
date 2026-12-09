# Horned-sphere bits — the sound core and the topology

Connects the Alexander-horned-sphere thread (`jotnar-bridge/SHAPE_UNTANGLE.md`,
`yarnball-lean/`) to the fiber/cone reverse work.

## What the prior work actually found

- A **Z2 cocycle of isolated diabolical points ("horns")**: degeneracies between
  the 2nd and 3rd singular values; the top-2 frame comes back with a sign around
  a loop that encloses an odd number of horns.
- The twist is a **discrete half-twist (0/π)** — a Möbius-like sign, not a
  continuous rotation.
- It is a **finite network of local half-twists** (1–4 horns per 15×15 plane), not
  one infinite Alexander horned sphere. It is the finite-resolution shadow of one.
- A chart cover costs **one sign bit per seam**, one local frame per chart, and
  the section rank (~500–800 for 90%). "The topology is not the expensive part.
  The rank is."
- The Z2 cocycle was gated in the exact lane: a plaquette with a single −1; the
  four edge signs around the horn multiply to −1 (the measured Berry phase).
- **Not yet done**: whether the readout sees the twist (logit dose sensitivity).

## The exact toy

`llm/tools/horned_bits.py`: a frame angle `phi(x) = ½ Σ atan2(x − p_i)` with
horns at points `p_i`; the frame returns with sign `(−1)^{#enclosed horns}`.

| loop | total half-twist | parity | sign (bit) |
|---|---:|---:|---:|
| around 1 horn | π | 1 | −1 |
| around 2 horns | 2π | 0 | +1 |
| around 3 horns | 3π | 1 | −1 |
| around 0 horns | 0 | 0 | +1 |

Two independent loops give two bits. This is a **Z2 holonomy register**, and it is
exact.

## Where the hypothesis is sound, and where it leaps

**Sound:**

- A rotation/loop flips a **specific sign bit** — the parity of enclosed horns.
  That is exactly the prior measurement and the toy.
- A set of independent loops gives a **register** of Z2 bits (rank = number of
  independent homology classes). This is a first-cohomology register, not a
  position code.

**The leap:**

- A 2-manifold **torus T² is not a sphere S²** (χ = 0 vs 2; π₁ = Z² vs 0). A
  torus embedded in 4D has torus slices, not sphere slices; a 4D torus T⁴ has
  3-torus slices. "Instantaneous geometry is a sphere" requires a **sphere
  bundle / foliation by spheres**, not a torus.
- **Alexander's horned sphere is a wild S² embedded in S³** — a 3D wild
  embedding, not a 4D torus. The connection is the structural pattern (tame
  boundary, nontrivial interior fiber), which the prior note already flags as
  analogy, not theorem.
- **Arbitrary position on the sphere → registers** does not follow. The horned
  sphere's endpoints form a Cantor set (uncountable); the finite network gives
  **one bit per seam**, not a position encoder. The realizable object is the
  signed cover with a bit per seam.

## The unification with the fiber/cone work

The signed cover **is a Z2 fiber bundle**: charts + a sign per seam + a local
frame + a section rank. So:

- the **bits** are the Z2 holonomy / cohomology of the bundle (the obstruction to
  a global section);
- the **fiber/cone** is the preimage we have been mapping (the cone of reverse
  possibilities);
- the **canonical section** is the chart cover choice;
- the **rank (~500–800)** is the fiber cost.

The two threads are the same structure at different levels: a nontrivial bundle
with a discrete holonomy and a high-dimensional fiber. "Forward is a path,
backward is a cone" and "a loop flips a sign bit" are the same statement about a
bundle and its holonomy.

## Next (the prior "Next" item, now concrete)

Test whether the **readout sees the twist**: take a loop in the input plane,
compute the frame sign (the bit), and check whether a probe/logit flips sign
around the loop (dose sensitivity). If it does, the Z2 bit is behaviorally
visible; if not, the topology is a property of the representation but not of the
output.

## Honest limits

- The toy is a demonstration of the Z2 parity, not a model claim.
- The prior model result is finite-resolution and layer-local; the exact-lane
  cocycle is gated, the readout link is not.
- The 4D torus → sphere step is not implied; it needs a sphere bundle/foliation.
- Measurement/analogy, not a certificate.
