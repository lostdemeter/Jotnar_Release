# Branching bits — the horn tree as an exact encoder/decoder

The image is not the diabolical-point cocycle. It is a **recursive branching
structure**: one stem that bifurcates into nested horns, each terminal horn an
output, with a rotation at every branch. That is a two-map **iterated function
system (IFS)** / a Cantor-like horn tree (a solenoid-like coding).

## The exact toy

`llm/tools/branching_bits.py`:

```
f_b(x) = c · R(s_b·θ) x + t_b ,   b ∈ {0,1},  θ=60°, c=0.45
K = f_0(K) ∪ f_1(K)
```

Each branch is a **rotation** (±θ) plus a contraction and a translation. The
attractor is the horn tree.

- **Leaves**: at depth n there are **2^n** terminal horns, each a bit string.
  (Depth 6 → 64 leaves.)
- **Encoder**: the itinerary — which branch at each level (nearest codeword).
- **Decoder**: a **section** — pick one representative point per cylinder
  (a choice of `x0`).

## Results

| metric | value |
|---|---|
| depth / leaves | 6 / **64** |
| decode → encode round trip | **20/20** |
| image disjoint gap | 0.20 |

Section demo: the bits `101101` decoded from three different sections give three
**different** points `(0.579,0.182)`, `(0.577,0.181)`, `(0.581,0.183)` — and all
three re-encode to the **same** bits.

So:

```
encode(decode(bits)) = bits           (the section is consistent)
decode(encode(x)) ≠ x in general      (the fiber is a continuum)
```

That is exactly "every horn is an output for a bit, and the rotations make the
machine an encoder/decoder": the branch rotation selects the bit; the composition
of rotations is the code; the section is the decode.

## Why this is the right object

- The image is a **tree of horns**, not a sphere. The bit is the **branch
  choice**, not a Berry phase.
- The number of outputs doubles per level (the registers are the leaves); the
  infinite limit is a Cantor set (the endpoints are not a finite register).
- The encoder is many-to-one; the decoder is a **section** of the fiber. This is
  the same structure as the reverse-bridge result: a reverse is a section, and
  the section is a choice.

## Honest limits

- 2D IFS toy; the image is a 3D nesting with thickened horns; a 3D IFS with
  handles would be closer.
- The model version is not built: this is the exact codec, not a claim about a
  transformer's representation.
- Measurement/mathematics, not a certificate.

## Re-run

```
python llm/tools/branching_bits.py
```
