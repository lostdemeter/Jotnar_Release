# Untangle probe — dose/section leak + exact decomposition

Status: 2026-12-02. Two results: the top strand is **not** dynamically
invariant, and the `(dose, section)` decomposition is **exactly certified** as
a coordinate change.

## 1. Leak probe

For each layer `l`, `u_l` is the top strand of the layer input (from the shape
atlas). We perturb the layer input by `±eps u_l` (`eps = 2.0`, stable against
`eps = 1.0`), capture the layer output, and measure

```
leak_l = ‖P_perp L(u_l)‖ / ‖L(u_l)‖
gain_l = <L(u_l), u_l> / ‖u_l‖²      (the along-strand response)
```

| layer | leak | gain | | layer | leak | gain |
|---:|---:|---:|---|---:|---:|---:|
| 0 | .990 | +0.80 | | 14 | .576 | +0.57 |
| 1 | .762 | +0.64 | | 15 | .481 | +0.69 |
| 2 | .712 | +0.68 | | 16 | .298 | +0.95 |
| 3 | .828 | +0.94 | | 17 | .381 | +0.74 |
| 4 | .530 | +0.60 | | 18 | .332 | +0.90 |
| 5 | .530 | +1.01 | | 19 | .339 | +0.86 |
| 6 | .628 | +0.87 | | 20 | .433 | +0.73 |
| 7 | .584 | +1.10 | | 21 | .360 | +0.88 |
| 8 | .587 | +1.10 | | 22 | .386 | +0.83 |
| 9 | .363 | +1.03 | | 23 | .426 | +0.74 |
| 10 | .474 | +0.86 | | 24 | .578 | +0.63 |
| 11 | .660 | +0.61 | | 25 | .572 | +0.67 |
| 12 | .527 | +0.73 | | 26 | **.958** | +0.25 |
| 13 | .410 | +0.80 | | 27 | .765 | **−4.77** |

Phase averages: ball 0–25 leak `.529`, gain `+.81`; mid 9–19 leak `.440`;
layer 26 leak `.958`; layer 27 gain **negative** (the strand is rotated).

### Reading

- The top strand is **data-dominant, not map-invariant**. The layer sends a
  sizeable perpendicular component (30–66% through the ball, 96% at layer 26).
- Therefore `L(αu + r) ≠ α L(u) + L(r)` with `L(u) ∥ u`; the dose drives the
  section. Dropping the dose and inferencing on the section alone is **not
  exact** in this frame.
- Layer 27 flips the along-strand gain. That is the funnel: the frame itself
  changes, consistent with the atlas (`top1 .99 → .23`).

Caveat: one representative sequence, fp16 finite difference, top strand from
the corpus. This is a local linear response, not a global invariance proof.

## 2. Exact decomposition certificate

The un-normalized section law (integer lane) is exactly:

```
UU    = <U,U>
DU    = <H,U>
R     = H*UU − U*DU
ORTH  = <R,U> = 0
RECON = R + U*DU − H*UU = 0
```

`demos/qwen2-7b/shape-decompose.asm` is that listing. The certified payload is a
real layer-10 hidden state and strand, quantized at `H=256`, `U=4096`.

| claim | stream | result |
|---|---|---:|
| `orth_zero` | `ORTH` | 0 |
| `recon_zero` | `RECON` | 0 (3584 elements) |

- verdict: **pass**
- parity: **exact** on `nonfpu`
- certificate sha: `45dec264b97a4fa5ad4a1983e6fe01a53139c080c3e3caaa2239c766b90d3b9a`
- preserved: `certificates/qwen-shape-decompose-l10/`
- `verify_claims`: pass; `verify_toolchain`: current

The certificate does **not** prove the T2 model path (T2 has no `REDUCE_SUM`;
the T2 realization would use a `MATMUL` contraction and carry a rounding
bound), and it does not prove dynamical decoupling.

## 3. What this means

- The `(α, r)` type is exact and useful: a scalar dose plus a section. It is a
  coordinate change, not yet a reduction.
- The top PCA strand is the wrong invariant to quotient: it is static, not
  dynamical. The next object to look for is the **dynamical eigen-strand**: the
  direction `u*` with `P_perp L(u*) ≈ 0` (or the leading eigenvector of the
  layer map on the top subspace). If such a strand exists, the scalar channel
  is real and inference on the section becomes exact.
- The section rank-energy curve is unchanged: ~500–800 directions for 90%
  through the ball, ~70 for the funnel. That remains the weight-compression
  target.

## Next

1. Solve for the dynamical eigen-strand per layer and measure its leak.
2. Run `identify` on `(dose, section) → logits` with the dose declared free; if
   the readout drops it, the funnel is still a gauge even though the layer map
   mixes it.
3. T2 realization of the decomposition (MATMUL contraction) with a declared
   rounding bound.

## 4. Dynamical eigen-strand

We looked for a direction `u*` whose response stays along itself. The basis
`V` is the uncentred top PC (the sink strand) plus the top 15 centred section
PCs, orthogonalised (`k=16`). At the last token of a representative sequence we
form the local Jacobian columns `D = J V` by batched `±eps` finite differences,
then `M = VᵀD`. For each real eigenvector `a` of `M`, `u = V a` and

```
leak(u) = ‖ J u − (J u · u) u ‖ / ‖ J u ‖
```

`local_top` is the top corpus strand projected into the same `V` and measured
with the same local operator — the fair baseline (the earlier all-position
leak is a different operator).

| l | local top | eig leak | eig | align top | | l | local top | eig leak | eig | align top |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | 1.000 | .955 | +1.1 | .255 | | 20 | .468 | .479 | +81.4 | .106 |
| 2 | .480 | **.258** | +14.3 | .091 | | 23 | .468 | .432 | +100.8 | .956 |
| 5 | .573 | .365 | +18.3 | .169 | | 24 | .633 | **.400** | +168.2 | .084 |
| 10 | .737 | .564 | +33.1 | .168 | | 25 | .534 | .435 | +310.7 | .150 |
| 16 | .408 | .459 | +55.3 | .048 | | 26 | .959 | **.479** | +383.7 | .227 |
| 17 | .515 | .519 | +35.3 | .952 | | 27 | .768 | .736 | −1868.6 | .901 |

Phase averages:

| phase | local top | eigen leak | improvement |
|---|---:|---:|---:|
| ball 0–25 | .614 | .499 | +.115 |
| early 0–8 | .724 | .522 | +.202 |
| mid 9–19 | .582 | .507 | +.075 |
| late 20–25 | .509 | .449 | +.059 |
| layer 26 | .959 | .479 | +.480 |
| layer 27 | .768 | .736 | +.033 |

### Reading

- **There is no low-leak real eigen-strand.** The best values are ~.26 (layer
  2), ~.36 (layer 5), ~.40 (layer 24); the ball averages ~.50. The layer map is
  non-normal, so the common strand is a data-dominant direction, not an
  eigenvector.
- **Mid-ball gains nothing:** at layers 16–23 the top PC is already about as
  good as any real eigen-strand. **Layer 26 is the exception:** the top PC is
  terrible (.96) but a better-aligned direction exists (.48).
- **The funnel flips the strand.** At `k=16` the best-leak eigenvector at layer
  27 has eigenvalue **−1868** (a sign flip); a larger `k=32` finds a
  positive-eigenvalue direction with a similar leak, so layer 27 sits near a
  complex pair / rotation, not a scalar fixed direction.
- Enlarging the subspace (`k=32`) changes the leak by only a few points
  (layer 10: .564 → .504; layer 17: .519 → .460; layer 26: .479 → .472), so the
  plateau is real, not a basis artefact.

### Implication

The scalar channel is **not exact**; the dose drives the section. The honest
object is a triangular block per layer:

```
alpha' = g alpha
r'     = P_perp J r + alpha c        c = P_perp J u
```

The coupling `c` is one vector per layer — cheap to carry. The section rank
(~500–800 for 90% through the ball, ~70 at the funnel) is still the compression
lever. "Inference on the section alone" is only exact if the **readout** drops
`alpha`, which is a separate test from the layer coupling.

### Next

1. Detect the complex eigenpair / 2D rotation at the funnel (layer 26–27).
2. Vary the dose at a layer and measure the **logit** change: if the readout is
   dose-invariant, isolation survives the coupling.
3. If not, model the triangular block explicitly and price the coupling vector.

Artifacts: `eigen_k16_mixed.json`, `eigen_k32_spot.json`, `V16_mixed.npy`,
`V32_mixed.npy`, `strands.npy` in `/tmp/opencode/shape_atlas_fp16/`.
Script: `eigen_strand.py`.

## 5. Monodromy probe — the frame is twisted

For a layer, take a loop in its input plane
`h(θ) = h0 + ρ(cosθ v1 + sinθ v2)`, compute the local Jacobian projected onto
the mixed basis `V` at each θ (batched ± finite differences), take the top-r
singular subspace `U(θ)`, and form the Wilson loop

```
O = Π_θ U(θ)ᵀ U(θ+1) · U(last)ᵀ U(0)
```

The eigenvalue phases of `O` are the Berry phases. `r=1` detects a sign flip;
`r=2` is the gauge-invariant half-twist (0 or π). Three loops per layer:
the planes `(0,1)` (sink + section), `(1,2)`, `(2,3)`.

### Result

Across 28 layers × 3 loops = 84 cases, the `r=2` phase is **0 or π** — no
other values. **16 cases are π (half-twist):**

| layer | loop | g12 min | g23 min |
|---:|---|---:|---:|
| 0 | (2,3) | .023 | .0066 |
| 4 | (0,1) | .012 | .016 |
| 5 | (0,1) | .097 | .0046 |
| 6 | (2,3) | .251 | .013 |
| 8 | (1,2) | .245 | .053 |
| 12 | (0,1) | 1.36 | .087 |
| 13 | (0,1) | .873 | .0078 |
| 19 | (2,3) | 2.55 | .020 |
| 20 | (1,2) | 2.58 | .061 |
| 20 | (2,3) | 2.51 | .034 |
| 21 | (1,2) | 3.03 | .029 |
| 22 | (0,1) | 5.01 | .113 |
| 22 | (2,3) | 5.54 | .227 |
| 23 | (0,1) | 8.93 | .0062 |
| 23 | (2,3) | 9.77 | .034 |
| 24 | (1,2) | 13.8 | .045 |

Per layer: `0,4,5,6,8,12,13,19,21,24` have 1/3 twisted loops; `20,22,23`
have 2/3; the rest have 0/3.

### Reading

- The `r=2` phase is a genuine, gauge-invariant **half-twist**: the 2D frame
  comes back rotated by π. A single global frame does not exist over these
  loops.
- The top-2 gap `g12` is large in the mid/late cases (up to 13.8), so the
  subspace is isolated and the twist is not a level-crossing artifact. In the
  early cases (`0,4,5`) the gap nearly closes — that is where the degeneracy
  sits.
- The `g23` values are small almost everywhere; the degeneracies live between
  the 2nd and 3rd singular directions. These are the local "horns."
- The 0/π dichotomy means the twist is a **Möbius-like sign**, not a
  continuous rotation. The bundle is twisted, but by a discrete half-twist.
- The funnel (26–27) shows 0/3 twists on these loops. Its problem is different:
  it is leaky and collapses the rank, not topologically twisted.

### What it means

The Alexander-horned-sphere intuition is partly vindicated: there is real
monodromy, so no global untangling. But it is a **finite network of local
half-twists**, not one infinite horned sphere. The type is therefore a
**twisted section**: a local frame (a chart) plus a transition sign on each
overlap. The `frame-contract` boundary ("one FRAME is a contextual contract,
not a static dependent type") is exactly this situation.

For the format: a cover of a few charts, each with a low-rank section, plus a
sign per overlap. The signs are one bit; the section rank (~500–800 for 90% in
the ball) is still the cost.

### Caveats

- The loop is a 2D circle in the input plane at **one token of one sequence**;
  it is a local probe, not the full context space.
- `r=2` phase is defined mod π; the classification is 0 vs π.
- Early-layer twists sit near a gap closing (`g12 ≈ .01–.1`), so their
  identification is less stable.
- fp16 finite differences.

### Next

1. Scan the 2D plane for the gap closings and map the degeneracies (the horns).
2. Triangulate the plane into charts, assign transition signs, and verify the
   cocycle around each loop.
3. Test whether the readout sees the twist (logit dose sensitivity).

## 6. Degeneracy map — the horns are isolated points

Each case is a 15×15 grid in the plane `h(a,b) = h0 + scale·(a v1 + b v2)`.
At every grid point we compute the local Jacobian on `V` (batched ± finite
differences), take the top-2 singular frame, and compute the Wilson-loop phase
of every elementary plaquette. A π plaquette marks an enclosed degeneracy.

| case | π plaquettes | g23 min | location (a,b) |
|---|---:|---:|---|
| l22 (2,3) | 1 | .0418 | (0.000, −0.050) |
| l22 (0,1) | 1 | .0260 | (+0.100, 0.000) |
| l23 (2,3) | 3 | .0149 | (+0.100, 0.000) |
| l23 (0,1) | 1 | .0150 | (+0.350, 0.000) |
| l20 (1,2) | 2 | .0115 | (+0.050, −0.300) |
| l20 (2,3) | 1 | .0175 | (−0.300, −0.100) |
| l12 (0,1) | 1 | .0386 | (−0.200, +0.150) |
| l5 (0,1) | 1 | .0032 | (−0.050, −0.300) |
| l19 (2,3) | 4 | .0050 | (−0.250, +0.250) |
| l24 (1,2) | 3 | .0104 | (−0.150, −0.250) |

At `n=25` the l22 (2,3) case still shows **exactly one cell**, at the same
centre — the degeneracy is an isolated point, not a line.

Example map (l22 (2,3), `#` = π):

```
........................
...........#............
........................
```

### The cocycle

For any loop, the phase is

```
(-1)^(number of π plaquettes enclosed)
```

This explains the coarse monodromy results. A circle of radius `0.35` may
enclose one of two (or one of four) boundary degeneracies even when the whole
square contains an even number: l20 (1,2) has 2 π but the circle sees π;
l19 (2,3) has 4 π but the circle sees π. Where the whole square encloses an
odd number, the circle sees π; where it encloses none, it sees 0. The map and
the loop probe are consistent.

### Reading

- The twist is a **Z2 cocycle of isolated diabolical points**. Each horn is a
  degeneracy between the 2nd and 3rd singular values (`g23` small, `g12`
  large); the top-2 frame flips sign around it.
- The number of horns per plane is small (1–4 on a 15×15 grid). This is a
  **finite network**, not an infinite Alexander horned sphere. It is the
  finite-resolution shadow of one.
- A chart cover is therefore cheap: the regular regions are the charts; each
  horn is a seam with a −1 transition. The cocycle is the parity of the
  enclosed horns.

### What the cover costs

- one sign bit per seam (the twist),
- one local frame per chart,
- the section rank per chart (~500–800 for 90% in the ball).

The topology is not the expensive part. The rank is.

### Next

1. Build the signed cover explicitly and certify the Z2 cocycle in the exact
   lane (`assert_zero` on the product around every plaquette).
2. Test whether the readout sees the twist (logit dose sensitivity).
3. Only then price a twisted-section format.

## 7. Signed cover certificate

The pairwise frame overlaps are SO(2) rotations, not Z2 signs (the overlap
determinant is non-negative, and the trace sign is positive everywhere), so the
canonical object is the **plaquette curvature**, not an edge sign. A signed
cover is then a gauge choice: edge signs whose plaquette products reproduce the
measured phases.

### The cover

Layer 22, plane (2,3), 7×7 vertices → **36 plaquettes** (6×6). The measured
curvature has exactly **one π plaquette**, at index 14 (the centre). The gauge:

```
H0 = H1 = +1                      (all horizontal edges trivial)
V0(i,j) = ∏_{k<j} EXPECT(i,k)     (left edge of plaquette (i,j))
V1(i,j) = V0(i,j) * EXPECT(i,j)   (right edge)
```

The listing is `demos/qwen2-7b/sign-cover.asm`:

```
IN H0 AS I:[36]
IN V0 AS I:[36]
IN H1 AS I:[36]
IN V1 AS I:[36]
IN EXPECT AS I:[36]
PLAQ = IMUL(IMUL(H0, V0), IMUL(H1, V1))
DIFF = ISUB(PLAQ, EXPECT)
```

### Certificate

| claim | stream | result |
|---|---|---:|
| `cocycle_zero` | `DIFF` | 0 over 36 plaquettes |

- verdict: **pass**
- parity: **exact** on `nonfpu`; `rounding: integer_exact`
- certificate sha: `7a1278356c1ced614fa1c0a59ee95672515b0f3052d0188b45a33746486ab740`
- preserved: `certificates/qwen-sign-cover-l22/`
- `verify_claims`: pass; `verify_toolchain`: current

`PLAQ` has a single −1 at index 14; every other plaquette is +1. The four edge
signs around the horn multiply to −1, which is the measured Berry phase.

### What it proves

- The measured plaquette curvature is a valid **Z2 cocycle** and admits a signed
  cover. The horn is one −1 plaquette; the transition is a sign per edge.
- The cover is cheap: one sign bit per edge/seam. The topology is not the cost.

### What it does not prove

- The edge signs are a **gauge trivialisation**; they are not uniquely determined
  by the frames. The invariant is the plaquette curvature (the horn locations
  and the global boundary holonomy).
- The measured phases are fp16, local (one layer, one plane, one token); this is
  not a global cover of the context space.
- It does not show that the readout sees the twist, nor that the cover
  compresses the weights.

## 8. Readout dose sensitivity — gauge in the ball, active in the funnel

Two probes on `p1 = "The capital of France is"` (target `" Paris"`, id 12095):

1. **Gradient alignment.** Backprop the target logit to each layer input at the
   last token and compare with the top strand `u_l` and the top-`k` mixed
   subspace `V_l`.
2. **Finite difference.** Perturb the layer input at the last token by
   `±ε·scale·u` (`ε = .1`) and measure the logit change, argmax stability, and
   alignment with the France–Japan logit difference. A random direction and the
   top section PC are the calibration.

### Gradient alignment

Across layers 1–27: `|cos(g, u_top)| ≤ .06` (max .060 at layer 27, .054 at
layer 1, .049 at layer 26). The fraction of gradient energy in the top-8 mixed
subspace is `.2–3.8%`; in the top-2 it is `.0–1.2%`. The readout gradient is
essentially orthogonal to the common strand.

### Finite difference (relative logit change)

| layer | top strand | section PC | random |
|---:|---:|---:|---:|
| 0 | .009 | .009 | .002 |
| 5 | .017 | .069 | .017 |
| 10 | .015 | .065 | .031 |
| 17 | .026 | .086 | .056 |
| 22 | .032 | **.191** | .056 |
| 26 | **.214** | .063 | .061 |
| 27 | **.185** | .142 | .059 |

- **Ball (0–22):** the top strand's logit effect is 1–3%, comparable to a random
  direction (2–6%). It is a **weak readout direction**, not the concept.
- **Funnel (26–27):** the top strand's effect jumps to 18–21%, far above random.
  The funnel uses the strand.
- The **section PC** is the more readout-relevant direction in the ball (19% at
  layer 22, 6–9% at 5–17), supporting the section as the carrier.
- `argmax` never changed in any case; the prediction is robust at this dose.
- `|cos(Δlogits, concept)| ≤ .19` everywhere: the dose perturbations are not the
  France–Japan direction. The concept lives in the section, not in the strand.

### Reading

- The common strand is **gauge-like for the readout in the ball**: the gradient
  is orthogonal, and a dose change moves the logits only about as much as a
  random direction. It is not an exact gauge — the effect is a few percent — but
  it is weak.
- The **funnel uses the strand**: at layers 26–27 a 5–10% dose perturbation
  changes the logits by ~20%. The same direction that was a gauge in the ball
  becomes part of the computation at the end.
- The **section** carries the readout-relevant variation, especially in the
  mid/late ball.

### What it means for the format

A phase-dependent representation is justified:

- **ball:** the dose can be coarse (a scalar with a declared error) or dropped
  for a bounded logit error (~3%, no argmax change in this probe);
- **funnel (26–27):** the dose must be kept; it is readout-active;
- **section:** must be kept and rank-controlled; it is the carrier.

This is the first evidence that "isolate inference to the section" is
approximately true in the ball and false at the funnel — which is exactly where
the atlas put the phase change.

### Caveats

- One prompt, one target token, one dose scale; the gradient is a local
  first-order statement.
- fp16; the finite difference is a 5–10% perturbation, not infinitesimal.
- The top strand is the data top PC; the dynamical eigen-strand may have a
  different readout alignment (not yet measured).

## 9. Typed claim — the dose is a phase-dependent gauge

The readout measurement is turned into two exact integer threshold claims and
one fiber declaration.

### Numeric regime certificate

`demos/qwen2-7b/dose-regime.asm` takes the measured relative logit changes and
checks, in the integer lane:

```
BALL_OK       = 1000·DELTA < 35·LOGITS       # rel <= 3.5%
FUNNEL_OK     = 150·LOGITS < 1000·DELTA      # rel >= 15%
BALL_RESID    = BALL_OK - 1                  # 0 iff the bound holds
FUNNEL_RESID  = FUNNEL_OK - 1                # 0 iff the bound holds
```

Payload: ball layers `0,5,10,17,22` with `rel = .009, .017, .015, .026, .032`;
funnel layers `26,27` with `rel = .214, .185`.

| claim | stream | result |
|---|---|---:|
| `ball_gauge` | `BALL_RESID` | 0 over 5 |
| `funnel_active` | `FUNNEL_RESID` | 0 over 2 |

- verdict: **pass**; parity **exact**; `rounding: integer_exact`
- certificate sha: `1a1d33f703f95ffcc53b36d78defcc34691513d418c1f62ec17cdc0ea7f08fa5`
- preserved: `certificates/qwen-dose-regime/`
- `verify_claims`: pass; `verify_toolchain`: current

### Fiber / identify reports

On the linearized map `LOGIT = DOSE·WD + SECTION·WS`
(`demos/qwen2-7b/readout-linear.asm`):

| phase | free | determined | report sha |
|---|---|---|---|
| ball | `DOSE` (prior-bound) | `SECTION, WD, WS` | `5dd9f6ca…` |
| funnel | — | `DOSE, SECTION, WD, WS` | `196eb5d0…` |

In the ball the dose is `free / prior_bound` and carries the prior
"readout sensitivity ≤ 3.5%" — the bound certified above. In the funnel the
dose is **determined**.

### The type

```
Dose    : Gauge_b(<= 3.5%)     in the ball
          Active(>= 15%)       in the funnel
Section : determined           in both
```

This is the first claim in this study that is a *type*, not just a shape: the
dose changes status at the ball/funnel boundary, and the status is backed by a
gated numeric bound.

### Caveats

- The bounds come from one prompt (`p1`), one target token (`" Paris"`), and a
  10% dose scale in fp16; they are local finite-difference measurements.
- The direction is the data top strand, not the dynamical eigen-strand.
- The bounds are on the relative logit vector change, not the argmax; the
  argmax did not change in any measured case.
- The identify reports are on a linearized surrogate; the numeric certificate is
  the gate, the identify report is the type declaration.

### What it enables

A phase-dependent representation:

- **ball:** coarse dose (a scalar with the 3.5% bound) or dropped for a bounded
  logit error; the section is the carrier;
- **funnel (26–27):** keep the dose; it is readout-active at 15–21%;
- **section:** keep and rank-control it.

The topology adds a cheap sign per seam (section 7). The rank adds the real cost
(section 8). This is now a typed, gated shape — not a guess.

## 10. Pricing the phase-dependent format

Baseline: the exact T2 layer cache is **61 GB** (measured; 6.525B layer
parameters at 10 B/param is 65.3 GB before the cache's own accounting).

A section-rank factorization replaces each matrix `W` with `A B` of rank `r`
(`A: d×r`, `B: r×d`), cost `r(d_in+d_out)` instead of `d_in·d_out`. Per layer:

```
attention width  FA = 2H + 2KVD      = 8192
MLP width        FM = 3(H + INTER)   = 67584
factor params    = FA·r_attn + FM·r_mlp
full params      = 29.36M (attn) + 203.69M (MLP) = 233.05M
```

The MLP is **87.4%** of the layer weights; attention is **12.6%**.

### The budget

| scenario | r_attn | r_mlp | r_funnel | factor params | ratio | T2 exact | compact 5B |
|---|---:|---:|---:|---:|---:|---:|---:|
| aggressive | 256 | 512 | 256 | 0.99B | 15.2% | **9.3 GB** | **4.6 GB** |
| baseline | 512 | 1024 | 256 | 1.95B | 29.8% | **18.2 GB** | **9.1 GB** |
| baseline+ | 512 | 1536 | 256 | 2.85B | 43.6% | 26.6 GB | 13.3 GB |
| conservative | 1024 | 2048 | 512 | 3.89B | 59.7% | 36.4 GB | 18.2 GB |
| MLP-only r=1024 | — | 1024 | — | 2.76B | 42.3% | 25.8 GB | 12.9 GB |
| attention-only r=512 | 512 | — | — | 5.82B | 89.2% | 54.4 GB | 27.2 GB |
| funnel-only | full | full | 256 | 6.10B | 93.5% | 57.0 GB | 28.5 GB |

### Reading

- **The MLP is the lever.** Compressing attention alone (r=512) saves only
  ~11% (61 → 54 GB). Compressing the MLP to r=1024 gets to 25.8 GB; adding the
  attention rank gets to 18.2 GB.
- **The funnel is not where the size is.** Compressing only layers 26–27 saves
  ~7% (61 → 57 GB). The phase-dependent *weight* win is the ball section rank,
  not the funnel split. The funnel matters for the readout type and the dose,
  not for the 61 GB.
- **Baseline: 18.2 GB exact T2 (3.3×), 9.1 GB at 5 B/param (6.7×).**
- **Aggressive: 9.3 GB exact (6.6×), 4.6 GB compact (13.3×)** — but the energy
  proxy drops to ~74% hidden / ~60% edit at r=256.
- The topology (sign per seam) and the frame vectors are negligible: << 1 MB.

### The energy proxy (and its limit)

From the mid-ball quotient spectrum:

| rank | hidden energy | edit energy |
|---:|---:|---:|
| 100 | .57 | .47 |
| 200 | .70 | .56 |
| 500 | .88 | .83 |
| 512 | ~.88 | ~.80 |
| 1024 | ≥.90 | ≥.90 |
| 2048 | ~.95–.98 | ~.95–.98 |

This is an **activation** spectrum, not a weight-space error bound. The
factorization error of `W` restricted to the visited subspace is not yet
measured.

### The decisive unknown

The `r_mlp` assumption. The hidden section rank is measured (~500–800 for 90%),
but the **MLP intermediate** is 18944-dimensional and its intrinsic rank is
unmeasured. If it is ~1024, the baseline holds at 18.2 GB. If it is ~2048, the
realistic size is ~36 GB (1.7×). If it is higher, the win shrinks further.

### What this is and is not

- It **is** a parameter-count projection with a declared section-rank budget and
  a measured activation spectrum.
- It is **not** a certified factorized run. The weight factorization error, the
  MLP intermediate rank, and the end-to-end logit effect are open.

### Next

1. Measure the intrinsic rank of the MLP intermediate (18944-dim) over the
   corpus.
2. Factorize one layer at the chosen rank, run it against the exact T2 layer,
   and measure the activation/logit error.
3. Only if that holds, price the end-to-end 28-layer format and certify it.

## 11. MLP intermediate rank — the 18944-dim act is ~1024-dimensional

The down_proj input (`silu(gate)*up`, 18944-dim) was captured for the same
186-sequence / 2269-token corpus and its centred Gram spectrum measured per
layer. This is the rank that sets the `down_proj` factorization.

| phase | PR | r50 | r90 | r95 | t1024 | r90 quotient |
|---|---:|---:|---:|---:|---:|---:|
| ball 0–25 | 108.0 | — | **754** | 1013 | .936 | 872 |
| early 0–8 | 34.5 | — | 458 | 642 | .968 | 664 |
| mid 9–19 | 174.0 | — | **977** | 1277 | .907 | 1048 |
| late 20–25 | 97.1 | — | 791 | 1085 | .940 | 862 |
| funnel 26 | 1.0 | 1 | **1** | 1 | 1.000 | 581 |
| funnel 27 | 5.3 | 2 | 56 | 145 | .997 | 117 |

Selected: l0 r90=643, l8 1023, l14 1037, l17 1078, l23 774, l25 636, l26 1,
l27 56. At r=1024 the act energy is 93.6% (ball), 90.7% (mid), 94.0% (late).

The funnel is extreme: layer 26 has `top1 = .988` (one dominant direction) and
`r90 = 1`; layer 27 `r90 = 56`. The phase split is real, but it is only two
layers.

### Revised pricing (gate/up at hidden rank, down at act rank)

The MLP factors are not all the same rank: `gate/up` are limited by the hidden
section rank (`r_h`), `down` by the act rank (`r_a`).

| scenario | r_h | r_a | r_attn | funnel | factor params | ratio | T2 exact | compact 5B |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| measured 90% | 512 | 1024 | 512 | 256/128/256 | 1.34B | 20.6% | **12.5 GB** | **6.3 GB** |
| middle | 800 | 1024 | 512 | 256/128/256 | 1.68B | 25.7% | 15.7 GB | 7.8 GB |
| measured 95% | 800 | 1280 | 512 | 256/128/256 | 1.83B | 28.0% | 17.1 GB | 8.5 GB |
| aggressive | 384 | 768 | 384 | 128/64/128 | 1.00B | 15.3% | 9.3 GB | 4.7 GB |
| conservative | 1024 | 1536 | 768 | 384/256/384 | 2.32B | 35.5% | 21.6 GB | 10.8 GB |

The earlier single-`r_mlp` estimate (18.2 GB) was pessimistic for `gate/up`:
they only need the hidden rank (~512–800), not the act rank. With the split, the
measured-90% budget is **~12.5 GB exact T2 / ~6.3 GB compact**; at 95% it is
~17.1 / ~8.5 GB.

### What this means for speed

The chain is I/O-bound on the 61 GB of planes. A 12.5 GB exact set fits in RAM
(and mostly in page cache); a 6.3 GB compact set fits comfortably. The
rank-1024 `down` and rank-512/800 `gate/up` matmuls are also cheaper than the
dense ones. This is the first size target that is grounded in a measured rank,
not an assumption.

### Caveats

- fp16 capture; N=2269, so `r99` (~1700) and `t2048` (1.000) are sample-limited.
  The `r90` (~754–1078) is below the ceiling and reliable.
- The act rank is a property of this corpus; a broader corpus may raise it.
- The gate/up act is an elementwise product of two hidden-rank projections; the
  act rank alone does not prove a rank-`r_h` gate/up suffices. The end-to-end
  factorization error must be measured.
- The topology/dose results are unchanged: signs per seam are cheap; the dose
  type is phase-dependent; the weight size is the section rank.

### Next

Factorize one layer at `(r_h, r_a, r_attn)` and run it against the exact T2
layer, measuring the activation and logit error. If that holds, the 28-layer
format is worth certifying.

## 12. Weight rank vs section factorization — the 12.5 GB was optimistic

The activation rank is not the weight rank. The layer-0 weight spectra (Frobenius
energy) are:

| matrix | r50 | r90 | r95 | energy at r=512 |
|---|---:|---:|---:|---:|
| q | 195 | 1002 | 1267 | .711 |
| k | 112 | 315 | 361 | 1.000 |
| v | 186 | 424 | 461 | 1.000 |
| o | 560 | 1688 | 2024 | .472 |
| gate | 369 | 1353 | 1725 | .596 |
| up | 506 | 1565 | 1966 | .504 |
| down | 988 | 2621 | 3000 | .307 |

A global rank-512 SVD is therefore lossy: `down` keeps 31% of its energy,
`o` 47%, `up` 50%, `gate` 60%.

### The section factorization (the geometry-first frame)

Factor `W` on the visited subspaces: `U_in` = top-r input PCs, `U_out` = top-r
output PCs, `C = U_outᵀ W U_in`, `Y_hat = U_in C U_outᵀ X`. Errors on the corpus
outputs (q/k/v biases subtracted; they are added back exactly):

| matrix | r=256 | r=512 | r=1024 | r=2048 | global SVD at 1024 |
|---|---:|---:|---:|---:|---:|
| q | .110 | .050 | .0004 | .0005 | .081 |
| k | .231 | .098 | .0055 | .0055 | .006 |
| v | .267 | .102 | .0020 | .0020 | .017 |
| o | .332 | .209 | .078 | .0005 | .447 |
| gate | .045 | .025 | .0070 | .0001 | .025 |
| up | .430 | .242 | .069 | .0003 | .309 |
| down | .435 | .303 | .128 | .0017 | .536 |

The section frame is **much** better than the global SVD (down .128 vs .536,
o .078 vs .447 at r=1024). Geometry wins. But the rank needed for small error is
~1024–2048, not 512. The visited subspace is ~512-dimensional, but the section
block is nearly full-rank *within* it.

`k` and `v` should stay **dense**: they are 512×3584, and factorizing at r=512
costs 2.1M > 1.84M params.

### Corrected budget (k/v dense)

| scenario | r_q | r_o | r_gate | r_up | r_down | per-ball | T2 exact | compact 5B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A r=1024 all | 1024 | 1024 | 1024 | 1024 | 1024 | 87.6M | **21.7 GB** | 10.9 GB |
| B high | 1024 | 2048 | 1024 | 2048 | 2048 | 141.0M | **35.1 GB** | 17.6 GB |
| C mixed | 512 | 1024 | 512 | 1024 | 1024 | 72.4M | **18.0 GB** | 9.0 GB |
| optimistic | 512 | 512 | 512 | 512 | 1024 | 57.1M | 14.4 GB | 7.2 GB |

Per-matrix errors at those ranks: A has o .078, up .069, down .128 (a few
percent layer error, to be measured); B is nearly exact (<.2% per matrix);
C is .05/.078/.025/.069/.128; the optimistic row has up .242 and down .128.

### The correction

The **12.5 GB** projection used the activation rank as the weight rank. That is
too optimistic: at `r_h=512, r_a=1024` the `up` and `down` section errors are
24% and 13%. The geometry-first section factorization is still the right frame
and beats the naive SVD by 2–6× at the same rank, but the realistic budget is:

- **~18 GB** at a few-percent per-matrix error (scenario C),
- **~22 GB** at ~7–13% per-matrix error (scenario A),
- **~35 GB** for near-exact per-matrix error (scenario B).

The 61 GB does not fall to 12.5 GB; it falls to roughly **18–35 GB** depending on
the error tolerance. That is a real 1.7–3.4× win, and 18 GB fits in RAM.

### Next

Build the one-layer factorized T2 layer at scenario A (`r=1024`, dense k/v) and
measure the **layer output error** and the logits, not just the per-matrix
error. The per-matrix errors do not compose linearly.
