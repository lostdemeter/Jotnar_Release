# Downcasting a 4-torus — slice is exact, projection is a gauge choice

`llm/tools/torus_downcast.py`.

"Keep downcasting a 4D torus and see what we find." Two downcasts are different:

## Slice (exact)

Fix circles one at a time:

| object | first Betti number b₁ |
|---|---:|
| T⁴ | 4 |
| T³ | 3 |
| T² | 2 |
| S¹ | 1 |
| point | 0 |

This is exact: a slice of T⁴ is T³, then T², then S¹, then a point. The b₁ drops by
one at each step (Pascal row of the torus: b_k(T^n) = C(n,k)).

**A slice of T⁴ is T³, not a sphere.** The "instantaneous sphere" needs a sphere
bundle / foliation by S², not a torus. That was the leap in the original chain;
the downcast itself is clean.

## Projection (PCA) is not canonical

The four circle planes of T⁴ have **equal variance** (PCA top eigenvalues ≈
0.137, 0.137, … in four pairs). So the top-2 / top-3 subspace is **degenerate**:
PCA has no unique choice of which circle plane to project onto. The 2-D occupancy
estimate is unstable (4 components / 4 holes, an artefact of the degenerate
projection), while the 1-D estimate is 2 components — both symptoms of the same
degeneracy.

So "downcast by PCA" is a **gauge/section choice**, not a canonical operation. To
downcast meaningfully you must **declare the section** (which circle plane, which
quotient, which slice), exactly as the reverse bridge needs a declared section of
the fiber.

## What this says

- **Slice downcast is exact and gives the torus Betti sequence 4,3,2,1,0.**
- **PCA downcast is ambiguous** when the torus is symmetric; the shape you "find"
  depends on the gauge you pick.
- The "instantaneous sphere" is not a slice of T⁴; it requires a sphere bundle.
- The right next step is a **declared section**: choose the slice/quotient (e.g.,
  the circle plane, or a φ-lattice direction) and then ask what shape the model's
  fiber takes at each declared downcast.

## Honest limits

- The slice b₁ is exact mathematics; the 2-D occupancy is a coarse, unstable
  estimate (no homology library installed).
- "PCA is degenerate" is the point: with equal circle variances, the projection is
  not unique.
- Measurement/mathematics, not a certificate.

## Re-run

```
python llm/tools/torus_downcast.py
```
