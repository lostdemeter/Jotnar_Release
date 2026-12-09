# Geometric transport — the frame is covariantly carried, but generically

`llm/tools/negation_geometry_transport.py`; six architectures. Artifacts:
`neg_geo_<model>.json` and the merged `neg_geo_all.json`.

Every prior metric was statistical (mean-pooled differences, cosines, thresholded
fractions). This treats the frame as geometry: the direction at layer L is a
tangent vector `v_L`; the network's layer-to-layer **connection** `Q_L` is the
orthogonal (Procrustes) map of the centred state cloud; parallel-transport `v_L`
and compare with `v_{L+1}`.

- `cos_raw` = `<v_L, v_{L+1}>` (statistics: the apparent drift)
- `cos_transport` = `<Q_Lᵀ v_L, v_{L+1}>` (geometry: after transport)
- nulls: `shuf` = a generic cloud-difference direction; `rand` = a global random
  direction.

## Result — geometry removes the drift, but generically

| model | raw | transport | shuffled | random | cumulative (first→last) |
|---|---:|---:|---:|---:|---:|
| Qwen-Instruct | +0.70 | **+1.00** | +0.96 | +0.13 | +0.97 |
| Qwen-base | +0.71 | **+1.00** | +0.97 | +0.13 | +0.98 |
| Qwen-Coder | +0.70 | **+1.00** | +0.96 | +0.13 | +0.97 |
| TinyLlama | +0.57 | **+1.00** | +0.96 | +0.09 | +0.97 |
| Mistral-7B | +0.72 | **+1.00** | +0.97 | +0.06 | +0.99 |
| Pythia-1.4B | +0.74 | **+1.00** | +0.98 | +0.12 | +0.99 |

Two things at once:

1. **The method point holds.** The statistical cosine says the frame "drifts" layer
   to layer (0.57–0.74). Under the network's own transport it is *invariant*
   (1.00 per step, 0.97–0.99 cumulative). The drift was the **coordinate rotation**,
   not a change of the frame. Statistics misled; geometry corrects it.

2. **But it is not frame-specific.** A generic cloud-difference direction also
   transports to **0.96–0.98**, while a random direction stays at **0.06–0.13**.
   So the invariant is the **state cloud's near-orthogonal transport** — any
   direction that is a difference of cloud points is covariantly carried. The frame
   isn't special; the cloud is.

## The reading

> The frame direction is **constant in the cloud's moving frame**; the raw cosine
> sees it move because the coordinate basis rotates. The geometric invariant is the
> *pair* (moving frame, fixed direction-in-frame) — which is exactly "navigational
> directions of an implied frame structure". But the invariance is a property of the
> representation cloud, not a privilege of negation: it is generic.

This is a **yes to the method, not yet to the two-site question**. This probe
transports along the **layer** axis; the mean-vs-last split is along the
**position/pooling** axis (centroid vs point). The layer transport does not touch
the pooling split.

## Honest limits

- Procrustes is one connection (best orthogonal fit of the cloud). Near-1 is partly
  because the cloud is nearly orthogonal and the frame is a cloud functional — hence
  the `shuf` null ≈ 0.96. The orthogonal structure is likely a property of the
  normalized residual stream (states on a sphere), not a deep invariant.
- The `rand` null (0.06–0.13) confirms the transport is a genuine rotation, not the
  identity.
- Measurement; the frame reading is interpretation.

## Next — the geometric version of the two-site question

Transport along the **position** axis: take the frame direction at each token
position and ask whether it is covariantly constant along the sequence. If so, the
mean-pooled and last-token directions are the same section over positions, and the
two-site split is a pooling artifact (geometry unifies it). If the frame direction
rotates along positions, the split is intrinsic.

## Re-run

```
python llm/tools/negation_geometry_transport.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_geometry_transport.py --models mistral-7b,pythia-1.4b
```
