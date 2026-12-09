# Basis search at L19 — structured residual, no generalizable bilinear basis

`llm/tools/frame_wbp_basis.py`; MCP `frame_wbp_basis`; Mistral-7B-v0.2. Artifact:
`wbpbas_mistral-7b-v02_formal_positive_L19.json`.

The two-axis grid found the composition residual **structured at L19** (AR(2)=0.50) but the
product of the two projections null. So hold the site at L19 and search the **basis**: a
low-rank bilinear readout on the post-move state —

```
features = [1, F, S] + {(h·e_a)(h·e_b)}   e = top-r PCA directions of the post-move states
```

rank selected on train; held-out; **random-basis decoy**; data-sufficiency guard
(`n_train ≥ 5·features`).

## Results (50 prompts, ~35 train / 15 test)

| rank | real train R² | real test R² | decoy test R² |
|---:|---:|---:|---:|
| 1 | +0.015 | −0.223 | −0.230 |
| 2 | +0.057 | −0.147 | −0.239 |
| 3 | — underpowered — | | |

**Verdict: `no-basis`** (best rank 2).

## Content-span sites (where the atlas says the structure is)

The wall atlas found the structure at the **content span**, earlier: Qwen-7B L11, Qwen-1.5B L14,
Mistral L19. Basis search there:

| model | layer | best rank | real train R² | real test R² | decoy test R² | verdict |
|---|---|---:|---:|---:|---:|---|
| Qwen-7B | L11 | 2 | +0.141 | −0.534 | +0.019 | **no-basis** |
| Qwen-1.5B | L14 | 2 | **+0.386** | **−6.156** | −0.075 | **no-basis** |
| Mistral | L19 | 2 | +0.197 | −0.385 | −0.457 | **no-basis** |

- **Even at the structured sites, the bilinear term overfits.** Train R² is positive (Qwen-1.5B
  rank-2 reaches **0.386**, the best train fit we have), but held-out collapses (−6.16). The
  decoys are often no worse.
- So the **"where" is confirmed** (content span, earlier layers) but the **"term" is absent**:
  the residual is not a low-order bilinear function of the two direction projections — for any
  model or position.
- This is the cleanest form of the wall: **real structure, no low-order term**, across models and
  sites.

## Nonlinear readout (MLP) — the decisive last family

Same content sites; MLP on `[F, S, top-4 PCA]` of the post-move state, label-shuffled decoy:

| model | layer | MLP train R² | MLP test R² | decoy test R² | verdict |
|---|---|---:|---:|---:|---|
| Qwen-7B | L11 | 0.96 | −2.60 | −0.71 | **no-mlp** |
| Qwen-1.5B | L14 | 0.95 | −3.67 | −9.79 | **no-mlp** |
| Mistral | L19 | 0.94 | −3.64 | −17.09 | **no-mlp** |

- The MLP **memorizes training** (R² 0.94–0.96) and **collapses on held-out** (−2.6 to −3.7).
  The shuffled-label decoy is no better (often far worse), so the fit is not the signal.
- **No functional family generalizes** at the structured sites: linear ✗, bilinear ✗, nonlinear ✗.

## Conclusion — mechanism-level

The residual structure is **real** (high AR(2) at the content span, model-specific), but **no
readout of the two direction projections generalizes**. So the conjunction is **computed by the
network, not represented as a function of the two directions** at these sites. The composition
line closes with a clean boundary: *the wall is real, the term is mechanism-level.*

## Reading

- **At the structured site, the bilinear family still doesn't generalize.** Train R² is
  positive (+0.057 at rank 2) but held-out R² is negative (−0.147): it overfits even with 50
  prompts.
- The real basis **beats the random decoy** (−0.147 vs −0.239) — so it is not noise — but
  neither predicts. "Better than random" is not "a basis."
- So the AR(2)=0.50 structure at L19 is **not** captured by a low-rank bilinear function of the
  post-move state. The "piece of an equation" is still only the **site** (L19), not the term.

## Status of the search

Across the bases tried — elementwise product, Hadamard-rotated products, low-rank PCA
bilinear — **none generalizes**. The wall is genuine in this representation/family. Remaining:

- a **nonlinear (MLP) readout** on `[F, S]` or on the post-move state (small, guarded);
- **token/span** features (not just the last token);
- or conclude the conjunction is **mechanism-level** at this scale/model.

## Re-run

```
python llm/tools/frame_wbp_basis.py --model mistral-7b-v02 --layer 19 --samples 2 --ranks 1,2,3
```
