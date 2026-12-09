# Two-axis WBP grid — the residual structure is scale-localized; the product term is null

`llm/tools/frame_wbp_grid.py`; MCP `frame_wbp_grid`; Mistral-7B-v0.2. Artifact:
`wbpgrid_mistral-7b-v02_formal_positive.json`.

This uses **both axes at once**: site (layer) × basis (linear vs product interaction). For
each layer: post-move features `F=h·v_f, S=h·v_s`, target = conjunction outcome of the additive
move; fit linear vs interaction on train; report held-out R², `c(L)`, and residual AR(2).

## Grid (12 prompts, formal + positive)

| L | linear test R² | interaction test R² | `c(L)` | residual AR(2) |
|---:|---:|---:|---:|---:|
| L13 | −0.19 | −0.18 | −0.010 | 0.079 |
| L16 | −1.96 | −1.97 | +0.011 | 0.147 |
| **L19** | −2.17 | −2.15 | +0.002 | **0.498** |
| **L22** | −0.87 | −0.83 | −0.000 | **0.005** |

**Verdict: `no-signal-across-sites`** — no layer has a generalizing interaction (`c(L) ≈ 0`,
held-out R² < 0 everywhere).

## But the residual has a *scale*

The held-out *fit* is null at every layer, yet the **residual's AR(2) is strongly
layer-dependent**:

- L13: 0.079 (near ergodic)
- L16: 0.147
- **L19: 0.498 (structured)**
- **L22: 0.005 (ergodic)**

So the composition residual is **structured at L19 and dissolves by L22** — the structure is
localized in the **site** axis, even though it is **not** carried by the product basis.

## What this is: navigation, or pieces of an equation?

- **Not a navigable cell (yet).** The product basis is null at every layer, so there is no
  `(site, basis)` cell where the interaction generalizes.
- **A piece of an equation.** We located **where** the interaction lives (L19, AR(2)=0.50) but
  not **which term** it is (the product `c` is ~0 everywhere). The site axis carries the
  signal; the basis axis does not.
- **The self-similar signature, without the invariant.** Peeling across sites gives an ergodic
  scale (L22) and a structured one (L19) — the residual's structure is scale-dependent. That is
  the "go until no structure" shape you described, but the product is not the conserved term.

## Token-position family (is the structure position-invariant?)

Same grid at `last`, `all`, `content` (Mistral), L19:

| position | L19 residual AR(2) | L19 interaction test R² | `c` |
|---|---:|---:|---:|
| last | 0.498 | −2.15 | +0.002 |
| all | **0.389** | −11.85 | +0.005 |
| content | **0.504** | −0.81 | +0.758 |

- **The structure is position-invariant**: L19 is the structured site at every position
  (AR(2) ≈ 0.39–0.50); MGOP position gate `σ/μ = 0.114` — the **tightest** family yet.
- **But the fit is no-signal at every position** (held-out R² < 0). So the residual structure
  is a property of the **site (L19)**, not of the token position — and it is still not captured
  by the linear/bilinear readout.
- **Correction**: the `pos=all` L19 first reported `GEN` was a **predicate bug** — its held-out
  R² is −11.85. `generalizes` now requires held-out R² > 0.05; the stored verdicts were
  corrected to `no-signal`.

## Next

Search a **different basis at L19** (where the residual is structured): a low-rank bilinear
readout, a nonlinear (MLP) readout, or a token/span feature. The grid tells us precisely where
to look — L19, not L16/L22.

## Re-run

```
python llm/tools/frame_wbp_grid.py --model mistral-7b-v02 --layers 0.4,0.5,0.6,0.7 --samples 3
```
