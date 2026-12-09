# Uniqueness gate — diagonal-dominant cross-decision matrix (6/6)

`llm/tools/negation_certify_unique.py`; six architectures. Artifacts:
`neg_uniq_<model>.json` and the merged `neg_uniq_all.json`.

## The stricter question

6be proved each frame direction beats **chance** on its decision. This asks: is it
specific against **other frames**? Build the cross-decision matrix
`M[f][g]` = effect of frame *f*'s last-token direction on frame *g*'s decision
margin, held-out (directions from train, effects on test). Three decisions:

- negation: `logit(adj) − logit(not)` on `"The {n} is"`
- certainty: `logit(certain) − logit(possible)` on `"It is"`
- tense: `logit(walks) − logit(walked)` on `"The {n}"`

Directions: negation, certainty, tense, content (noun swap).

**Gate (uniqueness on the negation decision):** `M[neg][neg] > 0` and strictly
greater than `M[f][neg]` for every other direction `f`. Plus: diagonal dominance
(each decision's max effect is its own direction) and the column-normalised
off-diagonal (cross-talk).

## Reference matrix (Qwen-Instruct, ×1e3; rows = direction, cols = decision)

| dir | negation | certainty | tense |
|---|---:|---:|---:|
| negation | **+104.0** | +11.9 | −10.6 |
| certainty | +2.9 | **+136.1** | −9.9 |
| tense | +17.6 | −6.6 | **+106.0** |
| content | +9.5 | −46.9 | +31.1 |

Diagonal dominant: each frame's direction moves its own decision most; off-diagonal
max **0.29**.

## Result — 6/6 pass, all diagonal-dominant

| model | unique? | neg→neg | best other→neg | off-diag max |
|---|:--:|---:|---:|---:|
| Qwen-Instruct | **PASS** | +104.0 | +17.6 | 0.29 |
| Qwen-base | **PASS** | +91.5 | +9.4 | 0.25 |
| Qwen-Coder | **PASS** | +121.3 | +63.5 | 0.52 |
| TinyLlama | **PASS** | +408.3 | +151.5 | 0.73 |
| Mistral-7B | **PASS** | +450.7 | +122.1 | 0.27 |
| Pythia-1.4B | **PASS** | +96.7 | +38.9 | 0.40 |

- **Uniqueness 6/6**: the negation direction is the strict top mover of the negation
  decision on every model.
- **Diagonal dominance 6/6**: every decision's largest effect comes from its own
  frame's direction.
- **Cross-talk is model-dependent**: off-diagonal max 0.25–0.29 (Qwen-Instruct/base,
  Mistral — clean), 0.40 (Pythia), 0.52 (Coder), 0.73 (TinyLlama — entangled).

## The reading

> The frame structure is a **separable functional structure**: a diagonal-dominant
> matrix of directions × decisions. Each frame's direction is the top mover of its
> own decision, and the negation direction uniquely tops the negation decision. The
> residual off-diagonal is the entanglement, quantified per model (clean on
> Qwen-Instruct/base/Mistral; entangled on Coder/TinyLlama).

This is stronger than "beats chance": it is "beats the other frames." Acceptance
lane, held-out.

## Honest limits

- Decisions differ in site and margin; the matrix is column-normalised to compare
  across decisions (raw effects across decisions are not comparable in scale).
- `M[f][g] > 0` for same-sign frames (certainty) and mixed signs elsewhere
  (e.g. content negative) — the sign pattern itself is informative, not just the mag.
- One layer (`0.6·n`), 10 held-out prompts per decision.
- Measurement/acceptance; not byte parity.

## Re-run

```
python llm/tools/negation_certify_unique.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b --test-prompts 10
python llm/tools/negation_certify_unique.py --models mistral-7b,pythia-1.4b --test-prompts 10
```
