# Decoding-time selection — pass rate 0%

`llm/tools/frame_decode_passrate.py`; MCP `frame_decode_passrate`; Mistral-7B-v0.2. Artifact:
`passrate_mistral-7b-v02_formal_positive.json`.

The single-draw `composed` result was a favorable draw. This measures the honest quantity: over
**15 draws** (5 seeds × 3 probes) of **best-of-24**, how often does the selected continuation move
**both** markers > 0.5 vs the unguided baseline?

## Result

- **Overall pass rate: 0.00** (0 / 15).
- Formality margin: min +0.50, max +1.50, **mean +0.77** — formality is easy.
- Sentiment margin: min −0.50, max +0.75, **mean +0.12** — sentiment is the **bottleneck**.

So best-of-N selection does **not** reliably compose: it almost always gets formality and almost
never gets sentiment. The earlier `composed` draw (S +0.62) was lucky.

## Reading

Combined with the residual-steering result (no functional family generalizes), the boundary is
now complete:

| mechanism | result |
|---|---|
| activation composition | one-sided |
| per-step logit bias | none |
| best-of-N selection (single draw) | composed once |
| **best-of-N selection (15 draws)** | **0% pass** |
| linear / bilinear / MLP readout of the directions | no term (mechanism-level) |

**Two-attribute control is not achieved by any method tried.** The sentiment axis is the
bottleneck: the formal register wins the competition, and no selection or low-order term recovers
the conjunction. The remaining untried option is a **hard constrained decoder** (force marker
tokens), which would guarantee presence at a fluency cost — but the evidence says this is a
mechanism-level limitation, not a search-policy one.

## Re-run

```
python llm/tools/frame_decode_passrate.py --model mistral-7b-v02 --goal1 formal --goal2 positive \
    --probes 3 --draws 5 --best-of 24
```
