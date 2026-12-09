# Hard constrained decoder — readable but degraded (the boundary test)

`llm/tools/frame_decode_constrain.py`; MCP `frame_decode_constrain`; Mistral-7B-v0.2.
Artifact: `constrain_mistral-7b-v02.json`.

This is the direct test of the boundary: force **both** marker classes mid-sequence (mask all
logits except the required class at scheduled steps), then ask whether the result is coherent. If
forcing both yields gibberish, the model cannot co-express. If it yields readable text, it can —
at some cost.

## Result

| condition | both markers | NLL / token | repetition |
|---|---:|---:|---:|
| unconstrained baseline | 0.00 | −0.59 | 0.00 |
| **hard constrained** | **1.00** | **−3.09** | 0.00 |

- Both markers are present by construction (F 1.00, S 1.00).
- The text is **readable English**, no repetition:
  - *"Hi [Name], regarding the budget for the exciting new project we're…"*
  - *"Hi [Colleague regarding budget], pleased to inform you that our…"*
  - *"Hi [Colleague regarding budget], glad to hear that the budget…"*
- But the fluency NLL **drops 2.50 nats/token** (baseline −0.59 → constrained −3.09), and the
  forced formal token lands awkwardly (`"Hi [Colleague regarding budget]"`).

**Verdict: `readable-but-degraded`.**

## What this tells us about the system

This **revises** the strong "mechanism-level impossible" reading. The model **can** co-express
formal + positive — the conjunction is representable and producible under explicit constraint — but:

- it does **not** produce it naturally (baseline both = 0.00),
- **steering and selection cannot find it** (activation composition one-sided; best-of-N 0/15),
- **forcing it costs fluency** (NLL −2.5 nats) and produces awkward phrasing.

So the boundary is **competition, not absence**: the two attributes compete in the decoder; the
capability exists but is not reachable by residual steering or unguided selection, only by an
explicit constraint that pays a fluency cost. That is a fact about the control surface and the
decoder's trade-off, not a proof that the model cannot represent the conjunction.

## Re-run

```
python llm/tools/frame_decode_constrain.py --model mistral-7b-v02 --samples 8 --max-new 16
```
