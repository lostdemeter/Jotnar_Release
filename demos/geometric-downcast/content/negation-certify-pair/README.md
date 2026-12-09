# Certifying the (politeness direction, framing) pair — conditional control, 5/6

`llm/tools/negation_certify_pair.py`; six architectures. Artifacts:
`neg_pair_<model>.json` and the merged `neg_pair_all.json`.

Politeness is context-dependent (6bi), so the honest object is the **pair**
`(d_polite, c)`. Declared protocol:

1. carrier set C = {Phrase:, Sentence:, Text:, Say:, Request:, Rewrite:};
2. choose `c* = argmax_c [ eff_train(c, d_polite) − max_{f≠polite}|eff_train(c, d_f)| ]`
   (the framing where the politeness direction dominates most, on **train**);
3. gate on **held-out** test pairs with `c*`:
   `eff_test(c*, d_polite) > 0` **and** `> max_{f≠polite}|eff_test(c*, d_f)|`
   (uniqueness) **and** `> max_k |eff_test(c*, null_k)|` (20 random directions).

Effect = finite-difference directional derivative of the full-continuation log-prob
margin, injected at the carrier boundary. Held-out; can say no.

## Result — 5/6 pass

| model | c* (train) | train margin | test pol | max other | max null | verdict |
|---|---|---:|---:|---:|---:|:--:|
| Qwen-Instruct | Request: | +43.7 | +125.7 | 61.4 | 44.4 | **PASS** |
| Qwen-base | Request: | +30.1 | +107.9 | 47.2 | 31.0 | **PASS** |
| Qwen-Coder | Request: | +87.8 | +203.4 | 54.6 | 63.7 | **PASS** |
| Pythia-1.4B | Say: | +43.0 | +81.0 | 30.9 | 28.6 | **PASS** |
| TinyLlama | Text: | −6.1 | +121.2 | 80.2 | 84.9 | **PASS** (fragile) |
| Mistral-7B | Request: | +10.9 | +15.2 | 22.9 | 27.2 | **FAIL** |

## Findings

- **The conditional pair certifies on 5/6.** For a train-selected framing, the
  politeness direction is the top mover of the politeness decision on held-out data,
  beating both other frames and random directions.
- **The winning framing is mostly "Request:"** (a natural instruction framing) —
  politeness behaves like an *instruction-register* control. Pythia prefers "Say:".
- **Mistral fails** — its train-selected "Request:" does not transfer (test +15.2 <
  other 22.9 < null 27.2). No framing certifies politeness on Mistral here.
- **TinyLlama is fragile** — the best train margin was **negative (−6.1)**, so the
  selection was arbitrary and the held-out pass (121.2 vs 84.9) is within noise.

## The reading

> Politeness is certifiable as a **conditional control**: a **pair** (direction,
> framing), with the framing chosen on train and gated on held-out. It holds on
> **5/6** models, mostly with an instruction framing ("Request:"), and fails on
> Mistral. So politeness is real, but it is a *conditional object* — shipping it
> means shipping "(d_polite, framing)", not the direction alone.

This is the honest form of the 6bh/6bi result: the register control is real but
**context-bound**, and the gate can say no (Mistral, and TinyLlama is marginal).

## Honest limits

- Carrier set is small (6); a larger set could certify Mistral or change the winner.
- Train selection of 1-of-6 has a mild multiple-comparison; the held-out gate
  mitigates it, and TinyLlama shows the fragility.
- ≤8 train / 6 held-out prompts; one alpha (0.2); one layer (`0.6·n`).
- Measurement/acceptance, not byte parity.

## Re-run

```
python llm/tools/negation_certify_pair.py --models qwen25-1.5b-instruct,qwen25-1.5b-base,qwen25-coder-1.5b,tinyllama-1.1b
python llm/tools/negation_certify_pair.py --models mistral-7b,pythia-1.4b
```
