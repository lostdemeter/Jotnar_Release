# Certifying a discovered framing — auto-discovery → cross-model certificate

`llm/tools/negation_certify_design.py`; Qwen2.5-1.5B, Qwen2.5-7B, Mistral-7B-v0.2.
Artifacts: `cert_design_<model>.json`, `cert_design_all.json`.

The auto-discovery loop (`frame_loop.py` via `frame_discover`) **accepted** two politeness
designs on Qwen-1.5B on a single split: `modal` (POLITE_MODAL vs RUDE_MODAL, e.g.
"Could you kindly note it." vs "You must note it.") and `please_listen`. This certifies
those *actual designs* the hard way: taken as declared, **5-fold held-out**, on three
models, gated on the design's own shared-prefix decision (polite vs rude marker) with a
Gaussian null.

Gate per fold: transfer ≥ 0.90, content ≥ 0.90, causal sign ≥ 0.90, |null| ≤ 0.5·shift.

## Result — both designs pass 5/5 on all three models

| model | design | pass | transfer | content | causal shift | sign | null |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | modal | **1.00** | 1.00 | 0.98 | +2.32 | 1.00 | −0.10 |
| Qwen2.5-1.5B | please_listen | **1.00** | 1.00 | 0.98 | +2.78 | 1.00 | −0.10 |
| Qwen2.5-7B | modal | **1.00** | 1.00 | 0.97 | +2.27 | 1.00 | −0.09 |
| Qwen2.5-7B | please_listen | **1.00** | 1.00 | 0.96 | +1.94 | 1.00 | −0.21 |
| **Mistral-7B-v0.2** | modal | **1.00** | 1.00 | 0.94 | +1.11 | 1.00 | +0.05 |
| **Mistral-7B-v0.2** | please_listen | **1.00** | 1.00 | 0.93 | +2.91 | 1.00 | +0.03 |

## The point

**The "Mistral register outlier" resolves by *design*, not capacity.** The generic
pre-registered gate (`Request:`/`Rewrite:` carriers on the 20 minimal pairs) failed
Mistral (0.20). But the discovered realizations (`modal`, `please_listen`) certify
**5/5 on Mistral too**. So Mistral *does* control politeness; the earlier failure was the
**realization of the contrast**, not the model's ability. This is exactly what the
discovery loop is for: find the realization that engages the control.

## Reading

> Auto-discovery proposed designs → the strict k-fold, cross-model gate certified two of
> them at 5/5 (transfer 1.0, content 0.93–0.98, causal sign 1.0, null small) **including
> Mistral**. The register control is real cross-model; it is **realization-dependent**.

## Honest limits

- Acceptance-lane; one decision (the polite/rude marker after a fixed base), fixed layer
  0.6n, small pair sets.
- The designs come from `frame_loop`'s candidate pools (human-written markers); the
  discovery selects/gates them, it doesn't invent free-form language.
- "Certified" here is the k-fold transfer/content/causal/null gate, not byte parity.

## Re-run

```
python llm/tools/negation_certify_design.py --models qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02 --designs modal,please_listen
```
