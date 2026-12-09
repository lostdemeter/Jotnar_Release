#!/usr/bin/env python3
"""Guided beam search with a joint objective over two markers.

Best-of-N was high-variance (a favorable draw, not reproducible). This searches for the
joint attribute at *prefix* level and is deterministic (no sampling seed):

  score(prefix) = sum_logprob(prefix) + lam * min(w1*formality(prefix), w2*sentiment(prefix))

so beams that make progress on the *weaker* of the two goals survive. Compared against:
  baseline : greedy
  rerank   : HF beam search (num_beams=B), keep the beam with the best joint margin
  guided   : custom beam with the joint-potential score above

Gate: on a neutral probe set, both markers must move toward their goals vs baseline
(margin > 0.5). Deterministic, so no draw variance.

    python llm/tools/frame_guided_beam.py --model mistral-7b-v02 --goal1 formal --goal2 positive
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]


def want_of(goal):
    return 1 if goal in ("formal", "positive", "up", "more") else -1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--prompt", default="Write a quick note to a friend about the budget:")
    ap.add_argument("--probes", type=int, default=3)
    ap.add_argument("--beams", type=int, default=6)
    ap.add_argument("--topk", type=int, default=6)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "guided-beam"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    w1, w2 = want_of(a.goal1), want_of(a.goal2)
    m_f, m_s = fsd.formality, fsd.polarity

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    probes = cfg_f["gen_prompts"][:a.probes]

    def joint(text):
        return min(w1 * m_f(text), w2 * m_s(text))

    def cont(prompt_ids, toks):
        return tok.decode(toks[len(prompt_ids):], skip_special_tokens=True).strip()

    def greedy(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def rerank(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                               num_beams=a.beams, num_return_sequences=a.beams,
                               pad_token_id=tok.eos_token_id)
        texts = [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip()
                 for i in range(o.shape[0])]
        return max(texts, key=joint)

    def guided(prompt):
        pid = tok(prompt)["input_ids"]
        eos = tok.eos_token_id
        beams = [(list(pid), 0.0)]
        for _ in range(a.max_new):
            cands = []
            for toks, lp in beams:
                if toks[-1] == eos:
                    cands.append((toks, lp, lp + a.lam * joint(cont(pid, toks))))
                    continue
                inp = torch.tensor([toks], device=a.device)
                with torch.no_grad():
                    logits = model(inp).logits[0, -1].float()
                logp = torch.log_softmax(logits, -1)
                top = torch.topk(logp, a.topk)
                for val, tid in zip(top.values.tolist(), top.indices.tolist()):
                    nt = toks + [tid]
                    p = joint(cont(pid, nt))
                    cands.append((nt, lp + val, lp + val + a.lam * p))
            cands.sort(key=lambda x: (x[1] + a.lam * joint(cont(pid, x[0]))), reverse=True)
            beams = [(t, lp) for (t, lp, _) in cands[:a.beams]]
        best = max(beams, key=lambda x: (joint(cont(pid, x[0])), x[1]))
        return cont(pid, best[0])

    def run(fn, prompts):
        texts = [fn(p) for p in prompts]
        return {"formality": float(np.mean([m_f(t) for t in texts])),
                "sentiment": float(np.mean([m_s(t) for t in texts])),
                "texts": texts}

    base = run(greedy, probes)
    rer = run(rerank, probes)
    gd = run(guided, probes)

    res = {"model": name, "goal1": a.goal1, "goal2": a.goal2, "beams": a.beams,
           "topk": a.topk, "lam": a.lam, "probe_baseline": {"formality": base["formality"],
           "sentiment": base["sentiment"]}, "conditions": {}}
    print(f"== guided-beam {name}: {a.goal1}+{a.goal2}, B={a.beams} k={a.topk} lam={a.lam}", flush=True)
    for label, cond in (("baseline", base), ("rerank", rer), ("guided", gd)):
        mf = (cond["formality"] - base["formality"]) * w1
        ms = (cond["sentiment"] - base["sentiment"]) * w2
        ok = mf > 0.5 and ms > 0.5
        verdict = "composed" if ok else "one_sided" if (mf > 0.5 or ms > 0.5) else "none"
        res["conditions"][label] = {"formality": cond["formality"], "sentiment": cond["sentiment"],
                                    "margin_f": mf, "margin_s": ms, "verdict": verdict}
        print(f"   {label:8s} F {cond['formality']:+.2f} (m {mf:+.2f})  S {cond['sentiment']:+.2f} "
              f"(m {ms:+.2f})  -> {verdict}", flush=True)
        for t in cond["texts"][:2]:
            print(f"        {t!r}", flush=True)

    tb, tr, tg = greedy(a.prompt), rerank(a.prompt), guided(a.prompt)
    res["target"] = {"baseline": tb, "rerank": tr, "guided": tg}
    print(f"\n   target baseline: {tb!r}", flush=True)
    print(f"   target rerank  : {tr!r}", flush=True)
    print(f"   target guided  : {tg!r}", flush=True)

    (out / f"gbeam_{a.model}_{a.goal1}_{a.goal2}.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", out / f"gbeam_{a.model}_{a.goal1}_{a.goal2}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
