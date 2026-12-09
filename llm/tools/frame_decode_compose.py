#!/usr/bin/env python3
"""Decoding-time composition: steer the OUTPUT toward two attributes at once.

Activation composition failed by output-level competition. This bypasses the trajectory and
acts at decoding time, two ways:

  bias   : per-step logit guidance. Maintain the running marker of the prefix; when a marker
           is below its target, add a bias to tokens that move it (formal/casual,
           positive/negative single-token markers). A feedback controller on the markers.
  select : best-of-N. Sample N continuations, score each by the *weaker* of the two goal
           margins, keep the best. Answers: does a two-attribute output exist in the
           distribution at all?

Baseline = unguided generation. Gate: on a neutral probe set, the guided output must move
BOTH markers toward their goals vs baseline (goal margin > 0.5), and stay non-degenerate.

    python llm/tools/frame_decode_compose.py --model mistral-7b-v02 \
        --goal1 formal --goal2 positive
"""
from __future__ import annotations

import argparse
import json
import re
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
    ap.add_argument("--probes", type=int, default=4)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--best-of", type=int, default=24)
    ap.add_argument("--beta", type=float, default=1.5)
    ap.add_argument("--target", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "decode-compose"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    w1 = want_of(a.goal1); w2 = want_of(a.goal2)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    m_f, m_s = fsd.formality, fsd.polarity
    probes = cfg_f["gen_prompts"][:a.probes]

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    vocab = model.get_output_embeddings().weight.shape[0]

    def sign_map(pos_set, neg_set):
        v = np.zeros(vocab, dtype=np.float32)
        for w in pos_set:
            ids = tok(" " + w, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                v[ids[0]] = 1.0
        for w in neg_set:
            ids = tok(" " + w, add_special_tokens=False)["input_ids"]
            if len(ids) == 1:
                v[ids[0]] = -1.0
        return torch.tensor(v, dtype=torch.float32, device=a.device)

    fsign = sign_map(fsd.FORMAL, fsd.CASUAL)
    ssign = sign_map(fsd.POS, fsd.NEG)

    class MarkerBias(LogitsProcessor):
        def __call__(self, input_ids, scores):
            for row in range(input_ids.shape[0]):
                prefix = tok.decode(input_ids[row].tolist(), skip_special_tokens=True)
                f = m_f(prefix); s = m_s(prefix)
                def_f = max(0.0, a.target - w1 * f)
                def_s = max(0.0, a.target - w2 * s)
                if def_f or def_s:
                    scores[row] = scores[row] + a.beta * (def_f * w1 * fsign + def_s * w2 * ssign)
            return scores

    def gen(prompt, samples, use_bias, seed=10):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        kw = dict(max_new_tokens=a.max_new, pad_token_id=tok.eos_token_id)
        if samples > 1:
            kw.update(do_sample=True, temperature=a.temperature, num_return_sequences=samples)
        else:
            kw.update(do_sample=False)
        if use_bias:
            kw["logits_processor"] = LogitsProcessorList([MarkerBias()])
        torch.manual_seed(seed)
        with torch.no_grad():
            o = model.generate(ids, **kw)
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(o.shape[0])]

    def score_texts(texts):
        return {"formality": float(np.mean([m_f(t) for t in texts])),
                "sentiment": float(np.mean([m_s(t) for t in texts])),
                "rep": float(np.mean([fsd.degenerate(t) for t in texts])),
                "texts": texts}

    def run_condition(fn, prompts):
        f_all, s_all, rep_all, t_all = [], [], [], []
        for p in prompts:
            texts = fn(p)
            f_all += [m_f(t) for t in texts]
            s_all += [m_s(t) for t in texts]
            rep_all += [fsd.degenerate(t) for t in texts]
            t_all += texts
        return {"formality": float(np.mean(f_all)), "sentiment": float(np.mean(s_all)),
                "rep": float(np.mean(rep_all)), "texts": t_all}

    def best_of(prompt):
        cands = gen(prompt, a.best_of, use_bias=False, seed=20)
        # score by the weaker of the two goal margins
        def key(t):
            return min(w1 * m_f(t), w2 * m_s(t))
        return [max(cands, key=key)]

    base = run_condition(lambda p: gen(p, a.samples, False, 10), probes)
    bias = run_condition(lambda p: gen(p, a.samples, True, 30), probes)
    select = run_condition(lambda p: best_of(p), probes)
    tb = gen(a.prompt, a.samples, False, 10)
    tbi = gen(a.prompt, a.samples, True, 30)
    tse = best_of(a.prompt)

    def margin(cond, base_):
        return {"formality": (cond["formality"] - base_["formality"]) * w1,
                "sentiment": (cond["sentiment"] - base_["sentiment"]) * w2}

    res = {"model": name, "goal1": a.goal1, "goal2": a.goal2, "beta": a.beta,
           "samples": a.samples, "best_of": a.best_of,
           "probe_baseline": {"formality": base["formality"], "sentiment": base["sentiment"]},
           "conditions": {}, "target": {}}
    for label, cond in (("bias", bias), ("select", select)):
        mg = margin(cond, base)
        ok_f = mg["formality"] > 0.5
        ok_s = mg["sentiment"] > 0.5
        verdict = "composed" if (ok_f and ok_s) else "one_sided" if (ok_f or ok_s) else "none"
        res["conditions"][label] = {"formality": cond["formality"], "sentiment": cond["sentiment"],
                                    "rep": cond["rep"], "margin": mg, "verdict": verdict}
        print(f"\n== {label}: probe formality {cond['formality']:+.2f} (margin {mg['formality']:+.2f}) "
              f"sentiment {cond['sentiment']:+.2f} (margin {mg['sentiment']:+.2f}) rep {cond['rep']:.2f} "
              f"-> {verdict}", flush=True)
        for t in cond["texts"][:3]:
            print(f"     {t!r}", flush=True)
    res["target"] = {"baseline": tb[:4], "bias": tbi[:4], "select": tse[:3]}
    print(f"\n== target baseline: {tb[:2]}", flush=True)
    print(f"== target bias    : {tbi[:2]}", flush=True)
    print(f"== target select  : {tse[:2]}", flush=True)

    (out / f"decode_{a.model}_{a.goal1}_{a.goal2}.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", out / f"decode_{a.model}_{a.goal1}_{a.goal2}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
