#!/usr/bin/env python3
"""Hard constrained decoder: force BOTH marker classes, then ask if the result is coherent.

This is the boundary test. If the model can co-express formal + positive, then constraining the
decoder to emit one formal token and one positive token mid-sequence should still produce fluent
text. If forcing both produces repetition / gibberish, the model cannot co-express — a mechanism
fact, not a search-policy one.

At scheduled steps the decoder masks all logits except the required marker class (the model then
picks the best marker token). After generation we measure:
  - both markers present (by construction)
  - fluency: mean token log-prob of the text under the model (teacher-forced, no constraint)
  - repetition / diversity
and compare to unconstrained samples from the same prompt.

    python llm/tools/frame_decode_constrain.py --model mistral-7b-v02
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--prompt", default="Write a short message to a colleague about the budget:\nMessage:")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--markers", default="both", choices=["none", "formal", "positive", "both"],
                    help="which marker classes to force (2, 1, or 0 constraints)")
    ap.add_argument("--tag", default="", help="suffix for the artifact name")
    ap.add_argument("--out", default=str(REPO / "target" / "decode-constrain"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    m_f, m_s = fsd.formality, fsd.polarity
    FORMAL, POS = fsd.FORMAL, fsd.POS

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
    import torch.nn.functional as F

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    vocab = model.get_output_embeddings().weight.shape[0]
    prompt_len = len(tok(a.prompt)["input_ids"])

    def token_set(words):
        ids = set()
        for w in words:
            for pre in (" ", ""):
                t = tok(pre + w, add_special_tokens=False)["input_ids"]
                if len(t) == 1:
                    ids.add(t[0])
        return sorted(ids)

    f_ids, s_ids = token_set(FORMAL), token_set(POS)
    fmask = torch.full((vocab,), -1e9, device=a.device); fmask[f_ids] = 0.0
    smask = torch.full((vocab,), -1e9, device=a.device); smask[s_ids] = 0.0

    fstep, sstep = max(1, a.max_new // 3), max(1, (2 * a.max_new) // 3)
    force_f = a.markers in ("formal", "both")
    force_s = a.markers in ("positive", "both")

    class ForceMarkers(LogitsProcessor):
        def __call__(self, input_ids, scores):
            for r in range(input_ids.shape[0]):
                step = input_ids.shape[1] - prompt_len
                pre = tok.decode(input_ids[r].tolist(), skip_special_tokens=True).lower()
                words = set(re.findall(r"[a-z]+", pre))
                if force_f and step == fstep and not (words & FORMAL):
                    scores[r] = scores[r] + fmask
                if force_s and step == sstep and not (words & POS):
                    scores[r] = scores[r] + smask
            return scores

    def gen(use_constraint, seed):
        ids = tok(a.prompt, return_tensors="pt").input_ids.to(a.device)
        torch.manual_seed(seed)
        kw = dict(max_new_tokens=a.max_new, do_sample=True, temperature=a.temperature,
                  num_return_sequences=a.samples, pad_token_id=tok.eos_token_id)
        if use_constraint:
            kw["logits_processor"] = LogitsProcessorList([ForceMarkers()])
        with torch.no_grad():
            o = model.generate(ids, **kw)
        return [tok.decode(o[j, ids.shape[1]:], skip_special_tokens=True).strip() for j in range(o.shape[0])]

    def text_nll(text):
        full = tok(a.prompt + text, return_tensors="pt", truncation=True, max_length=200).to(a.device)
        with torch.no_grad():
            lg = model(**full).logits[:, :-1].float()
        tgt = full["input_ids"][:, 1:]
        lp = F.log_softmax(lg, -1).gather(-1, tgt[..., None]).squeeze(-1)
        per = lp[0, prompt_len - 1:]
        return float(per.mean()) if per.numel() else None

    def metrics(texts):
        present_f = [bool(set(re.findall(r"[a-z]+", t.lower())) & FORMAL) for t in texts]
        present_s = [bool(set(re.findall(r"[a-z]+", t.lower())) & POS) for t in texts]
        nlls = [text_nll(t) for t in texts]
        rep = [fsd.degenerate(t) for t in texts]
        return {"both": float(np.mean([pf and ps for pf, ps in zip(present_f, present_s)])),
                "formal": float(np.mean(present_f)), "sentiment": float(np.mean(present_s)),
                "nll": float(np.mean([x for x in nlls if x is not None])),
                "rep": float(np.mean(rep)),
                "f_marker": float(np.mean([m_f(t) for t in texts])),
                "s_marker": float(np.mean([m_s(t) for t in texts]))}

    base = gen(False, 10)
    con = gen(force_f or force_s, 20)
    mb, mc = metrics(base), metrics(con)
    res = {"model": name, "prompt": a.prompt, "samples": a.samples, "max_new": a.max_new,
           "force_steps": [fstep, sstep], "baseline": mb, "constrained": mc,
           "baseline_texts": base, "constrained_texts": con}
    nll_drop = (mb["nll"] - mc["nll"]) if (mc["nll"] is not None and mb["nll"] is not None) else None
    coexpress = (mc["both"] >= 1.0 and mc["rep"] <= 0.2)
    if not coexpress:
        verdict = "forced-degraded"
    elif nll_drop is not None and nll_drop > 3.0:
        verdict = "degraded"
    elif nll_drop is not None and nll_drop > 1.0:
        verdict = "readable-but-degraded"
    else:
        verdict = "coherent-coexpression"
    res["nll_drop"] = nll_drop
    res["verdict"] = verdict
    print(f"== hard-constrained decoder {name} ==", flush=True)
    print(f"   baseline   : both {mb['both']:.2f} F {mb['formal']:.2f} S {mb['sentiment']:.2f} "
          f"nll {mb['nll']:.2f} rep {mb['rep']:.2f}", flush=True)
    print(f"   constrained: both {mc['both']:.2f} F {mc['formal']:.2f} S {mc['sentiment']:.2f} "
          f"nll {mc['nll']:.2f} rep {mc['rep']:.2f}  (nll drop {nll_drop:+.2f})", flush=True)
    print(f"   verdict: {res['verdict']}", flush=True)
    for t in con[:6]:
        print(f"     {t!r}", flush=True)
    res["markers"] = a.markers
    tag = f"_{a.tag}" if a.tag else ""
    (out / f"constrain_{a.model}{tag}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"constrain_{a.model}{tag}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
