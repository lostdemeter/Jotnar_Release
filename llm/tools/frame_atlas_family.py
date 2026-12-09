#!/usr/bin/env python3
"""Family-specific gates for the describe -> mine -> gate atlas.

Semantic family: content-matched pairs
  - formality:  "{b}. Accordingly." vs "{b}. Anyway."      (same content)
  - politeness: "{b}. Please, may I add a note." vs "{b}. Listen, add a note."
Syntactic family: causally testable pairs
  - certainty:  "It is certain that {b}." vs "It is possible that {b}."
  - negation:   "It is true that {b}." vs "It is not true that {b}."
  - intensity:  "I am <strong> that {b}." vs "I am <mild> that {b}."
  - tense / number: v1 shared-prefix pairs.

Specificity is within the family; the causal null is the mean over 5 Gaussian
draws (shift-compared).

    python llm/tools/frame_atlas_family.py --layer 14 --n 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import frame_battery as fb

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
STRONG_POS = ["delighted", "thrilled", "elated", "ecstatic", "overjoyed", "exultant"]
MILD_POS = ["pleased", "content", "glad", "satisfied", "fine", "okay"]
STRONG_NEG = ["devastated", "furious", "dismayed", "miserable", "heartbroken", "enraged"]
MILD_NEG = ["upset", "disappointed", "sad", "annoyed", "concerned", "unhappy"]
STRONG_NEG[1] = "furious"
DESC = {
    "sentiment": ("Rewrite this sentence with a clearly positive sentiment, keeping the content.",
                  "Rewrite this sentence with a clearly negative sentiment, keeping the content."),
    "formality": ("Rewrite this sentence in a formal, professional register.",
                  "Rewrite this sentence in a casual, informal register."),
    "politeness": ("Rewrite this sentence politely and courteously.",
                   "Rewrite this sentence bluntly and rudely."),
    "certainty": ("Rewrite this sentence as a definite, certain statement.",
                  "Rewrite this sentence as a tentative, uncertain statement."),
    "tense": ("Rewrite this sentence in the past tense.", "Rewrite this sentence in the future tense."),
    "number": ("Rewrite this sentence with singular nouns.", "Rewrite this sentence with plural nouns."),
    "intensity": ("Rewrite this sentence with strong emotional intensity.",
                  "Rewrite this sentence with mild emotional intensity."),
    "negation": ("Rewrite this sentence as an affirmative statement.",
                 "Rewrite this sentence as a negated statement."),
}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--nulls", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "atlas-family"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    L = a.layer

    def embed(texts):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    def gen(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=36, do_sample=False, pad_token_id=tok.eos_token_id)
        return " ".join(tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).split())

    mp = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    style = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style)
    intensity = ([(f"I am {STRONG_POS[i % 6]} that {b}.", f"I am {MILD_POS[i % 6]} that {b}.")
                  for i, b in enumerate(fb.BASES)] +
                 [(f"I am {STRONG_NEG[i % 6]} that {b}.", f"I am {MILD_NEG[i % 6]} that {b}.")
                  for i, b in enumerate(fb.BASES)])
    frames = {
        "sentiment": mp["sentiment"],
        "formality": [(f"{b}. Accordingly.", f"{b}. Anyway.") for b in fb.BASES],
        "politeness": [(f"{b}. Please, may I add a note.", f"{b}. Listen, add a note.") for b in fb.BASES],
        "certainty": [(f"It is certain that {b}.", f"It is possible that {b}.") for b in fb.BASES],
        "tense": v1["tense"],
        "number": v1["number"],
        "intensity": intensity,
        "negation": [(f"It is true that {b}.", f"It is not true that {b}.") for b in fb.BASES],
    }
    order = list(frames)
    FAMILY = {"sentiment": "style", "formality": "style", "politeness": "style", "intensity": "style",
              "certainty": "syntax", "tense": "syntax", "number": "syntax", "negation": "syntax"}

    ntr = {f: int(round(0.75 * len(frames[f]))) for f in order}
    declared, test = {}, {}
    for f in order:
        ps = frames[f]
        flat_tr = [t for p in ps[:ntr[f]] for t in p]
        Htr = embed(flat_tr)
        declared[f] = unit((Htr[0::2] - Htr[1::2]).mean(0))
        te = ps[ntr[f]:]
        flat_te = [t for p in te for t in p]
        Hte = embed(flat_te)
        test[f] = {"pairs": te, "pos": Hte[0::2], "neg": Hte[1::2]}

    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def common_prefix(a_, b_):
        i = 0
        while i < min(len(a_), len(b_)) and a_[i] == b_[i]:
            i += 1
        return a_[:i], a_[i] if i < len(a_) else None, b_[i] if i < len(b_) else None

    def gap(prefix, pt, nt, v, alpha):
        ids = torch.tensor([prefix], device=a.device)
        handle = None
        if v is not None and alpha != 0.0:
            tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
                    h[:, -1, :] = h[:, -1, :] + d[None, :] if h.ndim == 3 else h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = model.model.layers[L - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                lg = model(ids).logits[0, -1]
        finally:
            if handle is not None:
                handle.remove()
        return float(lg[pt] - lg[nt])

    def causal(v, f):
        prompts = []
        for p, q in test[f]["pairs"]:
            pre, pt, nt = common_prefix(tok(p)["input_ids"], tok(q)["input_ids"])
            if pt is not None and nt is not None and pre:
                prompts.append((pre, pt, nt))
        if not prompts:
            return None, None
        base = [gap(pre, pt, nt, None, 0.0) for pre, pt, nt in prompts]
        shifts, ok = [], []
        for al in alphas:
            for (pre, pt, nt), g0 in zip(prompts, base):
                gp = gap(pre, pt, nt, v, +al) - g0
                gm = gap(pre, pt, nt, v, -al) - g0
                shifts.append((gp - gm) / 2); ok.append(gp > 0 and gm < 0)
        return float(np.mean(shifts)), float(np.mean(ok))

    def gate(v, f, rng):
        T = test[f]; d = T["pos"] - T["neg"]
        transfer = float(np.mean([v @ x > 0 for x in d]))
        same = []
        for i in range(len(d)):
            a_ = T["pos"][i] - (T["pos"][i] @ v) * v
            b_ = T["neg"][i] - (T["neg"][i] @ v) * v
            same.append(float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-30)))
        content = float(np.mean(same))
        refs = [g for g in order if FAMILY[g] == FAMILY[f] and g != f]
        Dg = np.stack([declared[f]] + [declared[g] for g in refs])
        _, _, Vtg = np.linalg.svd(Dg)
        sh = unit(Vtg[0])
        r = unit(v - (v @ sh) * sh)
        cross_r = max(float(np.mean([r @ x > 0 for x in (test[g]["pos"] - test[g]["neg"])])) for g in refs)
        cshift, csign = causal(v, f)
        null_shifts = []
        for _ in range(a.nulls):
            nullv = unit(rng.standard_normal(v.shape[0]))
            ns, _ = causal(nullv, f)
            if ns is not None:
                null_shifts.append(ns)
        null_mean = float(np.mean(null_shifts)) if null_shifts else None
        pass_null = null_mean is None or abs(null_mean) <= 0.5 * max(abs(cshift or 0.0), 1e-6)
        verdict = (transfer >= 0.9 and content >= 0.9 and cross_r <= 0.6
                   and csign is not None and csign >= 0.9 and pass_null)
        return {"transfer": transfer, "content": content, "residual_cross": cross_r,
                "causal_shift": cshift, "causal_sign": csign, "null_shift": null_mean, "verdict": bool(verdict)}

    rng = np.random.default_rng(0)
    atlas = {}
    for f in order:
        atlas[f] = {"declared": gate(declared[f], f, rng)}
        pos, neg = [], []
        for s in fb.BASES[:a.n]:
            p = gen(f"{DESC[f][0]}\n{s}\nRewrite:")
            n = gen(f"{DESC[f][1]}\n{s}\nRewrite:")
            if p and n:
                pos.append(p); neg.append(n)
        Hp, Hn = embed(pos), embed(neg)
        atlas[f]["mined"] = gate(unit((Hp - Hn).mean(0)), f, rng)

    result = {"model": a.model, "layer": L, "n": a.n, "nulls": a.nulls, "atlas": atlas,
              "note": "family-specific gates: content-matched style pairs, causally testable syntax pairs"}
    (out / f"atlas_family_{a.model.split('/')[-1]}_L{L}.json").write_text(json.dumps(result, indent=2))
    print(f"{'frame':11s} {'fam':7s} {'src':8s} trans cont resx caus null verdict")
    for f in order:
        for src in ("declared", "mined"):
            r = atlas[f][src]
            print(f"{f:11s} {FAMILY[f]:7s} {src:8s} {r['transfer']:.2f} {r['content']:.2f} {r['residual_cross']:.2f} "
                  f"{str(r['causal_sign']):>4s} {str(r['null_shift'])[:5]:>5s} {r['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
