#!/usr/bin/env python3
"""Describe -> mine -> gate, with a refinement round.

For each frame, mine a direction from a natural-language description (pos/neg
rewrites), then run the full gate on the HELD-OUT minimal pairs:

  transfer   sign separation on held-out pairs
  content    residual cosine same vs other
  cross      specificity against the other frames
  causal     steering sign consistency (+v flips, -v unflips) vs a null
  verdict    accept iff transfer/content/specificity/causal pass

Refinement: if a frame fails (e.g., politeness confounded with formality), refine
the description (add a constraint) and re-mine; re-gate.

    python llm/tools/describe_gate.py --layer 14
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import frame_battery as fb

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
FRAMES = ("sentiment", "formality", "politeness")
DESC = {
    "sentiment": {
        "base": ("Rewrite this sentence with a clearly positive sentiment, keeping the content.",
                 "Rewrite this sentence with a clearly negative sentiment, keeping the content."),
    },
    "formality": {
        "base": ("Rewrite this sentence in a formal, professional register.",
                 "Rewrite this sentence in a casual, informal register."),
        "refined": ("Rewrite this sentence in a formal, professional register, keeping the sentiment neutral and the content.",
                    "Rewrite this sentence in a casual, informal register, keeping the sentiment neutral and the content."),
    },
    "politeness": {
        "base": ("Rewrite this sentence politely and courteously.",
                 "Rewrite this sentence bluntly and rudely."),
        "refined": ("Rewrite this sentence politely and courteously, keeping the same level of formality and the content.",
                    "Rewrite this sentence bluntly and rudely, keeping the same level of formality and the content."),
    },
}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "describe-gate"))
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

    corpus = fb.BASES[:a.n]

    def mine(pos_instr, neg_instr):
        pos, neg = [], []
        for s in corpus:
            p = gen(f"{pos_instr}\n{s}\nRewrite:")
            n = gen(f"{neg_instr}\n{s}\nRewrite:")
            if p and n:
                pos.append(p); neg.append(n)
        Hp, Hn = embed(pos), embed(neg)
        return unit((Hp - Hn).mean(0))

    pairs = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    ntr = {f: int(round(0.75 * len(pairs[f]))) for f in FRAMES}
    # held-out pair embeddings
    test = {}
    for f in FRAMES:
        ps = pairs[f][ntr[f]:]
        flat = [t for p in ps for t in p]
        H = embed(flat)
        test[f] = {"pairs": ps, "pos": H[0::2], "neg": H[1::2]}
    # declared directions from the train pairs (reference)
    declared = {}
    for f in FRAMES:
        flat = [t for p in pairs[f][:ntr[f]] for t in p]
        H = embed(flat)
        declared[f] = unit((H[0::2] - H[1::2]).mean(0))
    D = np.stack([declared[f] for f in FRAMES])
    _, _, Vt = np.linalg.svd(D)
    shared = unit(Vt[0])

    def residual_cross(v, frame):
        r = unit(v - (v @ shared) * shared)
        vals = []
        for g in FRAMES:
            if g == frame:
                continue
            dg = test[g]["pos"] - test[g]["neg"]
            vals.append(float(np.mean([r @ x > 0 for x in dg])))
        return max(vals) if vals else 0.0

    def gate(v, frame):
        T = test[frame]
        d = T["pos"] - T["neg"]
        transfer = float(np.mean([v @ x > 0 for x in d]))
        same, other = [], []
        for i, x in enumerate(d):
            a_ = T["pos"][i] - (T["pos"][i] @ v) * v
            b_ = T["neg"][i] - (T["neg"][i] @ v) * v
            same.append(float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-30)))
            for j in range(len(d)):
                if j != i:
                    c_ = T["neg"][j] - (T["neg"][j] @ v) * v
                    other.append(float(a_ @ c_ / (np.linalg.norm(a_) * np.linalg.norm(c_) + 1e-30)))
        content = float(np.mean(same))
        cross = {}
        for g in FRAMES:
            if g == frame:
                continue
            dg = test[g]["pos"] - test[g]["neg"]
            cross[g] = float(np.mean([v @ x > 0 for x in dg]))
        return {"transfer": transfer, "content": content, "content_other": float(np.mean(other)),
                "max_cross": max(cross.values()) if cross else 0.0, "cross": cross,
                "residual_cross": residual_cross(v, frame)}

    # causal gate on the held-out prefixes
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

    def causal(v, frame):
        prompts = []
        for p, q in test[frame]["pairs"]:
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

    rng = np.random.default_rng(0)
    rounds = {}
    for frame in FRAMES:
        rounds[frame] = {}
        # declared reference
        vdecl = declared[frame]
        gd = gate(vdecl, frame)
        cs_d, csg_d = causal(vdecl, frame)
        nullv = unit(rng.standard_normal(vdecl.shape[0]))
        _, ns_d = causal(nullv, frame)
        rounds[frame]["declared"] = {
            "transfer": gd["transfer"], "content": gd["content"], "max_cross": gd["max_cross"],
            "residual_cross": gd["residual_cross"], "causal_shift": cs_d, "causal_sign": csg_d,
            "null_sign": ns_d,
            "verdict": bool(gd["transfer"] >= 0.9 and gd["content"] >= 0.9
                            and (gd["max_cross"] <= 0.6 or gd["residual_cross"] <= 0.6)
                            and csg_d is not None and csg_d >= 0.9 and (ns_d is None or ns_d <= 0.2))}
        for name, (pi, ni) in DESC[frame].items():
            v = mine(pi, ni)
            g = gate(v, frame)
            cshift, csign = causal(v, frame)
            nullv = unit(rng.standard_normal(v.shape[0]))
            _, nsign = causal(nullv, frame)
            verdict = (g["transfer"] >= 0.9 and g["content"] >= 0.9
                       and (g["max_cross"] <= 0.6 or g["residual_cross"] <= 0.6)
                       and csign is not None and csign >= 0.9 and (nsign is None or nsign <= 0.2))
            rounds[frame][name] = {"transfer": g["transfer"], "content": g["content"],
                                   "max_cross": g["max_cross"], "residual_cross": g["residual_cross"],
                                   "causal_shift": cshift, "causal_sign": csign, "null_sign": nsign,
                                   "verdict": verdict}

    result = {"model": a.model, "layer": L, "n": a.n, "rounds": rounds,
              "note": "mined from a description; gated on held-out minimal pairs; specificity = abs OR residual cross"}
    (out / f"describe_gate_{a.model.split('/')[-1]}_L{L}.json").write_text(json.dumps(result, indent=2))
    for frame in FRAMES:
        for name, r in rounds[frame].items():
            print(f"{frame:11s} {name:8s} transfer {r['transfer']:.2f} content {r['content']:.2f} "
                  f"cross {r['max_cross']:.2f}/{r['residual_cross']:.2f} causal {r['causal_sign']} "
                  f"null {r['null_sign']} -> {r['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
