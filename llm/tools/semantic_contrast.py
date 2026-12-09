#!/usr/bin/env python3
"""Semantic contrast mining: recover the frame axes from the model's own rewrites.

No hand-written pairs. For each frame (sentiment, formality, politeness) and each
sentence, generate the two extremes from a *description* of the idea:

  pos = rewrite(s, "clearly positive sentiment")
  neg = rewrite(s, "clearly negative sentiment")

Then the mined direction is mean(embed(pos) - embed(neg)). Compare it to the
declared frame direction (from the hand-written minimal pairs) and to the other
mined frames.

This tests "a frame is a semantic contrast": the description defines the axis, and
the model supplies the pair.

    python llm/tools/semantic_contrast.py --layer 14 --n 80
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
BOOKS = [
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/alice.txt",
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/pride.txt",
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/moby.txt",
]
INSTRUCTIONS = {
    "sentiment": ("Rewrite this sentence with a clearly positive sentiment, keeping the content.",
                  "Rewrite this sentence with a clearly negative sentiment, keeping the content."),
    "formality": ("Rewrite this sentence in a formal, professional register.",
                  "Rewrite this sentence in a casual, informal register."),
    "politeness": ("Rewrite this sentence politely and courteously.",
                   "Rewrite this sentence bluntly and rudely."),
}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def load_sentences(n, seed=0):
    sents = []
    for b in BOOKS:
        txt = Path(b).read_text(errors="ignore")
        i = txt.find("*** START OF")
        if i >= 0:
            j = txt.find("***", i + 3)
            if j >= 0:
                txt = txt[j + 3:]
        i = txt.find("*** END OF")
        if i >= 0:
            txt = txt[:i]
        for s in re.split(r"(?<=[.!?])\s+", txt):
            s = " ".join(s.split()); low = s.lower()
            if not (6 <= len(s.split()) <= 30) or not re.search(r"[A-Za-z]{3}", s):
                continue
            if any(bad in low for bad in ("gutenberg", "license", "foundation", "ebook",
                                          "transcriber", "produced by", "chapter", "volume",
                                          "www.", "http")):
                continue
            sents.append(s)
    seen, uniq = set(), []
    for s in sents:
        if s not in seen:
            seen.add(s); uniq.append(s)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(uniq), size=min(n, len(uniq)), replace=False)
    return [uniq[i] for i in idx]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "semantic-contrast"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()

    def embed(texts):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[a.layer].float()
                m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    def gen(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        t = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()
        return " ".join(t.split())

    # sentences: bases + style + book
    style = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    bases = fb.BASES[:24]
    book = load_sentences(a.n // 2)
    corpus = list(dict.fromkeys(bases + [t["plain"] for t in style.values()] + book))
    corpus = corpus[:a.n]

    mined, examples = {}, {}
    for name, (pos_instr, neg_instr) in INSTRUCTIONS.items():
        pos, neg, ex = [], [], []
        for s in corpus:
            p = gen(f"{pos_instr}\n{s}\nRewrite:")
            n = gen(f"{neg_instr}\n{s}\nRewrite:")
            if not p or not n:
                continue
            pos.append(p); neg.append(n)
            if len(ex) < 3:
                ex.append({"src": s, "pos": p, "neg": n})
        Hp, Hn = embed(pos), embed(neg)
        mined[name] = unit((Hp - Hn).mean(0))
        examples[name] = ex

    # declared frames
    pairs = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    declared = {}
    for name in INSTRUCTIONS:
        flat = [t for p in pairs[name] for t in p]
        H = embed(flat)
        declared[name] = unit((H[0::2] - H[1::2]).mean(0))

    mined_vs_declared = {m: {d: float(mined[m] @ declared[d]) for d in INSTRUCTIONS} for m in INSTRUCTIONS}
    mined_vs_mined = {m: {n: float(mined[m] @ mined[n]) for n in INSTRUCTIONS} for m in INSTRUCTIONS}

    result = {
        "model": a.model, "layer": a.layer, "sentences": len(corpus),
        "mined_vs_declared": mined_vs_declared,
        "mined_vs_mined": mined_vs_mined,
        "examples": examples,
        "note": "mined direction = mean(pos rewrite - neg rewrite); compare to declared frame directions",
    }
    (out / f"semantic_{a.model.split('/')[-1]}_L{a.layer}.json").write_text(json.dumps(result, indent=2))
    print("mined \\ declared   " + "  ".join(f"{d:>10s}" for d in INSTRUCTIONS))
    for m in INSTRUCTIONS:
        print(f"{m:11s}        " + "  ".join(f"{mined_vs_declared[m][d]:+10.2f}" for d in INSTRUCTIONS))
    print("\nmined \\ mined")
    for m in INSTRUCTIONS:
        print(f"{m:11s}        " + "  ".join(f"{mined_vs_mined[m][n]:+10.2f}" for n in INSTRUCTIONS))
    print("\nexamples:")
    for name in ("sentiment", "formality"):
        e = examples[name][0]
        print(f"[{name}] src: {e['src'][:100]}")
        print(f"   pos: {e['pos'][:100]}")
        print(f"   neg: {e['neg'][:100]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
