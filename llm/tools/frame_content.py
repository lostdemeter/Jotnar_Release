#!/usr/bin/env python3
"""What do the frame directions mean? Vocabulary readout + space structure.

Structure = which directions exist and how they relate. Content = what each
direction promotes and suppresses in the next-token distribution, and what the
principal axes of the representation are.

For a model/layer:
  - estimate frame directions at the readout site (last token);
  - inject each direction at that site on neutral prompts and rank the next-token
    logit change -> top promoted / suppressed words (the direction's content);
  - do the same for the residual after removing the shared direction;
  - PCA of the last-token sentence states -> principal axes, read out the same way;
  - pairwise cosine matrix of the frame directions (the structure).

    python llm/tools/frame_content.py --layer 14 --out target/frame-content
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

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPTS = ["The", "It was", "We will", "Please", "I think"]
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
CATEGORIES = {
    "positive": ["good", "great", "nice", "wonderful", "excellent", "pleasant", "happy",
                 "glad", "love", "best", "beautiful", "perfect", "smooth", "clear", "amazing"],
    "negative": ["bad", "awful", "terrible", "sad", "hate", "worst", "ugly", "rough",
                 "confusing", "late", "wrong", "dull", "disappointing", "miserable"],
    "formal": ["pursuant", "commence", "require", "kindly", "hereby", "shall", "therefore",
               "regarding", "furthermore", "accordingly", "aforementioned"],
    "informal": ["kinda", "gonna", "yeah", "stuff", "guys", "okay", "pretty", "super",
                 "just", "anyway", "sorta"],
    "polite": ["please", "kindly", "grateful", "appreciate", "mind", "allow", "may",
               "could", "thank", "excuse", "courteous"],
    "rude": ["shut", "stupid", "wrong", "must", "listen", "whatever", "crap", "hell",
             "damn", "obviously", "loud"],
}
POS = {"good", "great", "well", "nice", "wonderful", "excellent", "pleasant", "happy",
       "glad", "love", "best", "beautiful", "perfect", "smooth", "clear", "amazing",
       "fantastic", "superb", "fine", "friendly", "helpful", "awesome", "lovely",
       "enjoyable", "positive", "success", "successful", "impressive"}
NEG = {"bad", "poorly", "poor", "awful", "terrible", "sad", "hate", "worst", "ugly",
       "rough", "confusing", "late", "wrong", "dull", "disappointing", "miserable",
       "negative", "failure", "failed", "horrible", "nasty", "slow", "hostile",
       "dangerous", "hard", "boring", "broken", "closed", "disaster", "mess"}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def get_layers(m):
    for path in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
        obj, ok = m, True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__"):
            return obj
    raise SystemExit("no layer list")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "frame-content"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model)

    sys.path.insert(0, str(REPO / "llm" / "tools"))
    import frame_battery as fb
    minimal = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    style = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style)
    frames = {
        "sentiment": minimal["sentiment"],
        "formality": minimal["formality"],
        "politeness": minimal["politeness"],
        "tense": v1["tense"],
        "number": v1["number"],
    }

    def last_hidden(texts):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                idx = enc["attention_mask"].sum(1).long() - 1
                H[i:i + len(chunk)] = hs[torch.arange(len(chunk)), idx].cpu().numpy()
        return H

    dirs = {}
    for name, ps in frames.items():
        flat = [t for p in ps for t in p]
        H = last_hidden(flat)
        dirs[name] = unit((H[0::2] - H[1::2]).mean(axis=0))

    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def delta_logits(v, alpha, prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        base = None; steered = None
        with torch.no_grad():
            base = model(ids).logits[0, -1].float()
        tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

        def hook(module, inp, output):
            def add(h):
                h = h.clone(); d = (alpha * mean_norm) * tv
                h[:, -1, :] = h[:, -1, :] + d[None, :] if h.ndim == 3 else h[-1, :] + d
                return h
            return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)

        handle = layers[L - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                steered = model(ids).logits[0, -1].float()
        finally:
            handle.remove()
        return (steered - base).cpu().numpy()

    def readout(v):
        d = np.mean([delta_logits(v, a.alpha, p) for p in PROMPTS], axis=0)
        order = np.argsort(d)
        promoted, suppressed = [], []
        for idx in order[::-1]:
            if len(promoted) >= a.topk:
                break
            s = tok.decode([int(idx)]).strip()
            if WORD.fullmatch(s) and len(s) >= 2:
                promoted.append((s, float(d[idx])))
        for idx in order:
            if len(suppressed) >= a.topk:
                break
            s = tok.decode([int(idx)]).strip()
            if WORD.fullmatch(s) and len(s) >= 2:
                suppressed.append((s, float(d[idx])))
        return promoted, suppressed, d

    def category_scores(d):
        out = {}
        for cat, words in CATEGORIES.items():
            ids = []
            for w in words:
                ids_w = tok(w, add_special_tokens=False)["input_ids"]
                if ids_w:
                    ids.append(ids_w[0])
            out[cat] = float(np.mean([d[i] for i in ids])) if ids else 0.0
        return out

    # shared direction (first PC of the frame directions) + residuals
    D = np.stack([dirs[n] for n in frames])
    _, _, Vt = np.linalg.svd(D)
    shared = unit(Vt[0])

    report = {"model": a.model, "layer": L, "alpha": a.alpha,
              "prompts": PROMPTS, "frames": {}, "shared": {}, "pca": {}, "cos": {}}
    for name, v in dirs.items():
        prom, supp, d = readout(v)
        r = unit(v - (v @ shared) * shared)
        rprom, rsupp, rd = readout(r)
        report["frames"][name] = {"promoted": prom, "suppressed": supp,
                                  "categories": category_scores(d),
                                  "residual_promoted": rprom, "residual_suppressed": rsupp,
                                  "residual_categories": category_scores(rd)}
    sp, ss, sd = readout(shared)
    report["shared"] = {"promoted": sp, "suppressed": ss, "categories": category_scores(sd)}

    # PCA of last-token states over the union of frame sentences
    allt = sorted({t for ps in frames.values() for p in ps for t in p})
    Hall = last_hidden(allt)
    Xc = Hall - Hall.mean(0)
    _, S, Vt2 = np.linalg.svd(Xc, full_matrices=False)
    for k in range(5):
        pc = unit(Vt2[k])
        pp, psupp, pd = readout(pc)
        report["pca"][f"pc{k+1}"] = {"var": float(S[k] ** 2 / np.sum(S ** 2)),
                                     "promoted": pp, "suppressed": psupp,
                                     "categories": category_scores(pd),
                                     "cos_with_frames": {n: float(pc @ dirs[n]) for n in frames}}

    names = list(frames)
    for i, n in enumerate(names):
        report["cos"][n] = {m: float(dirs[n] @ dirs[m]) for m in names}

    (out / f"frame_content_L{L}.json").write_text(json.dumps(report, indent=2))

    print(f"== frame content, {a.model} L{L} ==")
    for name in ("sentiment", "formality", "politeness"):
        f = report["frames"][name]
        print(f"\n{name}")
        print("  categories: " + " ".join(f"{k}{v:+.1f}" for k, v in f["categories"].items()))
        print("  promotes:  " + ", ".join(f"{w}{d:+.1f}" for w, d in f["promoted"][:8]))
        print("  suppresses:" + ", ".join(f"{w}{d:+.1f}" for w, d in f["suppressed"][:8]))
        print("  residual categories: " + " ".join(f"{k}{v:+.1f}" for k, v in f["residual_categories"].items()))
    print("\nshared direction promotes: " + ", ".join(f"{w}{d:+.1f}" for w, d in report["shared"]["promoted"][:8]))
    print("cos(sent,form) %.3f  cos(sent,pol) %.3f  cos(form,pol) %.3f"
          % (report["cos"]["sentiment"]["formality"], report["cos"]["sentiment"]["politeness"],
             report["cos"]["formality"]["politeness"]))
    for k, v in report["pca"].items():
        print(f"{k} var {v['var']:.3f} promotes " + ", ".join(w for w, _ in v["promoted"][:6]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
