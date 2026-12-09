#!/usr/bin/env python3
"""Unsupervised frame discovery on a natural corpus, with an intersection test.

Instead of hand-defining contrasts, take the principal axes of sentence
representations over a natural corpus, then:

  - read out what each axis promotes/suppresses in the next-token distribution
    (its content);
  - report the corpus sentences at the two poles of each axis (the ideals the
    axis points toward);
  - test the "same on two axes" idea: sentences that are extreme on two axes at
    once (the intersection corner) -- the operational Platonic Ideal at an
    intersection of dimensions;
  - relate each axis to the known frames (sentiment, formality, politeness,
    tense, number) by cosine.

This connects the unsupervised discovery to the prior Platonic-Ideal work:
ideals are positions at intersections, and an intersection is where a concept is
the same (extreme) on two axes.

    python llm/tools/unsup_frames.py --n 3000 --out target/unsup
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
BOOKS = [
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/alice.txt",
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/pride.txt",
    "/home/balrog/Documents/BACKUP_misc/termly_test4/riemann_constructive/moby.txt",
]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPTS = ["The", "It was", "We will", "Please", "I think"]
WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")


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
            s = " ".join(s.split())
            low = s.lower()
            if not (6 <= len(s.split()) <= 32):
                continue
            if not re.search(r"[A-Za-z]{3}", s):
                continue
            if any(bad in low for bad in ("project gutenberg", "gutenberg", "license", "foundation",
                                          "ebook", "transcriber", "produced by", "contents",
                                          "chapter", "volume", "www.", "http")):
                continue
            sents.append(s)
    # de-duplicate
    seen, uniq = set(), []
    for s in sents:
        if s not in seen:
            seen.add(s); uniq.append(s)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(uniq), size=min(n, len(uniq)), replace=False)
    return [uniq[i] for i in idx]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "unsup"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model)

    sents = load_sentences(a.n)
    Hm = np.zeros((len(sents), model.config.hidden_size), dtype=np.float64)
    Hl = np.zeros_like(Hm)
    with torch.no_grad():
        for i in range(0, len(sents), 16):
            chunk = sents[i:i + 16]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
            hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
            m = enc["attention_mask"].float()
            m[:, 0] = 0.0
            m[:, -1] = 0.0
            Hm[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
            idx = enc["attention_mask"].sum(1).long() - 1
            Hl[i:i + len(chunk)] = hs[torch.arange(len(chunk)), idx].cpu().numpy()

    mu = Hm.mean(0)
    Xc = Hm - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2 / np.sum(S ** 2)
    P = Xc @ Vt[:a.k].T                      # (n, k) projections

    # regress each mean-PC onto the last-token space (the readout site)
    Hlc = Hl - Hl.mean(0)
    lam = 1e-2 * np.trace(Hlc.T @ Hlc) / Hlc.shape[1]
    A = Hlc.T @ Hlc + lam * np.eye(Hlc.shape[1])
    readout_dirs = []
    for j in range(a.k):
        w = np.linalg.solve(A, Hlc.T @ P[:, j])
        readout_dirs.append(unit(w))

    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def delta_logits(v, prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            base = model(ids).logits[0, -1].float()
        tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

        def hook(module, inp, output):
            def add(h):
                h = h.clone(); d = (a.alpha * mean_norm) * tv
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
        d = np.mean([delta_logits(v, p) for p in PROMPTS], axis=0)
        order = np.argsort(d)
        prom, supp = [], []
        for i in order[::-1]:
            if len(prom) >= a.topk:
                break
            s = tok.decode([int(i)]).strip()
            if WORD.fullmatch(s) and len(s) >= 2:
                prom.append((s, float(d[i])))
        for i in order:
            if len(supp) >= a.topk:
                break
            s = tok.decode([int(i)]).strip()
            if WORD.fullmatch(s) and len(s) >= 2:
                supp.append((s, float(d[i])))
        return prom, supp

    frame_pairs = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    import frame_battery as fb
    style = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style)
    frames = {"sentiment": frame_pairs["sentiment"], "formality": frame_pairs["formality"],
              "politeness": frame_pairs["politeness"], "tense": v1["tense"], "number": v1["number"]}
    frame_dirs = {}
    for name, ps in frames.items():
        fl = [t for p in ps for t in p]
        Hf = np.zeros((len(fl), model.config.hidden_size))
        with torch.no_grad():
            for i in range(0, len(fl), 16):
                chunk = fl[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                Hf[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        frame_dirs[name] = unit((Hf[0::2] - Hf[1::2]).mean(0))

    report = {"model": MODEL, "layer": L, "n": len(sents), "alpha": a.alpha,
              "variance": [float(x) for x in var[:a.k]], "axes": {}, "intersections": {},
              "geometric": {}, "frame_cos": {}}

    def pole(j, top=True):
        order = np.argsort(P[:, j])
        ids = order[::-1][:3] if top else order[:3]
        return [{"text": sents[i][:160], "proj": float(P[i, j])} for i in ids]

    for j in range(a.k):
        prom, supp = readout(readout_dirs[j])
        report["axes"][f"pc{j+1}"] = {
            "var": float(var[j]),
            "top": pole(j, True), "bottom": pole(j, False),
            "promoted": prom, "suppressed": supp,
            "cos_frames": {n: float(Vt[j] @ frame_dirs[n]) for n in frames},
        }
    for n in frames:
        report["frame_cos"][n] = {f"pc{j+1}": float(Vt[j] @ frame_dirs[n]) for j in range(a.k)}

    # intersection test: extreme on two axes at once
    for i in range(a.k):
        for j in range(i + 1, a.k):
            hi_i = P[:, i] > np.quantile(P[:, i], 0.9)
            hi_j = P[:, j] > np.quantile(P[:, j], 0.9)
            inter = np.where(hi_i & hi_j)[0]
            jac = len(inter) / max(1, (hi_i.sum() + hi_j.sum() - len(inter)))
            if len(inter) == 0:
                continue
            # the "intersection ideal": mean projection and example sentences
            report["intersections"][f"pc{i+1}+pc{j+1}"] = {
                "count": int(len(inter)), "jaccard": float(jac),
                "mean_proj": [float(P[inter, i].mean()), float(P[inter, j].mean())],
                "examples": [sents[k][:140] for k in inter[:4]],
            }

    # geometric intersection: nearest corpus sentence to each corner ideal
    for i in range(min(3, a.k)):
        for j in range(i + 1, min(3, a.k)):
            qi = np.quantile(np.abs(P[:, i]), 0.9)
            qj = np.quantile(np.abs(P[:, j]), 0.9)
            for si in (+1, -1):
                for sj in (+1, -1):
                    w = unit(si * Vt[i] + sj * Vt[j])
                    proj = Xc @ w
                    k = int(np.argmax(proj))
                    key = f"pc{i+1}{'+' if si>0 else '-'}+pc{j+1}{'+' if sj>0 else '-'}"
                    report["geometric"][key] = {
                        "text": sents[k][:160],
                        "proj_i": float(P[k, i]), "proj_j": float(P[k, j]),
                        "both_extreme": bool(abs(P[k, i]) > qi and abs(P[k, j]) > qj),
                        "i_extreme": bool(abs(P[k, i]) > qi), "j_extreme": bool(abs(P[k, j]) > qj),
                    }

    (out / f"unsup_L{L}.json").write_text(json.dumps(report, indent=2))

    print(f"== unsupervised axes, {MODEL} L{L}, {len(sents)} sentences ==")
    for j in range(min(4, a.k)):
        ax = report["axes"][f"pc{j+1}"]
        print(f"\npc{j+1} var {ax['var']:.3f}")
        print("  promotes:  " + ", ".join(w for w, _ in ax["promoted"][:8]))
        print("  suppresses:" + ", ".join(w for w, _ in ax["suppressed"][:8]))
        print("  + pole: " + " || ".join(t["text"] for t in ax["top"]))
        print("  - pole: " + " || ".join(t["text"] for t in ax["bottom"]))
        print("  cos frames: " + " ".join(f"{n}{c:+.2f}" for n, c in ax["cos_frames"].items()))
    print("\nintersections (extreme on two axes at once):")
    for key, v in list(report["intersections"].items())[:6]:
        print(f"  {key}: n={v['count']} jaccard={v['jaccard']:.2f}  e.g. {v['examples'][0][:110]}")
    print("\ngeometric corner ideals (nearest sentence to +/-pc_i +/-pc_j):")
    for key, v in list(report["geometric"].items())[:8]:
        print(f"  {key}: both_extreme={v['both_extreme']} i={v['i_extreme']} j={v['j_extreme']}  {v['text'][:105]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
