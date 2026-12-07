#!/usr/bin/env python3
"""Readout dose-sensitivity probe.

Two measurements:
  1. Gradient alignment: backprop the predicted logit to each layer input and
     compare the gradient direction with the top strand (and the top subspace).
     If the strand is a readout gauge, g·u ~ 0.
  2. Finite difference: perturb the layer input by +/- eps*scale*u and measure
     the logit change, argmax stability, and alignment with the France-Japan
     concept direction.  A random direction and the top section PC calibrate.
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
OUT = "/tmp/opencode/shape_atlas_fp16"
U_TOP = np.load(f"{OUT}/strands.npy")
V = np.load(f"{OUT}/V8_mixed.npy")
nl = U_TOP.shape[0]
d = U_TOP.shape[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def top5(tok, logits):
    v, i = torch.topk(logits, 5)
    return [(tok.decode([int(x)]), round(float(y), 3)) for x, y in zip(i, v)]


def capture_h0(model, ids, l, t0):
    cap = {}
    h = model.model.layers[l].register_forward_pre_hook(
        lambda _m, args: cap.__setitem__("h", args[0][0, t0, :].detach())
    )
    with torch.no_grad():
        model(**ids, use_cache=False)
    h.remove()
    return cap["h"].float()


def run_pair(model, ids, l, t0, u, eps):
    h0 = capture_h0(model, ids, l, t0)
    scale = h0.norm().item()
    base = h0.unsqueeze(0).repeat(2, 1).to(torch.float16)
    delta = torch.stack([eps * scale * u, -eps * scale * u]).to(torch.float16)

    def pre(_m, args):
        hs = args[0].clone()
        hs[:, t0, :] = base + delta
        return (hs,) + args[1:]

    hook = model.model.layers[l].register_forward_pre_hook(pre)
    ii = ids["input_ids"].repeat(2, 1)
    am = ids["attention_mask"].repeat(2, 1) if "attention_mask" in ids else None
    with torch.no_grad():
        out = model(input_ids=ii, attention_mask=am, use_cache=False)
    hook.remove()
    return out.logits[0, -1].float(), out.logits[1, -1].float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,5,10,17,22,26,27")
    ap.add_argument("--eps", type=float, default=0.1)
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(",")]

    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    ids1 = tok("The capital of France is", return_tensors="pt").to(dev)
    ids2 = tok("The capital of Japan is", return_tensors="pt").to(dev)
    T = ids1["input_ids"].shape[1]
    t0 = T - 1
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    # keep a grad path alive through the embedding without allocating 7B weight grads
    model.model.embed_tokens.weight.requires_grad = True
    model.config.use_cache = False

    with torch.no_grad():
        L1 = model(**ids1, use_cache=False).logits[0, -1].float()
        L2 = model(**ids2, use_cache=False).logits[0, -1].float()
    concept = L1 - L2
    target = int(L1.argmax())
    print("p1 top5:", top5(tok, L1), flush=True)
    print("p2 top5:", top5(tok, L2), flush=True)
    paris = tok.encode(" Paris", add_special_tokens=False)[0]
    tokyo = tok.encode(" Tokyo", add_special_tokens=False)[0]
    print(f"target={tok.decode([target])!r} paris={paris} tokyo={tokyo}", flush=True)

    # ---- gradient alignment
    caps = [None] * nl
    hooks = []
    for i, lay in enumerate(model.model.layers):
        def mk(i):
            def pre(_m, args):
                h = args[0]
                if h.requires_grad:
                    h.retain_grad()
                    caps[i] = h
            return pre
        hooks.append(lay.register_forward_pre_hook(mk(i)))
    model.zero_grad()
    out = model(**ids1, use_cache=False)
    out.logits[0, -1, target].backward()
    for h in hooks:
        h.remove()

    rows = []
    for l in range(nl):
        g = caps[l].grad[0, -1].float() if caps[l] is not None and caps[l].grad is not None else None
        if g is None:
            continue
        gn = g.norm().item()
        u = torch.tensor(U_TOP[l], device=dev, dtype=torch.float32)
        u = u / u.norm()
        gu = float(g @ u)
        cos = gu / (gn + 1e-30)
        Vt = torch.tensor(V[l], device=dev, dtype=torch.float32)
        gV = Vt.T @ g
        efV = float((gV.norm() ** 2) / (gn ** 2 + 1e-30))
        ef2 = float((gV[:2].norm() ** 2) / (gn ** 2 + 1e-30))
        rows.append(dict(layer=l, cos_top=cos, rel_top=abs(gu) / (gn + 1e-30),
                         ef_top8=efV, ef_top2=ef2, grad_norm=gn))
        print(f"grad l{l:>2}: cos_top={cos:+.4f} rel={abs(gu)/(gn+1e-30):.4f} "
              f"ef_top8={efV:.4f} ef_top2={ef2:.4f}", flush=True)

    # ---- finite difference
    rng = np.random.default_rng(20261202)
    rnd = rng.standard_normal(d).astype(np.float32)
    rnd = torch.tensor(rnd / np.linalg.norm(rnd), device=dev, dtype=torch.float32)
    fd = []
    for l in layers:
        for name, u in (("top", torch.tensor(U_TOP[l], device=dev, dtype=torch.float32)),
                        ("sec", torch.tensor(V[l][:, 1], device=dev, dtype=torch.float32)),
                        ("rnd", rnd)):
            u = u / u.norm()
            Lp, Lm = run_pair(model, ids1, l, t0, u, a.eps)
            dL = Lp - Lm
            dn = dL.norm().item()
            argp, argm = int(Lp.argmax()), int(Lm.argmax())
            cs = float(dL @ concept / (dn * concept.norm() + 1e-30))
            rec = dict(layer=l, dir=name, rel=dn / (L1.norm().item() + 1e-30),
                       maxabs=float(dL.abs().max()), argmax_changed=argp != argm,
                       cos_concept=cs, dparis=float(dL[paris]), dtokyo=float(dL[tokyo]))
            fd.append(rec)
            print(f"fd   l{l:>2} {name}: rel={rec['rel']:.4f} maxabs={rec['maxabs']:.3f} "
                  f"argmax_changed={rec['argmax_changed']} cos_concept={cs:+.4f} "
                  f"dparis={rec['dparis']:+.3f} dtokyo={rec['dtokyo']:+.3f}", flush=True)

    json.dump(dict(gradient=rows, finite_difference=fd, eps=a.eps),
              open(f"{OUT}/readout.json", "w"), indent=1)
    print(f"\nwrote {OUT}/readout.json", flush=True)


if __name__ == "__main__":
    main()
