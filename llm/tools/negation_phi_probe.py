#!/usr/bin/env python3
"""Phi-alignment probe: can one phi-weighted object both DETECT and STEER negation?

The two-site object certifies as two halves (specificity at the mean site,
causality at the last token). The user's claim: a composition of certified parts
is certified iff it follows the golden ratio. Test it directly at a single layer.

At layer L, build
  v_mean  = mean-pooled negation direction, certainty removed   (the specific half)
  v_last  = last-token negation direction                        (the causal half)
Measure their separation as phi^Delta (Delta = log_phi |cos|) and their raw scale
ratio rho = ||last diff|| / ||mean diff|| = phi^gamma. Then sweep the phi-weighted
single object

  v(w) = unit(v_last + w * v_mean),  w in {0, phi^-2, phi^-1, 1, phi, phi^2, inf}

and measure, for each w:
  detect  = held-out transfer of v(w) on the mean-site negation pairs   (>=0.90)
  cross   = max held-out false-accept on the other frames              (<=0.60)
  steer   = held-out cloze flip at the train crossover alpha           (decision crosses)

If some phi-weight gives detect>=0.90 AND a decision crossing, the phi-composition
is one certified object. If detection and steering trade off with no such w, the
two-site object is a product of two frames and cannot be phi-composed.

    python llm/tools/negation_phi_probe.py --models qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup", "chair", "lamp",
         "pen", "phone", "table", "window", "bottle", "key", "hat", "coat", "shoe", "bag",
         "map", "clock", "plate", "bowl", "fork", "spoon", "towel", "shirt", "sock", "ring",
         "stick", "stone", "cloud", "river", "road", "wall", "field", "bridge", "garden", "ladder"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]
PHI = (1.0 + 5.0 ** 0.5) / 2.0

MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}
INF = 1e9
WS = [0.0, PHI ** -2, PHI ** -1, 1.0, PHI, PHI ** 2, INF]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def get_layers(m):
    for path in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
        cur, ok = m, True
        for p in path.split("."):
            if hasattr(cur, p):
                cur = getattr(cur, p)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise SystemExit(f"no decoder layer list in {type(m).__name__}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="-4,-3,-2.5,-2,-1.5,-1,-0.5,0")
    ap.add_argument("--train-items", type=int, default=12)
    ap.add_argument("--test-items", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-phi-probe"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs = {
        "negation": [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in NOUNS for ad in ADJ],
        "tense": [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS],
        "number": [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS],
    }
    n = {f: len(pairs[f]) for f in pairs}
    rng = np.random.default_rng(a.seed)
    tr = {f: rng.choice(n[f], size=max(2, int(round(0.75 * n[f]))), replace=False) for f in pairs}
    te = {f: np.setdiff1d(np.arange(n[f]), tr[f]) for f in pairs}
    tr_neg = list(tr["negation"])[: a.train_items]
    te_neg = list(te["negation"])[: a.test_items]

    results = {}
    for key in [k.strip() for k in a.models.split(",") if k.strip()]:
        name = MODELS.get(key, key)
        print(f"\n########## {key} :: {name} ##########", flush=True)
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
        layers = get_layers(model)
        nl = len(layers)
        L = max(1, min(nl, int(round(a.layer_frac * nl))))
        print(f"n_layers {nl}  layer L{L}", flush=True)

        def embed(texts, mode):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    if mode == "last":
                        idx = enc["attention_mask"].sum(1).long() - 1
                        H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), idx].cpu().numpy()
                    else:
                        m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                        H[i:i + len(enc["input_ids"])] = ((hs * m.unsqueeze(-1)).sum(1) /
                                                          m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
            return H

        Hm = embed([t for p in pairs["negation"] for t in p], "mean")
        Dm = Hm[0::2] - Hm[1::2]
        Hl = embed([t for p in pairs["negation"] for t in p], "last")
        Dl = Hl[0::2] - Hl[1::2]
        Hc = embed([t for p in pairs["certainty"] for t in p], "mean")
        Dc = Hc[0::2] - Hc[1::2]
        mean_neg = unit(Dm[tr["negation"]].mean(0))
        mean_cert = unit(Dc[tr["certainty"]].mean(0))
        v_mean = unit(mean_neg - (mean_neg @ mean_cert) * mean_cert)
        v_last = unit(Dl[tr["negation"]].mean(0))
        cos = float(v_mean @ v_last)
        delta = math.log(abs(cos) + 1e-12) / math.log(PHI)
        raw_last = float(np.linalg.norm(Dl[tr["negation"]].mean(0)))
        raw_mean = float(np.linalg.norm(Dm[tr["negation"]].mean(0)))
        rho = raw_last / (raw_mean + 1e-30)
        gamma = math.log(rho + 1e-12) / math.log(PHI)

        other = {}
        for f in ("certainty", "tense", "number"):
            Ho = embed([t for p in pairs[f] for t in p], "mean")
            other[f] = (Ho[0::2] - Ho[1::2])[te[f]]

        def cloze_item(i):
            p = pairs["negation"][i][0]
            nn, ad = p[4:-1].split(" is ", 1)
            return {"pre": tok(f"The {nn} is")["input_ids"],
                    "aff": tok(" " + ad, add_special_tokens=False)["input_ids"],
                    "neg": tok(" not " + ad, add_special_tokens=False)["input_ids"]}
        train_cloze = [cloze_item(i) for i in tr_neg]
        test_cloze = [cloze_item(i) for i in te_neg]
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

        def seq_score(it, cont, vec, alpha):
            pre, pos = it["pre"], len(it["pre"]) - 1
            ids = torch.tensor([pre + cont], device=a.device)
            handle = None
            if vec is not None and alpha != 0.0:
                tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

                def hook(module, inp, output):
                    def add(h):
                        h = h.clone(); dd = (alpha * mean_norm) * tv
                        if h.ndim == 3:
                            h[:, pos, :] = h[:, pos, :] + dd[None, :]
                        else:
                            h[pos, :] = h[pos, :] + dd
                        return h
                    return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
                handle = layers[L - 1].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lg = model(ids).logits[0].float()
            finally:
                if handle is not None:
                    handle.remove()
            lp = torch.log_softmax(lg, dim=-1)
            return float(sum(lp[pos + k, c] for k, c in enumerate(cont)))

        def cloze_gaps(vec, alpha, items):
            return np.array([seq_score(it, it["aff"], vec, alpha) - seq_score(it, it["neg"], vec, alpha)
                             for it in items])

        def evaluate(vec):
            # detection on held-out mean pairs
            transfer = float(np.mean([vec @ x > 0 for x in Dm[te["negation"]]]))
            cross = max(float(np.mean([vec @ x > 0 for x in other[f]])) for f in other)
            same = []
            for i in te["negation"]:
                aa = Hm[2 * i] - (Hm[2 * i] @ vec) * vec
                bb = Hm[2 * i + 1] - (Hm[2 * i + 1] @ vec) * vec
                same.append(float(aa @ bb / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-30)))
            content = float(np.mean(same))
            # steering: train crossover, then held-out
            a_cross = None
            for al in sorted([x for x in alphas if x <= 0], reverse=True):
                if float(cloze_gaps(vec, al, train_cloze).mean()) <= 0:
                    a_cross = al; break
            if a_cross is not None:
                gtest = cloze_gaps(vec, a_cross, test_cloze)
                steer = {"a_cross": a_cross, "mean_gap": float(gtest.mean()),
                         "flip_rate": float(np.mean(gtest < 0))}
            else:
                steer = {"a_cross": None, "mean_gap": None, "flip_rate": None}
            return {"transfer": transfer, "cross": cross, "content": content, "steer": steer}

        rows = {}
        for w in WS:
            if w == 0.0:
                v, label = v_last, "0 (last only)"
            elif w >= INF:
                v, label = v_mean, "inf (mean only)"
            else:
                v, label = unit(v_last + w * v_mean), f"{w:.3f}"
            rows[label] = evaluate(v)

        # quantify phi-separation: fraction of v_last explained by v_mean
        results[key] = {"model": name, "n_layers": nl, "layer": L,
                        "cos_mean_last": cos, "phi_delta": delta,
                        "raw_scale_ratio": rho, "phi_gamma": gamma,
                        "rows": rows}
        (out / f"neg_phi_{key}.json").write_text(json.dumps(results[key], indent=2))

        print(f"  cos(v_mean,v_last) {cos:+.3f} = phi^{delta:+.2f}   "
              f"scale ratio rho {rho:.3f} = phi^{gamma:+.2f}")
        print(f"  {'w':>16} {'detect':>6} {'cross':>5} {'content':>7} {'aX':>5} {'flip':>5} {'mGap':>6}")
        for label, r in rows.items():
            s = r["steer"]
            ax = "none" if s["a_cross"] is None else f"{s['a_cross']:+.1f}"
            fl = "-" if s["flip_rate"] is None else f"{s['flip_rate']:.2f}"
            mg = "-" if s["mean_gap"] is None else f"{s['mean_gap']:+.2f}"
            both = "BOTH" if (r["transfer"] >= 0.9 and r["cross"] <= 0.6 and s["mean_gap"] is not None and s["mean_gap"] <= 0) else ""
            print(f"  {label:>16} {r['transfer']:>6.2f} {r['cross']:>5.2f} {r['content']:>7.2f} "
                  f"{ax:>5} {fl:>5} {mg:>6}  {both}")
        print(flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_phi_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
