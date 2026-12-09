#!/usr/bin/env python3
"""Final negation gate on the expanded pair set.

The 0.67 refusal was driven by 3-pair held-out sets for tense/number. With 40
nouns and resampled splits the specificity is 0.45-0.56 (< 0.60). This runs one
consolidated gate and its cross controls:

  specificity : mean-site negation direction, certainty (truth-modal) removed,
                L14; also the plain resid_all construction for comparison
  control     : last-token negation direction, L16 and L22
  null        : random directions at the control layer
  wrong spec  : certainty mean direction on the negation pairs
  wrong ctrl  : certainty last-token direction on the negation prompts

Thresholds are unchanged throughout: transfer/content >= 0.90, orth cross
<= 0.60, causal >= 0.90, null |shift| <= 0.5 * |causal shift|.

    python llm/tools/negation_final.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NOUNS = ["cat", "dog", "book", "car", "tree", "bird", "door", "cup", "chair", "lamp",
         "pen", "phone", "table", "window", "bottle", "key", "hat", "coat", "shoe", "bag",
         "map", "clock", "plate", "bowl", "fork", "spoon", "towel", "shirt", "sock", "ring",
         "stick", "stone", "cloud", "river", "road", "wall", "field", "bridge", "garden", "ladder"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]
SYNTAX = ("certainty", "tense", "number", "negation")
OTHERS = tuple(f for f in SYNTAX if f != "negation")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--spec-layer", type=int, default=14)
    ap.add_argument("--ctrl-layers", default="16,22")
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--nulls", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-final"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ctrl_layers = [int(x) for x in a.ctrl_layers.split(",")]
    alphas = [float(x) for x in a.alphas.split(",")]
    Ls = a.spec_layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()

    def embed(texts, L, mode):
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

    pairs = {
        "tense": [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS],
        "number": [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS],
        "negation": [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ],
        "certainty": [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                      for n in NOUNS for ad in ADJ],
    }
    n = {f: len(pairs[f]) for f in SYNTAX}
    rng = np.random.default_rng(a.seed)
    tr = {f: rng.choice(n[f], size=max(2, int(round(0.75 * n[f]))), replace=False) for f in SYNTAX}
    te = {f: np.setdiff1d(np.arange(n[f]), tr[f]) for f in SYNTAX}

    def mean_split(f, L):
        H = embed([t for p in pairs[f] for t in p], L, "mean")
        pos, neg = H[0::2], H[1::2]
        d = {"pos": pos, "neg": neg, "D": pos - neg}
        return {"mean": unit(d["D"][tr[f]].mean(0)),
                "Dte": d["D"][te[f]], "pos_te": pos[te[f]], "neg_te": neg[te[f]]}

    md = {f: mean_split(f, Ls) for f in SYNTAX}

    def resid(dirs, remove):
        v = dirs["negation"].copy()
        for g in remove:
            m = dirs[g]; v = v - (v @ m) * m
        return unit(v)

    def spec_metrics(v):
        transfer = float(np.mean([v @ x > 0 for x in md["negation"]["Dte"]]))
        cross_frames = {g: float(np.mean([v @ x > 0 for x in md[g]["Dte"]])) for g in OTHERS}
        same = []
        for i in range(len(md["negation"]["pos_te"])):
            aa = md["negation"]["pos_te"][i] - (md["negation"]["pos_te"][i] @ v) * v
            bb = md["negation"]["neg_te"][i] - (md["negation"]["neg_te"][i] @ v) * v
            same.append(float(aa @ bb / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-30)))
        return {"transfer": transfer, "content": float(np.mean(same)),
                "orth_cross": max(cross_frames.values()), "cross_frames": cross_frames}

    dirs = {f: md[f]["mean"] for f in SYNTAX}
    v_cert = resid(dirs, ("certainty",))
    v_all = resid(dirs, OTHERS)
    v_wrong = unit(dirs["certainty"].copy())
    spec = {"remove_cert_only": spec_metrics(v_cert),
            "resid_all": spec_metrics(v_all),
            "wrong_spec_certainty": spec_metrics(v_wrong)}

    # last-token control directions
    last_dir = {}
    for Lc in ctrl_layers:
        Hs = embed([t for p in pairs["negation"] for t in p], Lc, "last")
        last_dir[Lc] = unit((Hs[0::2] - Hs[1::2]).mean(0))
    Hs = embed([t for p in pairs["certainty"] for t in p], ctrl_layers[0], "last")
    cert_last = unit((Hs[0::2] - Hs[1::2]).mean(0))

    def causal(vec, L):
        prompts = []
        for i in te["negation"]:
            p = pairs["negation"][i][0]
            nn, ad = p[4:-1].split(" is ", 1)
            prompts.append((tok(f"The {nn} is")["input_ids"],
                            tok(" " + ad, add_special_tokens=False)["input_ids"][0],
                            tok(" not", add_special_tokens=False)["input_ids"][0]))
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

        def gap(prefix, pt, nt, v, alpha):
            ids = torch.tensor([prefix], device=a.device); handle = None
            if v is not None and alpha != 0.0:
                tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

                def hook(module, inp, output):
                    def add(h):
                        h = h.clone(); dd = (alpha * mean_norm) * tv
                        h[:, -1, :] = h[:, -1, :] + dd[None, :] if h.ndim == 3 else h[-1, :] + dd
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

        base = [gap(pre, pt, nt, None, 0.0) for pre, pt, nt in prompts]
        shifts, ok = [], []
        for al in alphas:
            for (pre, pt, nt), g0 in zip(prompts, base):
                gp = gap(pre, pt, nt, vec, +al) - g0
                gm = gap(pre, pt, nt, vec, -al) - g0
                shifts.append((gp - gm) / 2); ok.append(gp > 0 and gm < 0)
        return float(np.mean(shifts)), float(np.mean(ok))

    causal_res = {}
    for Lc in ctrl_layers:
        cs, cn = causal(last_dir[Lc], Lc)
        nrng = np.random.default_rng(7)
        nulls = [causal(unit(nrng.standard_normal(last_dir[Lc].shape[0])), Lc)[0] for _ in range(a.nulls)]
        causal_res[Lc] = {"shift": cs, "sign": cn, "null": float(np.mean(nulls))}
    cs_w, cn_w = causal(cert_last, ctrl_layers[0])
    causal_res["wrong_ctrl_certainty"] = {"shift": cs_w, "sign": cn_w}

    def verdict(s, c):
        return bool(s["transfer"] >= 0.9 and s["content"] >= 0.9 and s["orth_cross"] <= 0.6
                    and (c["sign"] or 0) >= 0.9 and abs(c["null"]) <= 0.5 * max(abs(c["shift"]), 1e-6))

    final = {"remove_cert_only": spec["remove_cert_only"],
             "resid_all": spec["resid_all"],
             "wrong_spec_certainty": spec["wrong_spec_certainty"],
             "causal": {str(k): v for k, v in causal_res.items()},
             "verdicts": {}}
    for name in ("remove_cert_only", "resid_all"):
        for Lc in ctrl_layers:
            final["verdicts"][f"{name}|Lc{Lc}"] = verdict(spec[name], causal_res[Lc])
    final["verdicts"]["wrong_spec|Lc%d" % ctrl_layers[0]] = verdict(spec["wrong_spec_certainty"],
                                                                     causal_res[ctrl_layers[0]])
    final["verdicts"]["wrong_ctrl|Lc%d" % ctrl_layers[0]] = verdict(
        spec["remove_cert_only"], {"sign": cn_w, "null": 0.0, "shift": cs_w})

    result = {"model": a.model, "spec_layer": Ls, "ctrl_layers": ctrl_layers,
              "nouns": len(NOUNS), "seed": a.seed,
              "test_sizes": {f: int(len(te[f])) for f in SYNTAX},
              "final": final,
              "note": "final negation gate on expanded pairs; thresholds unchanged"}
    (out / f"neg_final_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))

    print(f"spec layer {Ls}, seed {a.seed}, test sizes {result['test_sizes']}")
    for name in ("remove_cert_only", "resid_all", "wrong_spec_certainty"):
        s = spec[name]
        print(f"{name:>20}: trans {s['transfer']:.2f}  cont {s['content']:.2f}  orth {s['orth_cross']:.2f}  "
              f"per-frame { {g: round(x,2) for g,x in s['cross_frames'].items()} }")
    for k, c in causal_res.items():
        print(f"causal {k:>18}: shift {c['shift']:+.2f}  sign {c['sign']}  null {c.get('null')}")
    print("verdicts:", json.dumps(final["verdicts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
