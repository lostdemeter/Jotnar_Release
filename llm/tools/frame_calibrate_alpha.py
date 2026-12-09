#!/usr/bin/env python3
"""Alpha calibration: turn "per-unit effect" into a usable steering strength.

For each axis (frame) and model, sweep the injection strength alpha on the axis's own
decision and record the dose-response. Reports per axis/model:
  - slope         : per-unit shift at small alpha (the linear gain);
  - linear_until  : largest alpha where shift/alpha stays >= 0.8*slope;
  - crossover     : alpha where the absolute margin crosses 0 (decision flips), or None;
  - sat_ratio     : shift(max) / (slope*max)  (<1 = saturated);
  - monotone/finite sanity.

A control surface is composable where the knobs are in their linear regime; this finds it.

    python llm/tools/frame_calibrate_alpha.py --models qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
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

MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "mistral-7b-v02": "mistralai/Mistral-7B-Instruct-v0.2",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}
FRAMES = ("negation", "certainty", "tense", "number", "sentiment", "formality")


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def get_layers(m):
    for p in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
        cur, ok = m, True
        for q in p.split("."):
            if hasattr(cur, q):
                cur = getattr(cur, q)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            return list(cur)
    raise SystemExit("no layers")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct")
    ap.add_argument("--frames", default=",".join(FRAMES))
    ap.add_argument("--alphas", default="0,0.25,0.5,1,2,4,8")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--max-prompts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "calibrate-alpha"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    frames = [x.strip() for x in a.frames.split(",") if x.strip()]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())

    def pairs_for(f):
        if f == "negation":
            return [(f"The {n} is {ad}.", f"The {n} is not {ad}.") for n in NOUNS for ad in ADJ]
        if f == "certainty":
            return [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                    for n in NOUNS for ad in ADJ]
        if f == "tense":
            return [(f"The {n} walks.", f"The {n} walked.") for n in NOUNS]
        if f == "number":
            return [(f"The {n} is here.", f"The {n}s are here.") for n in NOUNS]
        return [tuple(p) for p in style[f]]

    results = {}
    for key in [k.strip() for k in a.models.split(",") if k.strip()]:
        name = MODELS.get(key, key)
        print(f"\n########## {key} :: {name} ##########", flush=True)
        tok = AutoTokenizer.from_pretrained(name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
        layers = get_layers(model); nl = len(layers)
        L = max(1, min(nl, int(round(a.ctrl_frac * nl))))
        print(f"n_layers {nl} layer L{L}", flush=True)

        def last_states(texts):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=160).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    ix = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
            return H
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

        def decision_prompts(f):
            ps = pairs_for(f)
            rng = np.random.default_rng(a.seed)
            idx = rng.permutation(len(ps)); ntr = max(1, int(round(0.75 * len(ps))))
            te = list(np.sort(idx[ntr:])); outl = []
            for i in te:
                p, q = ps[i]
                pid = tok(p)["input_ids"]; qid = tok(q)["input_ids"]
                j = 0
                while j < min(len(pid), len(qid)) and pid[j] == qid[j]:
                    j += 1
                if j >= 1 and j < len(pid) and j < len(qid):
                    outl.append((torch.tensor([pid[:j]], device=a.device), pid[j], qid[j]))
                if len(outl) >= a.max_prompts:
                    break
            return outl

        def direction(f):
            ps = pairs_for(f)
            rng = np.random.default_rng(a.seed)
            idx = rng.permutation(len(ps)); ntr = max(1, int(round(0.75 * len(ps))))
            H = last_states([t for i in np.sort(idx[:ntr]) for t in ps[i]])
            return unit((H[0::2] - H[1::2]).mean(0))

        def gap(ids, pt, nt, vec, alpha):
            handle = None
            if vec is not None and alpha != 0.0:
                tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)
                def hook(m, i, o):
                    def add(h):
                        h = h.clone(); h[:, -1, :] = h[:, -1, :] + (alpha * mean_norm) * tv[None, :]
                        return h
                    return (add(o[0]),) + tuple(o[1:]) if isinstance(o, tuple) else add(o)
                handle = layers[L - 1].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lg = model(ids).logits[0, -1].float()
            finally:
                if handle is not None:
                    handle.remove()
            return float(lg[pt] - lg[nt])

        res = {}
        for f in frames:
            d = direction(f); prompts = decision_prompts(f)
            if not prompts:
                continue
            g0 = float(np.mean([gap(i, pt, nt, None, 0.0) for i, pt, nt in prompts]))
            shift = {}
            for al in alphas:
                if al == 0.0:
                    shift[al] = 0.0; continue
                shift[al] = float(np.mean([gap(i, pt, nt, d, al) - g0 for i, pt, nt in prompts]))
            small = [al for al in alphas if 0 < al <= 1]
            slope = float(np.median([shift[al] / al for al in small])) if small else None
            lin = None
            if slope and slope > 0:
                for al in alphas:
                    if al == 0:
                        continue
                    if shift[al] / al >= 0.8 * slope:
                        lin = al
            mx = max(alphas)
            sat = (shift[mx] / (slope * mx)) if (slope and slope > 0 and mx > 0) else None
            # crossover: g0 + shift crosses 0 (linear interpolation over alphas)
            cross = None
            pts = [(0.0, g0)] + [(al, g0 + shift[al]) for al in sorted(x for x in alphas if x > 0)]
            for k in range(len(pts) - 1):
                a0, v0 = pts[k]; a1, v1 = pts[k + 1]
                if (v0 > 0) != (v1 > 0) and v0 != v1:
                    cross = a0 + (0 - v0) / (v1 - v0) * (a1 - a0)
                    break
            finite = all(np.isfinite([g0] + [g0 + shift[al] for al in alphas]))
            res[f] = {"g0": g0, "shift": {str(al): shift[al] for al in alphas},
                      "slope": slope, "linear_until": lin, "sat_ratio": sat,
                      "crossover": cross, "finite": bool(finite)}
            cr = "none" if cross is None else f"{cross:.2f}"
            print(f"  {f:>10}: g0 {g0:+.2f}  slope {slope*1e3:+.1f}e-3  linear_until {lin}  "
                  f"crossover {cr}  sat {('%.2f' % sat) if sat else '-'}  finite {finite}", flush=True)
        results[key] = {"model": name, "layer": L, "alphas": alphas, "axes": res}
        (out / f"calib_{key}.json").write_text(json.dumps(results[key], indent=2))
        del model
        import gc; gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "calib_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
