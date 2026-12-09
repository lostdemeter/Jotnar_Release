#!/usr/bin/env python3
"""Tie the cloze flip to the CERTIFIED two-site object.

The two-site gate certified: a mean-site, certainty-removed negation direction
(the SPECIFIC half; orth cross 0.43 at L14) and a last-token negation direction
(the CAUSAL half; sign 1.00 at L16/L22). The cloze flipped a forced choice using a
last-token direction at 0.75n. Is the flipping direction the certified causal half,
or just a large perturbation?

This runs the same cloze while varying the direction and the injection layer:

  last@Lc        last-token negation direction, injected at the causal layer
  mean_cert@Ls   mean certainty-removed direction (the SPECIFIC half), at its layer
  mean_cert@Lc   the specific direction injected at the causal layer (isolates dir)
  last@Ls        the causal direction injected at the specific layer (isolates layer)
  null@Lc        Gaussian-random perturbation at the causal layer

Prediction if the flip is the certified object: last@Lc flips; mean_cert@Ls does
not (specific != causal); mean_cert@Lc does not (direction, not layer); null does
not. If mean_cert@Lc flips too, the flip is a perturbation, not the certified
direction.

    python llm/tools/negation_tie_flip.py --models qwen25-1.5b-instruct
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
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}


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
    ap.add_argument("--spec-frac", type=float, default=0.5)
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="-3,-2,-1.5,-1,-0.5,0,0.5,1,1.5")
    ap.add_argument("--n-prompts", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-tie-flip"))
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
    }
    n = {f: len(pairs[f]) for f in pairs}
    rng = np.random.default_rng(a.seed)
    tr = {f: rng.choice(n[f], size=max(2, int(round(0.75 * n[f]))), replace=False) for f in pairs}
    te = {f: np.setdiff1d(np.arange(n[f]), tr[f]) for f in pairs}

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
        Ls = max(1, min(nl, int(round(a.spec_frac * nl))))
        Lc = max(1, min(nl, int(round(a.ctrl_frac * nl))))
        print(f"n_layers {nl}  spec L{Ls}  causal L{Lc}", flush=True)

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

        def dirs_at(L):
            Hn = embed([t for p in pairs["negation"] for t in p], L, "mean")
            Dn = (Hn[0::2] - Hn[1::2])[tr["negation"]]
            Hnl = embed([t for p in pairs["negation"] for t in p], L, "last")
            Dnl = (Hnl[0::2] - Hnl[1::2])[tr["negation"]]
            Hc = embed([t for p in pairs["certainty"] for t in p], L, "mean")
            Dc = (Hc[0::2] - Hc[1::2])[tr["certainty"]]
            mean_neg = unit(Dn.mean(0))
            mean_cert_frame = unit(Dc.mean(0))
            mean_cert_spec = unit(mean_neg - (mean_neg @ mean_cert_frame) * mean_cert_frame)
            last_neg = unit(Dnl.mean(0))
            return {"mean_neg": mean_neg, "mean_cert_spec": mean_cert_spec,
                    "mean_cert_frame": mean_cert_frame, "last": last_neg}

        dLs = dirs_at(Ls)
        dLc = dirs_at(Lc)
        nrng = np.random.default_rng(7)
        v_null_Lc = unit(nrng.standard_normal(dLc["last"].shape[0]))

        def mean_norm_at(L):
            with torch.no_grad():
                return float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                   output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

        mn = {Ls: mean_norm_at(Ls), Lc: mean_norm_at(Lc)}

        # cloze items
        items = []
        for i in te["negation"][: a.n_prompts]:
            p = pairs["negation"][i][0]
            nn, ad = p[4:-1].split(" is ", 1)
            items.append({"prefix": f"The {nn} is", "adj": ad,
                          "pre": tok(f"The {nn} is")["input_ids"],
                          "aff": tok(" " + ad, add_special_tokens=False)["input_ids"],
                          "neg": tok(" not " + ad, add_special_tokens=False)["input_ids"]})

        def seq_score(pre, cont, vec, alpha, L):
            pos = len(pre) - 1
            ids = torch.tensor([pre + cont], device=a.device)
            handle = None
            if vec is not None and alpha != 0.0:
                tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)
                mnorm = mn[L]

                def hook(module, inp, output):
                    def add(h):
                        h = h.clone(); dd = (alpha * mnorm) * tv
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

        def evaluate(vec, alpha, L):
            gaps = []
            for it in items:
                gaps.append(seq_score(it["pre"], it["aff"], vec, alpha, L) -
                            seq_score(it["pre"], it["neg"], vec, alpha, L))
            gaps = np.array(gaps)
            return {"frac_aff": float(np.mean(gaps > 0)), "mean_gap": float(gaps.mean())}

        conditions = {
            "last@Lc": (dLc["last"], Lc),
            "mean_cert@Ls": (dLs["mean_cert_spec"], Ls),
            "mean_cert@Lc": (dLc["mean_cert_spec"], Lc),
            "last@Ls": (dLs["last"], Ls),
            "mean_neg@Lc": (dLc["mean_neg"], Lc),
            "null@Lc": (v_null_Lc, Lc),
        }

        def flip_of(rows):
            for i in range(len(alphas) - 1):
                g0, g1 = rows[alphas[i]]["mean_gap"], rows[alphas[i + 1]]["mean_gap"]
                if g0 < 0 <= g1:
                    return alphas[i] + (-g0) / (g1 - g0) * (alphas[i + 1] - alphas[i])
            return None

        cond_res = {}
        for cname, (vec, L) in conditions.items():
            rows = {al: evaluate(vec, al, L) for al in alphas}
            cond_res[cname] = {"layer": L, "flip_alpha": flip_of(rows),
                               "rows": {str(k): v for k, v in rows.items()},
                               "frac_aff_at_-3": rows[alphas[0]]["frac_aff"],
                               "frac_aff_at_+1.5": rows[alphas[-1]]["frac_aff"],
                               "gap_at_-3": rows[alphas[0]]["mean_gap"]}

        def cos(a, b):
            return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

        diag = {
            "cos_lastLc_meanCertLs": cos(dLc["last"], dLs["mean_cert_spec"]),
            "cos_lastLc_meanCertLc": cos(dLc["last"], dLc["mean_cert_spec"]),
            "cos_lastLc_meanNegLc": cos(dLc["last"], dLc["mean_neg"]),
            "cos_lastLc_lastLs": cos(dLc["last"], dLs["last"]),
        }

        results[key] = {"model": name, "n_layers": nl, "Ls": Ls, "Lc": Lc,
                        "n_items": len(items), "alphas": alphas,
                        "conditions": cond_res, "diag": diag}
        (out / f"neg_tie_{key}.json").write_text(json.dumps(results[key], indent=2))

        print(f"  {'condition':>15} {'layer':>5} {'flip_a':>8} {'aff@-3':>7} {'aff@+1.5':>8} {'gap@-3':>7}")
        for cname, r in cond_res.items():
            fa = "none" if r["flip_alpha"] is None else f"{r['flip_alpha']:+.2f}"
            print(f"  {cname:>15} {r['layer']:>5} {fa:>8} {r['frac_aff_at_-3']:>7.2f} "
                  f"{r['frac_aff_at_+1.5']:>8.2f} {r['gap_at_-3']:>+7.2f}")
        print(f"  cos(last@Lc, mean_cert@Ls) {diag['cos_lastLc_meanCertLs']:+.2f}  "
              f"cos(last@Lc, mean_cert@Lc) {diag['cos_lastLc_meanCertLc']:+.2f}  "
              f"cos(last@Lc, last@Ls) {diag['cos_lastLc_lastLs']:+.2f}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_tie_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
