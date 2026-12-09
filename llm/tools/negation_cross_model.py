#!/usr/bin/env python3
"""Cross-model negation: does the two-site object certify on other systems?

Re-runs the expanded negation gate on several architectures, resolving layers by
relative depth so the comparison is per-model, not per-index:

  specificity : mean-site negation direction with the certainty (truth-modal)
                axis removed; also plain resid_all
  control     : last-token negation direction
  also measure: the raw truth-modal axis (raw negation dir on certainty pairs,
                and vice versa) — the cross-model version of the finding that
                negation and certainty share a direction
  controls    : wrong spec (certainty mean on negation pairs) and wrong control
                (certainty last-token on negation prompts) must fail

Thresholds unchanged: transfer/content >= 0.90, orth cross <= 0.60,
causal >= 0.90, null |shift| <= 0.5 * |causal shift|.

Layers are relative: spec at round(0.5*n), control at round(f*n) for f in
{0.6, 0.8}. Architecture handled via the frame_loop layer-list convention.

    python llm/tools/negation_cross_model.py --models qwen25-1.5b-instruct,tinyllama-1.1b
    python llm/tools/negation_cross_model.py --models mistral-7b,pythia-1.4b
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
SYNTAX = ("certainty", "tense", "number", "negation")
OTHERS = tuple(f for f in SYNTAX if f != "negation")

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
    raise SystemExit(f"could not find a decoder layer list in {type(m).__name__}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="qwen25-1.5b-instruct,qwen25-1.5b-base,"
                                         "qwen25-coder-1.5b,tinyllama-1.1b")
    ap.add_argument("--spec-frac", type=float, default=0.5)
    ap.add_argument("--ctrl-fracs", default="0.6,0.8")
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--nulls", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-cross-model"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ctrl_fracs = [float(x) for x in a.ctrl_fracs.split(",")]
    alphas = [float(x) for x in a.alphas.split(",")]

    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
        Ls = max(1, int(round(a.spec_frac * nl)))
        ctrl_layers = sorted(set(max(1, min(nl, int(round(f * nl)))) for f in ctrl_fracs))
        print(f"n_layers {nl}  spec L{Ls}  ctrl {ctrl_layers}", flush=True)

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

        def mean_split(f, L):
            H = embed([t for p in pairs[f] for t in p], L, "mean")
            pos, neg = H[0::2], H[1::2]
            return {"mean": unit((pos - neg)[tr[f]].mean(0)),
                    "Dte": (pos - neg)[te[f]], "pos_te": pos[te[f]], "neg_te": neg[te[f]]}

        md = {f: mean_split(f, Ls) for f in SYNTAX}

        def resid(remove):
            v = md["negation"]["mean"].copy()
            for g in remove:
                m = md[g]["mean"]; v = v - (v @ m) * m
            return unit(v)

        def spec_metrics(v):
            transfer = float(np.mean([v @ x > 0 for x in md["negation"]["Dte"]]))
            cf = {g: float(np.mean([v @ x > 0 for x in md[g]["Dte"]])) for g in OTHERS}
            same = []
            for i in range(len(md["negation"]["pos_te"])):
                aa = md["negation"]["pos_te"][i] - (md["negation"]["pos_te"][i] @ v) * v
                bb = md["negation"]["neg_te"][i] - (md["negation"]["neg_te"][i] @ v) * v
                same.append(float(aa @ bb / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-30)))
            return {"transfer": transfer, "content": float(np.mean(same)),
                    "orth_cross": max(cf.values()), "cross_frames": cf}

        v_cert = resid(("certainty",))
        v_all = resid(OTHERS)
        spec = {"remove_cert_only": spec_metrics(v_cert), "resid_all": spec_metrics(v_all),
                "wrong_spec_certainty": spec_metrics(unit(md["certainty"]["mean"].copy()))}
        truth_modal = {
            "raw_neg_on_certainty_pairs": float(np.mean(
                [unit(md["negation"]["mean"]) @ x > 0 for x in md["certainty"]["Dte"]])),
            "raw_cert_on_negation_pairs": float(np.mean(
                [unit(md["certainty"]["mean"]) @ x > 0 for x in md["negation"]["Dte"]])),
        }

        last_dir = {}
        for Lc in ctrl_layers:
            Hs = embed([t for p in pairs["negation"] for t in p], Lc, "last")
            last_dir[Lc] = unit((Hs[0::2] - Hs[1::2]).mean(0))
        Hs = embed([t for p in pairs["certainty"] for t in p], ctrl_layers[0], "last")
        cert_last = unit((Hs[0::2] - Hs[1::2]).mean(0))

        def causal(vec, L):
            prompts = []
            for i in te["negation"][:24]:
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
                    handle = layers[L - 1].register_forward_hook(hook)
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
        causal_res["wrong_ctrl_certainty"] = {"shift": cs_w, "sign": cn_w, "null": None}

        def verdict(s, c):
            return bool(s["transfer"] >= 0.9 and s["content"] >= 0.9 and s["orth_cross"] <= 0.6
                        and (c["sign"] or 0) >= 0.9
                        and (c.get("null") is None or abs(c["null"]) <= 0.5 * max(abs(c["shift"]), 1e-6)))

        verdicts = {}
        for nm in ("remove_cert_only", "resid_all"):
            for Lc in ctrl_layers:
                verdicts[f"{nm}|Lc{Lc}"] = verdict(spec[nm], causal_res[Lc])
        verdicts[f"wrong_spec|Lc{ctrl_layers[0]}"] = verdict(spec["wrong_spec_certainty"],
                                                             causal_res[ctrl_layers[0]])
        verdicts[f"wrong_ctrl|Lc{ctrl_layers[0]}"] = verdict(spec["remove_cert_only"],
                                                             causal_res["wrong_ctrl_certainty"])

        results[key] = {"model": name, "n_layers": nl, "spec_layer": Ls, "ctrl_layers": ctrl_layers,
                        "spec": spec, "truth_modal": truth_modal,
                        "causal": {str(k): v for k, v in causal_res.items()},
                        "verdicts": verdicts}
        (out / f"neg_cross_{key}.json").write_text(json.dumps(results[key], indent=2))

        for nm in ("remove_cert_only", "resid_all"):
            s = spec[nm]
            print(f"  spec {nm:>16}: trans {s['transfer']:.2f} cont {s['content']:.2f} "
                  f"orth {s['orth_cross']:.2f}  per-frame { {g: round(x,2) for g,x in s['cross_frames'].items()} }")
        print(f"  truth-modal: raw_neg_on_cert {truth_modal['raw_neg_on_certainty_pairs']:.2f}  "
              f"raw_cert_on_neg {truth_modal['raw_cert_on_negation_pairs']:.2f}")
        for k, c in causal_res.items():
            print(f"  causal {str(k):>18}: shift {c['shift']:+.2f} sign {c['sign']} null {c.get('null')}")
        print(f"  verdicts: {json.dumps(verdicts)}", flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_cross_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
