#!/usr/bin/env python3
"""Certify a discovered frame design the hard way: pre-registered, k-fold, cross-model.

frame_loop's auto-discovery accepted candidate designs (e.g. applied_politeness_modal)
on a single split. This takes a design AS DECLARED, holds out folds, and gates it on
Qwen1.5B / Qwen7B / Mistral7B / Pythia:
  - direction (mean-pooled) estimated on train folds;
  - transfer + content on held-out pairs;
  - causal sign on the design's own shared-prefix decision (polite vs rude marker),
    last-token direction, vs a Gaussian null.

Gate per fold: transfer >= 0.9, content >= 0.9, causal sign >= 0.9, |null| <= 0.5*shift.

    python llm/tools/negation_certify_design.py --frame politeness --designs modal,please_listen
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "llm" / "auto"))

MODELS = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "mistral-7b-v02": "mistralai/Mistral-7B-Instruct-v0.2",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}
T = {"transfer": 0.90, "content": 0.90, "causal_sign": 0.90, "null_frac": 0.50}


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
    ap.add_argument("--frame", default="politeness")
    ap.add_argument("--designs", default="modal,please_listen")
    ap.add_argument("--models", default="qwen25-1.5b-instruct,qwen25-7b-instruct,mistral-7b-v02")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--ctrl-frac", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "certify-design"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]

    import frame_loop as fl
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cands = fl.gen_candidates(a.frame)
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

        def embed(texts, mode):
            H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
            with torch.no_grad():
                for i in range(0, len(texts), 16):
                    enc = tok(texts[i:i + 16], return_tensors="pt", padding=True, truncation=True,
                              max_length=128).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    if mode == "last":
                        ix = enc["attention_mask"].sum(1).long() - 1
                        H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
                    else:
                        m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                        H[i:i + len(enc["input_ids"])] = ((hs * m.unsqueeze(-1)).sum(1) /
                                                          m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
            return H
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

        def causal_prompt(p, q):
            pid = tok(p)["input_ids"]; qid = tok(q)["input_ids"]
            j = 0
            while j < min(len(pid), len(qid)) and pid[j] == qid[j]:
                j += 1
            if j >= len(pid) or j >= len(qid):
                return None
            return (torch.tensor([pid[:j]], device=a.device), pid[j], qid[j])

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

        entry = {}
        for design in [d.strip() for d in a.designs.split(",")]:
            pairs = cands[design]
            rng = np.random.default_rng(a.seed)
            perm = rng.permutation(len(pairs)); folds = np.array_split(perm, a.folds)
            fold_ok, rows = [], []
            for fi in range(a.folds):
                test = list(folds[fi]); train = list(np.concatenate([folds[j] for j in range(a.folds) if j != fi]))
                Htr = embed([t for i in train for t in pairs[i]], "mean")
                Dtr = Htr[0::2] - Htr[1::2]; mean_dir = unit(Dtr.mean(0))
                Htr_l = embed([t for i in train for t in pairs[i]], "last")
                last_dir = unit((Htr_l[0::2] - Htr_l[1::2]).mean(0))
                Hte = embed([t for i in test for t in pairs[i]], "mean")
                transfer = float(np.mean([mean_dir @ (Hte[2 * k] - Hte[2 * k + 1]) > 0 for k in range(len(test))]))
                same = []
                for k in range(len(test)):
                    aa = Hte[2 * k] - (Hte[2 * k] @ mean_dir) * mean_dir
                    bb = Hte[2 * k + 1] - (Hte[2 * k + 1] @ mean_dir) * mean_dir
                    same.append(float(aa @ bb / (np.linalg.norm(aa) * np.linalg.norm(bb) + 1e-30)))
                content = float(np.mean(same))
                prompts = [causal_prompt(*pairs[i]) for i in test]
                prompts = [x for x in prompts if x]
                if prompts:
                    base = [gap(i, pt, nt, None, 0.0) for i, pt, nt in prompts]
                    shifts, ok = [], []
                    for al in alphas:
                        for (i, pt, nt), g0 in zip(prompts, base):
                            gp = gap(i, pt, nt, last_dir, +al) - g0
                            gm = gap(i, pt, nt, last_dir, -al) - g0
                            shifts.append((gp - gm) / 2); ok.append(gp > 0 and gm < 0)
                    cs, cn = float(np.mean(shifts)), float(np.mean(ok))
                    nrng = np.random.default_rng(100 + fi)
                    null = [np.mean([ (gap(i, pt, nt, unit(nrng.standard_normal(last_dir.shape[0])), al) -
                                       gap(i, pt, nt, None, 0.0)) for i, pt, nt in prompts])
                            for al in [alphas[0]]]
                    nm = float(np.mean(null))
                else:
                    cs, cn, nm = None, None, 0.0
                passed = bool(transfer >= T["transfer"] and content >= T["content"] and cn is not None
                              and cn >= T["causal_sign"] and abs(nm) <= T["null_frac"] * max(abs(cs), 1e-6))
                fold_ok.append(passed)
                rows.append({"fold": fi, "transfer": transfer, "content": content,
                             "causal_shift": cs, "causal_sign": cn, "null": nm, "passed": passed})
            entry[design] = {"pass_rate": float(np.mean(fold_ok)), "rows": rows}
            print(f"  design {design:>14}: pass {np.mean(fold_ok):.2f}  " +
                  " ".join("P" if r["passed"] else "F" for r in rows), flush=True)
        results[key] = {"model": name, "layer": L, "designs": entry,
                        "thresholds": T, "frame": a.frame}
        (out / f"cert_design_{key}.json").write_text(json.dumps(results[key], indent=2))
        del model
        import gc; gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "cert_design_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
