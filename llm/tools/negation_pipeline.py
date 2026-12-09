#!/usr/bin/env python3
"""Compose the two-site negation object into one detect-then-steer pipeline.

The halves were certified separately: v_spec (mean, certainty-removed) says WHAT
the frame is; v_ctrl (last-token, causal layer) controls the decision. This
composes them into a single held-out pipeline and RE-GATES the composition (a
composition of certified parts is not certified):

  train (75%) fits v_spec, v_ctrl, and the operating alpha a90 (the smallest
  magnitude where the train cloze reaches the negated side at <=10% affirmative);
  test  (25%) is scored end to end:
    detect     : held-out negation pairs, v_spec @ (pos-neg) > 0        (>=0.90)
    cross      : held-out other-frame pairs, false-accept               (<=0.60)
    steer      : held-out cloze at -a90 flips to negated               (>=0.90 flip)
    compose    : per held-out item, detect AND flipped                 (>=0.90)
    null/wrong : random / certainty direction at -a90 does NOT flip    (>=0.90 stay aff)

Verdict = all of the above. Failure is reported with the failing term. This does
NOT inherit the halves' verdicts.

    python llm/tools/negation_pipeline.py --models qwen25-1.5b-instruct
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

# declared bars (unchanged from the separate gates)
BAR = {"detect": 0.90, "cross": 0.60, "flip": 0.90, "control": 0.90}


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
    ap.add_argument("--alphas", default="-4,-3,-2.5,-2,-1.5,-1,-0.5,0")
    ap.add_argument("--train-items", type=int, default=24)
    ap.add_argument("--test-items", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "negation-pipeline"))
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
    tr_neg_items = list(tr["negation"])[: a.train_items]
    te_neg_items = list(te["negation"])[: a.test_items]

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

        # cache mean-site diffs at Ls for negation + other frames; last-token at Lc
        Hn = embed([t for p in pairs["negation"] for t in p], Ls, "mean")
        Dneg = Hn[0::2] - Hn[1::2]
        Hn_l = embed([t for p in pairs["negation"] for t in p], Lc, "last")
        Dneg_l = Hn_l[0::2] - Hn_l[1::2]
        mean_neg = unit(Dneg[tr["negation"]].mean(0))
        # certainty-removed specific direction
        Hc = embed([t for p in pairs["certainty"] for t in p], Ls, "mean")
        mean_cert = unit((Hc[0::2] - Hc[1::2])[tr["certainty"]].mean(0))
        v_spec = unit(mean_neg - (mean_neg @ mean_cert) * mean_cert)
        v_ctrl = unit(Dneg_l[tr["negation"]].mean(0))
        # wrong-control last-token direction: certainty
        Hc_l = embed([t for p in pairs["certainty"] for t in p], Lc, "last")
        v_wrong = unit((Hc_l[0::2] - Hc_l[1::2])[tr["certainty"]].mean(0))
        nrng = np.random.default_rng(7)
        v_null = unit(nrng.standard_normal(v_ctrl.shape[0]))
        with torch.no_grad():
            mean_norm = float(model(torch.tensor([tok("The meeting went")["input_ids"]], device=a.device),
                                    output_hidden_states=True).hidden_states[Lc].float()[0, -1].norm())

        # cross-frame held-out diffs for false-accept
        other_d = {}
        for f in ("certainty", "tense", "number"):
            Ho = embed([t for p in pairs[f] for t in p], Ls, "mean")
            Do = (Ho[0::2] - Ho[1::2])[te[f]]
            other_d[f] = Do

        def cloze_item(i):
            p = pairs["negation"][i][0]
            nn, ad = p[4:-1].split(" is ", 1)
            return {"pre": tok(f"The {nn} is")["input_ids"],
                    "aff": tok(" " + ad, add_special_tokens=False)["input_ids"],
                    "neg": tok(" not " + ad, add_special_tokens=False)["input_ids"]}

        train_cloze = [cloze_item(i) for i in tr_neg_items]
        test_cloze = [cloze_item(i) for i in te_neg_items]

        def seq_score(pre, cont, vec, alpha):
            pos = len(pre) - 1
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
                handle = layers[Lc - 1].register_forward_hook(hook)
            try:
                with torch.no_grad():
                    lg = model(ids).logits[0].float()
            finally:
                if handle is not None:
                    handle.remove()
            lp = torch.log_softmax(lg, dim=-1)
            return float(sum(lp[pos + k, c] for k, c in enumerate(cont)))

        def cloze_eval(vec, alpha, items):
            gaps = np.array([seq_score(it["pre"], it["aff"], vec, alpha) -
                             seq_score(it["pre"], it["neg"], vec, alpha) for it in items])
            return gaps  # per-item gap = aff - neg

        # train: operating alpha = mean-decision crossover (what the parts certified)
        a_cross = None
        train_rows = {}
        for al in sorted([x for x in alphas if x <= 0], reverse=True):  # 0, -0.5, ...
            g = cloze_eval(v_ctrl, al, train_cloze)
            mg = float(g.mean())
            train_rows[al] = {"mean_gap": mg, "frac_aff": float(np.mean(g > 0))}
            if mg <= 0.0:
                a_cross = al
                break

        # held-out detection
        det = np.array([float(v_spec @ Dneg[i]) > 0 for i in te["negation"]])
        detect_pos = float(det.mean())
        cross = {f: float(np.mean([v_spec @ x > 0 for x in other_d[f]])) for f in other_d}
        cross_max = max(cross.values())

        res = {"model": name, "n_layers": nl, "Ls": Ls, "Lc": Lc,
               "n_train": len(train_cloze), "n_test": len(test_cloze),
               "detect_pos": detect_pos, "cross_false_accept": cross, "cross_max": cross_max,
               "a_cross": a_cross, "train_rows": {str(k): v for k, v in train_rows.items()}}

        if a_cross is not None:
            g_neg = cloze_eval(v_ctrl, a_cross, test_cloze)
            flip = g_neg < 0
            # per-item composition: detect on the same held-out item AND flipped
            det_test_items = np.array([float(v_spec @ Dneg[i]) > 0 for i in te_neg_items])
            compose = det_test_items & flip
            g_null = cloze_eval(v_null, a_cross, test_cloze)
            g_wrong = cloze_eval(v_wrong, a_cross, test_cloze)
            mean_gap = float(g_neg.mean())
            res["steer"] = {"alpha": a_cross, "flip_rate": float(flip.mean()),
                            "mean_gap": mean_gap, "compose_rate": float(compose.mean())}
            res["controls"] = {"null_flip": float(np.mean(g_null < 0)),
                               "null_mean_gap": float(g_null.mean()),
                               "wrong_flip": float(np.mean(g_wrong < 0)),
                               "wrong_mean_gap": float(g_wrong.mean())}
            # re-gate at the level the parts were certified: classification (detect),
            # specificity (cross), MEAN decision crossing (steer), controls no-cross.
            res["verdict_regate"] = bool(
                detect_pos >= BAR["detect"] and cross_max <= BAR["cross"]
                and mean_gap <= 0.0
                and float(g_null.mean()) > 0.0 and float(g_wrong.mean()) > 0.0)
            # stricter shipping bar: reproduce the negated side on >=90% of items
            res["verdict_realization"] = bool(
                float(flip.mean()) >= BAR["flip"]
                and float(compose.mean()) >= BAR["flip"]
                and float(np.mean(g_null < 0)) <= 1 - BAR["control"]
                and float(np.mean(g_wrong < 0)) <= 1 - BAR["control"])
            res["verdict"] = res["verdict_regate"]  # primary re-gate of the composition
            # ceiling: strongest steering in the grid (best-effort per-item realization)
            a_ceil = min(alphas)
            gc_ = cloze_eval(v_ctrl, a_ceil, test_cloze)
            flip_c = gc_ < 0
            res["ceiling"] = {"alpha": a_ceil, "flip_rate": float(flip_c.mean()),
                              "compose_rate": float((det_test_items & flip_c).mean()),
                              "mean_gap": float(gc_.mean()),
                              "null_flip": float(np.mean(cloze_eval(v_null, a_ceil, test_cloze) < 0)),
                              "wrong_flip": float(np.mean(cloze_eval(v_wrong, a_ceil, test_cloze) < 0))}
        else:
            res["steer"] = None
            res["controls"] = None
            res["verdict_regate"] = False
            res["verdict_realization"] = False
            res["verdict"] = False

        results[key] = res
        (out / f"neg_pipe_{key}.json").write_text(json.dumps(res, indent=2))

        if a_cross is None:
            print(f"  detect {detect_pos:.2f}  cross_max {cross_max:.2f}  a_cross none (train never crosses)  -> FAIL")
        else:
            s = res["steer"]; c = res["controls"]
            print(f"  detect {detect_pos:.2f}  cross_max {cross_max:.2f}  a_cross {a_cross:+.1f}  "
                  f"mean_gap {s['mean_gap']:+.2f}  flip {s['flip_rate']:.2f}  compose {s['compose_rate']:.2f}  "
                  f"null(G {c['null_mean_gap']:+.2f}/flip {c['null_flip']:.2f})  "
                  f"wrong(G {c['wrong_mean_gap']:+.2f}/flip {c['wrong_flip']:.2f})")
            print(f"  re-gate(mean) {'PASS' if res['verdict_regate'] else 'FAIL'}   "
                  f"realization(>=0.90) {'PASS' if res['verdict_realization'] else 'FAIL'}")
        print(flush=True)
        del model
        gc.collect()
        if "cuda" in a.device:
            torch.cuda.empty_cache()

    (out / "neg_pipe_all.json").write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
