#!/usr/bin/env python3
"""Activation steering on Qwen2.5-1.5B: is the v2 frame a causal knob?

Estimate v_sent / v_form on the train minimal pairs at layer L, then on held-out
pairs feed the shared token prefix, inject alpha * v at the last token of layer
L, and measure the next-token logit gap between the pair's positive and negative
completion:

    gap = logit(pos_token) - logit(neg_token)

Controls: a shuffled-label direction (same data, labels permuted) and cross-frame
directions (v_sent on formality prompts, v_form on sentiment prompts).

Two pooling modes for the estimated direction: "mean" (masked mean over tokens,
the battery's pooling) and "last" (the last token, the same functional position
as the injection readout — expected to steer better).

    python llm/tools/qwen_steering.py --layers 10,14,18,22 --pool last
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def common_prefix(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[:i], a[i] if i < len(a) else None, b[i] if i < len(b) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", default="14")
    ap.add_argument("--pool", choices=["mean", "last"], default="last")
    ap.add_argument("--train", type=float, default=0.5)
    ap.add_argument("--alphas", default="0.1,0.25,0.5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "qwen-steering"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    layers = [int(x) for x in a.layers.split(",")]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    pairs_all = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())

    def hidden_at(ids_batch, L):
        maxlen = max(len(x) for x in ids_batch)
        ids = torch.zeros((len(ids_batch), maxlen), dtype=torch.long)
        mask = torch.zeros((len(ids_batch), maxlen))
        for i, x in enumerate(ids_batch):
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1.0
        ids, mask = ids.to(a.device), mask.to(a.device)
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[L].float()
        if a.pool == "last":
            idx = mask.sum(1).long() - 1
            return hs[torch.arange(len(ids_batch)), idx].cpu().numpy()
        mask = mask.clone()
        mask[:, 0] = 0.0                       # drop BOS, matching the battery
        return ((hs * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()

    def estimate(frame, L, null=False):
        ps = pairs_all[frame]
        ntr = max(1, int(round(a.train * len(ps))))
        ps = ps[:ntr]                          # train split only (no leakage)
        flat = [t for p in ps for t in p]
        H = hidden_at([tok(t)["input_ids"] for t in flat], L)
        diffs = H[0::2] - H[1::2]
        if null:
            rng = np.random.default_rng(123)
            signs = rng.choice([-1.0, 1.0], size=len(diffs))
            diffs = diffs * signs[:, None]
        return unit(diffs.mean(axis=0))

    def test_pairs(frame):
        ps = pairs_all[frame]
        n = len(ps)
        ntr = max(1, int(round(a.train * n)))
        rows = []
        for pos_s, neg_s in ps[ntr:]:
            pids, nids = tok(pos_s)["input_ids"], tok(neg_s)["input_ids"]
            prefix, ptok, ntok = common_prefix(pids, nids)
            if ptok is None or ntok is None or not prefix:
                continue
            rows.append((prefix, ptok, ntok))
        return rows

    sent_rows, form_rows = test_pairs("sentiment"), test_pairs("formality")

    def gap(prefix, ptok, ntok, v, alpha, L, mean_norm):
        ids = torch.tensor([prefix], device=a.device)
        handle = None
        if v is not None and alpha != 0.0:
            vec = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone()
                    d = (alpha * mean_norm) * vec
                    if h.ndim == 3:
                        h[:, -1, :] = h[:, -1, :] + d[None, :]
                    else:
                        h[-1, :] = h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)

            handle = model.model.layers[L - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                logits = model(ids).logits[0, -1]
        finally:
            if handle is not None:
                handle.remove()
        return float(logits[ptok] - logits[ntok])

    def run(rows, L, dirs, mean_norm):
        base = [gap(p, pt, nt, None, 0.0, L, mean_norm) for p, pt, nt in rows]
        res = {"n": len(rows), "base_mean_gap": float(np.mean(base)) if base else 0.0, "conditions": {}}
        for dname, v in dirs.items():
            for alpha in alphas:
                shifts, ok = [], []
                for (p, pt, nt), g0 in zip(rows, base):
                    gp = gap(p, pt, nt, v, +alpha, L, mean_norm) - g0
                    gm = gap(p, pt, nt, v, -alpha, L, mean_norm) - g0
                    shifts.append((gp - gm) / 2)
                    ok.append(gp > 0 and gm < 0)
                res["conditions"][f"{dname}_a{alpha}"] = {
                    "shift": float(np.mean(shifts)) if shifts else 0.0,
                    "sign_consistent": float(np.mean(ok)) if ok else 0.0,
                }
        return res

    all_results = {"model": MODEL, "pool": a.pool, "train_fraction": a.train,
                   "alphas": alphas, "layers": {}}
    for L in layers:
        v_sent = estimate("sentiment", L)
        v_form = estimate("formality", L)
        v_pol = estimate("politeness", L)
        v_null = estimate("sentiment", L, null=True)
        D = np.stack([v_sent, v_form, v_pol])
        _, _, Vt = np.linalg.svd(D)
        shared = unit(Vt[0])
        v_sent_res = unit(v_sent - (v_sent @ shared) * shared)
        v_form_res = unit(v_form - (v_form @ shared) * shared)
        with torch.no_grad():
            probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
            hs = model(probe, output_hidden_states=True).hidden_states[L].float()
            mean_norm = float(hs[0, -1].norm())
        dirs = {"sent": v_sent, "sent_res": v_sent_res,
                "form": v_form, "form_res": v_form_res, "null": v_null}
        print(f"[diag L{L}] cos(sent,form)={float(v_sent @ v_form):+.3f} "
              f"cos(sent,pol)={float(v_sent @ v_pol):+.3f} "
              f"cos(sent,res)={float(v_sent @ v_sent_res):+.3f}")
        sent = run(sent_rows, L, dirs, mean_norm)
        form = run(form_rows, L, dirs, mean_norm)
        all_results["layers"][str(L)] = {"mean_norm": mean_norm,
                                         "sentiment_prompts": sent,
                                         "formality_prompts": form}
        print(f"\n== layer {L} (pool {a.pool}, n_test sent {sent['n']}, form {form['n']}) ==")
        for label, r in (("sent", sent), ("form", form)):
            for dname in ("sent", "sent_res", "form", "form_res", "null"):
                for alpha in alphas:
                    c = r["conditions"][f"{dname}_a{alpha}"]
                    print(f"  prompts={label:4s} dir={dname:8s} a={alpha:<4} "
                          f"shift {c['shift']:+.3f}  sign {c['sign_consistent']:.2f}")

    (out / f"qwen_steering_{a.pool}.json").write_text(json.dumps(all_results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
