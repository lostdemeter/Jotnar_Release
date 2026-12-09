#!/usr/bin/env python3
"""Autogated frame loop: run a portfolio of candidate frames, gate each, and
propose the next experiment. Audited against cases with known verdicts.

Automates execution, measurement and gating — not scientific judgment at the
accept boundary. Guardrails against Goodharting:

  - direction estimated on a train split, every metric held out;
  - acceptance requires held-out transfer AND content AND specificity AND a
    causal steering shift that beats a Gaussian-random null;
  - specificity is computed *within a frame group* (controls excluded) so the
    shared direction is estimated only from comparable frames;
  - a label-shuffled negative control must fail transfer, else the gate aborts;
  - every refusal carries its reason and a concrete next-step proposal.

Run:
    python llm/auto/frame_loop.py --out target/frame-loop
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "llm" / "tools"))
import frame_battery as fb

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = 14
T = {"transfer": 0.90, "content": 0.90, "cross": 0.60,
     "causal_sign": 0.90, "null_frac": 0.50, "delta": 0.5}


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def common_prefix(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[:i], a[i] if i < len(a) else None, b[i] if i < len(b) else None


def label_shuffle(ps, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for p, q in ps:
        out.append((q, p) if rng.random() < 0.5 else (p, q))
    return out


def build_portfolio():
    minimal = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    style = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style)
    return [
        {"name": "v2_sentiment", "pairs": minimal["sentiment"], "group": "v2", "expect": "accept"},
        {"name": "v2_formality", "pairs": minimal["formality"], "group": "v2", "expect": "refuse"},
        {"name": "v2_politeness", "pairs": minimal["politeness"], "group": "v2", "expect": "refuse"},
        {"name": "v2_label_shuffled", "pairs": label_shuffle(minimal["sentiment"]),
         "group": "none", "control": True, "expect": "refuse"},
        {"name": "v1_sentiment", "pairs": v1["sentiment"], "group": "v1", "expect": "refuse"},
        {"name": "v1_formality", "pairs": v1["formality"], "group": "v1", "expect": "refuse"},
        {"name": "v1_tense", "pairs": v1["tense"], "group": "v1", "expect": "refuse"},
        {"name": "v1_number", "pairs": v1["number"], "group": "v1", "expect": "refuse"},
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--train", type=float, default=0.75)
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--out", default=str(REPO / "target" / "frame-loop"))
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    conds = build_portfolio()

    # ---- embed every unique text once, mean over tokens [1:len-1] ----------
    texts = sorted({t for c in conds for p in c["pairs"] for t in p})
    idx = {t: i for i, t in enumerate(texts)}
    H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            chunk = texts[i:i + 16]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
            hs = model(**enc, output_hidden_states=True).hidden_states[LAYER].float()
            m = enc["attention_mask"].float()
            for r, row in enumerate(enc["attention_mask"]):
                n = int(row.sum())
                if n > 2:
                    m[r, 0] = 0.0
                    m[r, n - 1] = 0.0
            pooled = (hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
            H[i:i + len(chunk)] = pooled.cpu().numpy()

    def vec(t):
        return H[idx[t]]

    # ---- estimate directions + battery per condition ----------------------
    for c in conds:
        ps = c["pairs"]; n = len(ps)
        ntr = max(1, int(round(a.train * n)))
        tr, te = ps[:ntr], (ps[ntr:] or ps[:ntr])
        v = unit(np.mean([vec(p) - vec(q) for p, q in tr], axis=0))
        c["v"] = v
        c["transfer"] = float(np.mean([v @ (vec(p) - vec(q)) > 0 for p, q in te]))
        same, other = [], []
        for i, (p, q) in enumerate(te):
            a_ = vec(p) - (vec(p) @ v) * v
            b_ = vec(q) - (vec(q) @ v) * v
            same.append(cos(a_, b_))
            for j, (p2, q2) in enumerate(te):
                if i != j:
                    other.append(cos(a_, vec(q2) - (vec(q2) @ v) * v))
        c["content_same"] = float(np.mean(same))
        c["content_other"] = float(np.mean(other))
        c["test"] = te

    # ---- specificity within a group (controls excluded) -------------------
    for c in conds:
        refs = [g for g in conds if g is not c and g.get("group") == c.get("group")
                and not g.get("control") and c.get("group") not in (None, "none")]
        c["refs"] = [g["name"] for g in refs]
        if not refs:
            c["max_cross"] = None; c["residual_cross"] = None; c["cross_with"] = None
            continue
        D = np.stack([c["v"]] + [g["v"] for g in refs])
        _, _, Vt = np.linalg.svd(D)
        shared = unit(Vt[0])
        r = unit(c["v"] - (c["v"] @ shared) * shared)
        cross = {g["name"]: float(np.mean([c["v"] @ (vec(p) - vec(q)) > 0 for p, q in g["test"]])) for g in refs}
        res = {g["name"]: float(np.mean([r @ (vec(p) - vec(q)) > 0 for p, q in g["test"]])) for g in refs}
        c["max_cross"] = max(cross.values())
        c["cross_with"] = max(cross, key=cross.get)
        c["residual_cross"] = max(res.values())

    # ---- causal steering, Gaussian-random null ----------------------------
    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[LAYER].float()[0, -1].norm())

    def gap(prefix, ptok, ntok, v, alpha):
        ids = torch.tensor([prefix], device=a.device)
        handle = None
        if v is not None and alpha != 0.0:
            tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone()
                    d = (alpha * mean_norm) * tv
                    if h.ndim == 3:
                        h[:, -1, :] = h[:, -1, :] + d[None, :]
                    else:
                        h[-1, :] = h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)

            handle = model.model.layers[LAYER - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                lg = model(ids).logits[0, -1]
        finally:
            if handle is not None:
                handle.remove()
        return float(lg[ptok] - lg[ntok])

    def causal(v, prompts):
        if not prompts:
            return None, None
        base = [gap(pre, pt, qt, None, 0.0) for pre, pt, qt in prompts]
        shifts, ok = [], []
        for al in alphas:
            for (pre, pt, qt), g0 in zip(prompts, base):
                gp = gap(pre, pt, qt, v, +al) - g0
                gm = gap(pre, pt, qt, v, -al) - g0
                shifts.append((gp - gm) / 2)
                ok.append(gp > 0 and gm < 0)
        return float(np.mean(shifts)), float(np.mean(ok))

    rng = np.random.default_rng(11)
    for c in conds:
        prompts = []
        for p, q in c["test"]:
            pids, qids = tok(p)["input_ids"], tok(q)["input_ids"]
            pre, pt, qt = common_prefix(pids, qids)
            if pt is not None and qt is not None and pre:
                prompts.append((pre, pt, qt))
        c["causal_n"] = len(prompts)
        c["causal_shift"], c["causal_sign"] = causal(c["v"], prompts)
        nullv = unit(rng.standard_normal(c["v"].shape[0]))
        c["null_shift"], c["null_sign"] = causal(nullv, prompts)

    # ---- global sanity: label-shuffled control must fail transfer ---------
    ctrl = next(c for c in conds if c["name"] == "v2_label_shuffled")
    gate_discriminative = ctrl["transfer"] < 0.80

    # ---- decide + propose --------------------------------------------------
    def decide(c):
        reasons = []
        if c["transfer"] < T["transfer"]:
            reasons.append(f"transfer {c['transfer']:.2f} < {T['transfer']}")
        if c["content_same"] < T["content"]:
            reasons.append(f"content {c['content_same']:.2f} < {T['content']}")
        if c["residual_cross"] is not None and c["residual_cross"] > T["cross"] \
                and (c["max_cross"] or 0) > T["cross"]:
            reasons.append(f"not specific: cross {c['max_cross']:.2f}, residual {c['residual_cross']:.2f} > {T['cross']}")
        if c["causal_sign"] is None:
            reasons.append("causal untestable (no shared prefix)")
        else:
            if c["causal_sign"] < T["causal_sign"] or c["causal_shift"] <= 0:
                reasons.append(f"causal shift {c['causal_shift']:+.2f}, sign {c['causal_sign']:.2f} < {T['causal_sign']}")
            if abs(c["null_shift"]) > T["null_frac"] * max(c["causal_shift"], 1e-6):
                reasons.append(f"null shift {c['null_shift']:+.2f} too large vs real {c['causal_shift']:+.2f}")
        if not gate_discriminative:
            reasons.append("GATE NOT DISCRIMINATIVE: label-shuffled control still transfers")
        return ("accept" if not reasons else "refuse"), reasons

    def propose(c, reasons):
        j = " ".join(reasons); tips = []
        if "transfer" in j:
            tips.append("get more/cleaner pairs or a better estimator")
        if "content" in j:
            tips.append("keep content words fixed and vary only the marker (minimal-edit pairs)")
        if "not specific" in j:
            tips.append("vary the marker slot/lexicon so no fixed template dominates")
        if "causal" in j and "untestable" not in j:
            tips.append("make the factor predict a continuation, or move the injection site")
        if "untestable" in j:
            tips.append("redesign prompts so the factor is the next token (shared prefix)")
        if "null shift" in j:
            tips.append("the effect is not distinguishable from a random direction")
        return tips

    rows, correct = [], 0
    for c in conds:
        verdict, reasons = decide(c)
        agree = verdict == c["expect"]; correct += int(agree)
        rows.append({"name": c["name"], "expect": c["expect"], "verdict": verdict, "agree": agree,
                     "group": c.get("group"), "transfer": c["transfer"], "content": c["content_same"],
                     "max_cross": c["max_cross"], "residual_cross": c["residual_cross"],
                     "causal_n": c["causal_n"], "causal_shift": c["causal_shift"],
                     "causal_sign": c["causal_sign"], "null_shift": c["null_shift"],
                     "reasons": reasons, "next": propose(c, reasons) if verdict == "refuse" else []})

    spec_hash = hashlib.sha256(json.dumps({"layer": LAYER, "thresholds": T,
                                           "names": [c["name"] for c in conds]},
                                          sort_keys=True).encode()).hexdigest()[:16]
    result = {"model": MODEL, "layer": LAYER, "thresholds": T, "spec_hash": spec_hash,
              "gate_discriminative": gate_discriminative, "audit_agree": f"{correct}/{len(conds)}",
              "conditions": rows,
              "note": "automated execution+gating; acceptance anchored to held-out transfer, content, specificity, causal shift vs null"}
    (out / f"frame_loop_{spec_hash}.json").write_text(json.dumps(result, indent=2))

    def f(x, fmt="{:.2f}"):
        return "-" if x is None else fmt.format(x)

    print(f"spec {spec_hash}  audit {correct}/{len(conds)}  gate_discriminative={gate_discriminative}\n")
    print(f"{'condition':22s} {'expect':7s} {'verdict':7s} {'ok':3s} {'trans':>5s} {'cont':>5s} {'x':>5s} {'resx':>5s} {'shift':>6s} {'sign':>5s} {'null':>6s}")
    for r in rows:
        print(f"{r['name']:22s} {r['expect']:7s} {r['verdict']:7s} {str(r['agree'])[0]:3s} "
              f"{r['transfer']:.2f}  {r['content']:.2f}  {f(r['max_cross']):>5s} {f(r['residual_cross']):>5s} "
              f"{f(r['causal_shift'], '{:+.2f}'):>6s} {f(r['causal_sign']):>5s} {f(r['null_shift'], '{:+.2f}'):>6s}")
    print("\nrefusals and proposed next steps:")
    for r in rows:
        if r["verdict"] == "refuse":
            print(f"- {r['name']}: {'; '.join(r['reasons'])}")
            for t in r["next"]:
                print(f"    -> {t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
