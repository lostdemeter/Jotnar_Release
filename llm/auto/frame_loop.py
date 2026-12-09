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


# marker pools for --apply: materialise the "vary the marker / keep content
# fixed" proposals
SENT_MARKERS = [("delighted", "devastated")]  # placeholder replaced below
SENT_MARKERS = [("delighted", "devastated"), ("thrilled", "furious"),
                ("pleased", "upset"), ("glad", "sad"), ("happy", "miserable"),
                ("content", "disappointed"), ("elated", "dismayed"),
                ("satisfied", "annoyed")]
FORMAL_TAIL = ["I am writing to inform you.", "Please be advised.",
               "Kindly note this.", "We wish to notify you."]
INFORMAL_TAIL = ["Just so you know.", "Quick heads up.", "Hey, heads up.", "So, yeah."]
POLITE_TAIL = ["If you wouldn't mind.", "I would appreciate it.",
               "Please allow me.", "May I suggest."]
RUDE_TAIL = ["Listen.", "Just deal with it.", "You need to know.", "Obviously."]
# politeness variants: same content clause, different marker realisations
POLITE_PL = ["Please, may I add a note.", "Please, if I may.",
             "Please, allow me a word.", "Please, kindly note."]
RUDE_PL = ["Listen, add a note.", "Listen, if I must.",
           "Listen, allow me a word.", "Listen, note it."]
POLITE_MODAL = ["Could you kindly note it.", "Could you please note it.",
                "Could you note it when able.", "Could you kindly review it."]
RUDE_MODAL = ["You must note it.", "You will note it.",
              "You note it now.", "You must review it."]


def gen_candidates(kind: str):
    """Return a dict of candidate designs for a frame (multi-candidate --apply)."""
    if kind == "sentiment":
        out = []
        for i, b in enumerate(fb.BASES):
            p, n = SENT_MARKERS[i % len(SENT_MARKERS)]
            out.append((f"I am {p} that {b}.", f"I am {n} that {b}."))
        return {"diversified": out}
    if kind == "formality":
        out = []
        for i, b in enumerate(fb.BASES):
            out.append((f"{b}. {FORMAL_TAIL[i % len(FORMAL_TAIL)]}",
                        f"{b}. {INFORMAL_TAIL[i % len(INFORMAL_TAIL)]}"))
        return {"framing": out}
    def build(polite, rude):
        return [(f"{b}. {polite[i % len(polite)]}", f"{b}. {rude[i % len(rude)]}")
                for i, b in enumerate(fb.BASES)]
    return {"tail": build(POLITE_TAIL, RUDE_TAIL),
            "please_listen": build(POLITE_PL, RUDE_PL),
            "modal": build(POLITE_MODAL, RUDE_MODAL)}


def build_portfolio(applied: str | None = None, multi: bool = False):
    minimal = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    style = json.loads((REPO / "demos/geometric-downcast/style/texts.json").read_text())
    v1 = fb.sentence_pairs(style)

    if applied:
        refs = [r for r in ("v2_sentiment", "v2_formality", "v2_politeness")
                if r != f"v2_{applied}"]
        cands = gen_candidates(applied)
        if not multi:
            cands = {next(iter(cands)): next(iter(cands.values()))}
        applied_conds = [{"name": f"applied_{applied}_{suffix}", "pairs": pairs,
                          "refs": refs, "expect": "?"} for suffix, pairs in cands.items()]
        return [
            {"name": "v2_sentiment", "pairs": minimal["sentiment"],
             "refs": ["v2_formality", "v2_politeness"], "expect": "accept"},
            {"name": "v2_formality", "pairs": minimal["formality"],
             "refs": ["v2_sentiment", "v2_politeness"], "expect": "refuse"},
            {"name": "v2_politeness", "pairs": minimal["politeness"],
             "refs": ["v2_sentiment", "v2_formality"], "expect": "refuse"},
            *applied_conds,
            {"name": "label_shuffle", "pairs": label_shuffle(minimal["sentiment"]),
             "refs": [], "control": True, "expect": "refuse"},
        ]

    return [
        {"name": "v2_sentiment", "pairs": minimal["sentiment"],
         "refs": ["v2_formality", "v2_politeness"], "expect": "accept"},
        {"name": "v2_formality", "pairs": minimal["formality"],
         "refs": ["v2_sentiment", "v2_politeness"], "expect": "refuse"},
        {"name": "v2_politeness", "pairs": minimal["politeness"],
         "refs": ["v2_sentiment", "v2_formality"], "expect": "refuse"},
        {"name": "v2_label_shuffled", "pairs": label_shuffle(minimal["sentiment"]),
         "refs": [], "control": True, "expect": "refuse"},
        {"name": "v1_sentiment", "pairs": v1["sentiment"],
         "refs": ["v1_formality", "v1_tense", "v1_number"], "expect": "refuse"},
        {"name": "v1_formality", "pairs": v1["formality"],
         "refs": ["v1_sentiment", "v1_tense", "v1_number"], "expect": "refuse"},
        {"name": "v1_tense", "pairs": v1["tense"],
         "refs": ["v1_sentiment", "v1_formality", "v1_number"], "expect": "refuse"},
        {"name": "v1_number", "pairs": v1["number"],
         "refs": ["v1_sentiment", "v1_formality", "v1_tense"], "expect": "refuse"},
    ]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--train", type=float, default=0.75)
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--out", default=str(REPO / "target" / "frame-loop"))
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=LAYER)
    ap.add_argument("--pool", choices=["mean", "last"], default="mean",
                    help="pooling for the battery (content/specificity)")
    ap.add_argument("--dir-pool", choices=["mean", "last"], default=None,
                    help="pooling for the direction (defaults to --pool); use last for the readout site")
    ap.add_argument("--apply", choices=["sentiment", "formality", "politeness"], default=None,
                    help="materialise the proposal for a refused frame and re-run with controls")
    ap.add_argument("--multi", action="store_true", help="run all candidate designs for --apply")
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model_name, L = a.model, a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(a.device).eval()

    def get_layers(m):
        for path in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
            obj, ok = m, True
            for part in path.split("."):
                if hasattr(obj, part):
                    obj = getattr(obj, part)
                else:
                    ok = False
                    break
            if ok and isinstance(obj, torch.nn.ModuleList):
                return obj
        raise SystemExit(f"could not find a decoder layer list in {type(m).__name__}")

    layers = get_layers(model)
    conds = build_portfolio(a.apply, a.multi)

    # ---- embed every unique text once at two poolings ---------------------
    texts = sorted({t for c in conds for p in c["pairs"] for t in p})
    idx = {t: i for i, t in enumerate(texts)}

    def build_H(pool_mode):
        Hm = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                m = enc["attention_mask"].float()
                if pool_mode == "last":
                    idxrow = enc["attention_mask"].sum(1).long() - 1
                    pooled = hs[torch.arange(len(chunk)), idxrow]
                else:
                    for r, row in enumerate(enc["attention_mask"]):
                        n = int(row.sum())
                        if n > 2:
                            m[r, 0] = 0.0
                            m[r, n - 1] = 0.0
                    pooled = (hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
                Hm[i:i + len(chunk)] = pooled.cpu().numpy()
        return Hm

    H = build_H(a.pool)
    dir_pool = a.dir_pool or a.pool
    H_dir = H if dir_pool == a.pool else build_H(dir_pool)

    def vec(t):
        return H[idx[t]]

    def vec_dir(t):
        return H_dir[idx[t]]

    # ---- estimate directions + battery per condition ----------------------
    for c in conds:
        ps = c["pairs"]; n = len(ps)
        ntr = max(1, int(round(a.train * n)))
        tr, te = ps[:ntr], (ps[ntr:] or ps[:ntr])
        v = unit(np.mean([vec_dir(p) - vec_dir(q) for p, q in tr], axis=0))
        v_batt = unit(np.mean([vec(p) - vec(q) for p, q in tr], axis=0))
        c["v"] = v
        c["v_batt"] = v_batt
        c["transfer"] = float(np.mean([v_batt @ (vec(p) - vec(q)) > 0 for p, q in te]))
        same, other = [], []
        for i, (p, q) in enumerate(te):
            a_ = vec(p) - (vec(p) @ v_batt) * v_batt
            b_ = vec(q) - (vec(q) @ v_batt) * v_batt
            same.append(cos(a_, b_))
            for j, (p2, q2) in enumerate(te):
                if i != j:
                    other.append(cos(a_, vec(q2) - (vec(q2) @ v_batt) * v_batt))
        c["content_same"] = float(np.mean(same))
        c["content_other"] = float(np.mean(other))
        c["test"] = te

    # ---- specificity against the declared reference frames ----------------
    by_name = {c["name"]: c for c in conds}
    for c in conds:
        ref_names = [n for n in c.get("refs", []) if n in by_name]
        refs = [by_name[n] for n in ref_names]
        c["ref_names"] = ref_names
        if not refs:
            c["max_cross"] = None; c["residual_cross"] = None; c["cross_with"] = None
            continue
        D = np.stack([c["v_batt"]] + [g["v_batt"] for g in refs])
        _, _, Vt = np.linalg.svd(D)
        shared = unit(Vt[0])
        r = unit(c["v_batt"] - (c["v_batt"] @ shared) * shared)
        cross = {g["name"]: float(np.mean([c["v_batt"] @ (vec(p) - vec(q)) > 0 for p, q in g["test"]])) for g in refs}
        res = {g["name"]: float(np.mean([r @ (vec(p) - vec(q)) > 0 for p, q in g["test"]])) for g in refs}
        c["max_cross"] = max(cross.values())
        c["cross_with"] = max(cross, key=cross.get)
        c["residual_cross"] = max(res.values())

    # ---- causal steering, Gaussian-random null ----------------------------
    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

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

            handle = layers[L - 1].register_forward_hook(hook)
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
    ctrl = next(c for c in conds if c.get("control"))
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

    rows, correct, scored = [], 0, 0
    for c in conds:
        verdict, reasons = decide(c)
        agree = None if c["expect"] == "?" else (verdict == c["expect"])
        if c["expect"] != "?":
            scored += 1; correct += int(agree)
        rows.append({"name": c["name"], "expect": c["expect"], "verdict": verdict, "agree": agree,
                     "refs": c.get("ref_names"), "transfer": c["transfer"], "content": c["content_same"],
                     "max_cross": c["max_cross"], "residual_cross": c["residual_cross"],
                     "causal_n": c["causal_n"], "causal_shift": c["causal_shift"],
                     "causal_sign": c["causal_sign"], "null_shift": c["null_shift"],
                     "reasons": reasons, "next": propose(c, reasons) if verdict == "refuse" else []})

    spec_hash = hashlib.sha256(json.dumps({"model": model_name, "layer": L,
                                           "pool": a.pool, "dir_pool": dir_pool,
                                           "train": a.train, "thresholds": T,
                                           "names": [c["name"] for c in conds]},
                                          sort_keys=True).encode()).hexdigest()[:16]
    result = {"model": model_name, "layer": L, "pool": a.pool, "dir_pool": dir_pool,
              "train": a.train, "thresholds": T, "spec_hash": spec_hash,
              "gate_discriminative": gate_discriminative, "audit_agree": f"{correct}/{scored}",
              "conditions": rows,
              "note": "automated execution+gating; acceptance anchored to held-out transfer, content, specificity, causal shift vs null"}
    (out / f"frame_loop_{spec_hash}.json").write_text(json.dumps(result, indent=2))

    def f(x, fmt="{:.2f}"):
        return "-" if x is None else fmt.format(x)

    print(f"spec {spec_hash}  audit {correct}/{scored}  gate_discriminative={gate_discriminative}\n")
    print(f"{'condition':22s} {'expect':7s} {'verdict':7s} {'ok':3s} {'trans':>5s} {'cont':>5s} {'x':>5s} {'resx':>5s} {'shift':>6s} {'sign':>5s} {'null':>6s}")
    for r in rows:
        ok = "-" if r["agree"] is None else ("T" if r["agree"] else "F")
        print(f"{r['name']:22s} {r['expect']:7s} {r['verdict']:7s} {ok:3s} "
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
