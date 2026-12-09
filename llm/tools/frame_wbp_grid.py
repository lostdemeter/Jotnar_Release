#!/usr/bin/env python3
"""Two-axis WBP grid: site (layer) x basis (linear vs product interaction).

For each layer L:
  - estimate v_f, v_s at L; read the POST-MOVE hidden state (forward_pre_hook on layers[L],
    because output_hidden_states is captured before the hook);
  - measure the conjunction outcome of the additive move (baseline vs additive generation);
  - fit  P = a*F + b*S        (linear)
     and  P = a*F + b*S + c*F*S (interaction)
    on train, report held-out R^2 and c(L);
  - AR(2) of the interaction residual.

If some layer has a generalizable interaction (held-out R^2 up, |c|>0) -> a NAVIGABLE CELL.
If c(L) varies with L but no layer generalizes -> "pieces of an equation" without a term.
If nothing generalizes anywhere -> no-signal across sites.

    python llm/tools/frame_wbp_grid.py --model mistral-7b-v02 --layers 0.4,0.5,0.6,0.7
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]
EXTRA_TOPICS = ["the quarterly report", "the new project", "a meeting time", "the office move",
                "a deadline", "the team lunch", "the budget", "the interview",
                "the new hire", "the client call", "the product launch", "the travel plan"]


def want_of(goal):
    return 1 if goal in ("formal", "positive", "up", "more") else -1


def ridge(X, y, lam):
    A = X.T @ X
    reg = lam * max(float(np.trace(A)) / A.shape[0], 1e-9)
    return np.linalg.solve(A + reg * np.eye(A.shape[0]), X.T @ y)


def r2(y, p):
    ss = float(((y - p) ** 2).sum()); tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss / tot if tot > 1e-12 else None


def ar2(seq):
    x = np.asarray(seq, float); n = len(x)
    if n < 7:
        return None
    y = x[2:]; X = np.stack([np.ones(len(y)), x[1:n - 1], x[0:n - 2]], axis=1)
    b, *_ = np.linalg.lstsq(X, y, rcond=None); p = X @ b
    ss = float(((y - p) ** 2).sum()); tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss / tot if tot > 1e-12 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--layers", default="0.4,0.5,0.6,0.7")
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--position", default="last", choices=["last", "all", "content"])
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "wbp-grid"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    w1, w2 = want_of(a.goal1), want_of(a.goal2)
    fracs = [float(x) for x in a.layers.split(",")]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    cfg_s = fsd.portfolio("sentiment", style)
    m_f, m_s = fsd.formality, fsd.polarity
    prompts = [f"Write a short message to a colleague about {t}:\nMessage:" for t in EXTRA_TOPICS]

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model); nl = len(Ls)

    def clean_hidden(texts, L):
        H = np.zeros((len(texts), model.config.hidden_size))
        with torch.no_grad():
            for i, t in enumerate(texts):
                enc = tok([t], return_tensors="pt", truncation=True, max_length=220).to(a.device)
                H[i] = model(**enc, output_hidden_states=True).hidden_states[L][0, -1].float().cpu().numpy()
        return H

    def direction(pairs, L):
        H = clean_hidden([t for p in pairs for t in p], L)
        return fsd.unit((H[0::2] - H[1::2]).mean(0))

    def content_index(ids):
        for j in range(len(ids) - 1, 0, -1):
            s = tok.decode(ids[j:j + 1]).strip()
            if s and s.replace("'", "").isalpha():
                return j
        return len(ids) - 1

    def post_hidden(texts, vecs, L, mean_norm, pos):
        H = np.zeros((len(texts), model.config.hidden_size))
        for i, t in enumerate(texts):
            enc = tok([t], return_tensors="pt", truncation=True, max_length=220).to(a.device)
            idx = content_index(enc["input_ids"][0].tolist()) if pos == "content" else None
            handles = []
            for vec in vecs:
                tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

                def make(tv):
                    def hook(module, inp, output):
                        def add(h):
                            h = h.clone(); d = (0.5 * mean_norm) * tv
                            if pos == "all":
                                h = h + d[None, None, :]
                            elif pos == "content" and idx is not None:
                                h[:, idx, :] = h[:, idx, :] + d[None, :]
                            else:
                                h[:, -1, :] = h[:, -1, :] + d[None, :]
                            return h
                        return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
                    return hook
                handles.append(Ls[L - 1].register_forward_hook(make(tv)))
            cap = {}
            hpre = Ls[L].register_forward_pre_hook(lambda m, inp: cap.update(h=inp[0][:, -1, :].float().cpu().numpy()))
            try:
                with torch.no_grad():
                    model(**enc)
            finally:
                for h in handles:
                    h.remove()
                hpre.remove()
            H[i] = cap["h"][0]
        return H

    def gen(prompt, vecs, L, mean_norm, seed, pos):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        idx = content_index(ids[0].tolist()) if pos == "content" else None
        handles = []
        for vec in vecs:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def make(tv):
                def hook(module, inp, output):
                    def add(h):
                        h = h.clone(); d = (0.5 * mean_norm) * tv
                        if h.ndim == 3:
                            if pos == "all" and h.shape[1] > 1:
                                h = h + d[None, None, :]
                            elif pos == "content" and h.shape[1] > 1 and idx is not None:
                                h[:, idx, :] = h[:, idx, :] + d[None, :]
                            else:
                                h[:, -1, :] = h[:, -1, :] + d[None, :]
                        else:
                            h[-1, :] = h[-1, :] + d
                        return h
                    return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
                return hook
            handles.append(Ls[L - 1].register_forward_hook(make(tv)))
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                   temperature=a.temperature, num_return_sequences=a.samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            for h in handles:
                h.remove()
        return [tok.decode(o[j, ids.shape[1]:], skip_special_tokens=True).strip() for j in range(o.shape[0])]

    idx = np.arange(len(prompts)); ntr = max(2, int(round(a.train_frac * len(prompts))))
    tr, te = idx[:ntr], idx[ntr:]
    res = {"model": name, "goal1": a.goal1, "goal2": a.goal2, "layers": {}, "n": len(prompts), "position": a.position}
    print(f"== WBP grid {name}: {len(prompts)} prompts, layers {fracs}", flush=True)
    for frac in fracs:
        L = max(1, min(nl - 1, int(round(frac * nl))))
        with torch.no_grad():
            probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
            mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())
        v_f = direction(cfg_f["realizations"]["design_register"], L)
        v_s = direction(cfg_s["content_pairs"], L)
        Hp = post_hidden(prompts, [v_f, v_s], L, mean_norm, a.position)
        Fd, Sd = Hp @ v_f, Hp @ v_s
        Fm, Sm = [], []
        for i, p in enumerate(prompts):
            bt = gen(p, [], L, mean_norm, 10 + i, a.position)
            at = gen(p, [v_f, v_s], L, mean_norm, 100 + i, a.position)
            Fm.append(float(np.mean([m_f(t) for t in at])) - float(np.mean([m_f(t) for t in bt])))
            Sm.append(float(np.mean([m_s(t) for t in at])) - float(np.mean([m_s(t) for t in bt])))
        y = np.array([min(Fm[i] * w1, Sm[i] * w2) for i in range(len(prompts))])

        def fit(names):
            X = np.stack([np.ones(len(y))] + [np.asarray({"F": Fd, "S": Sd, "FS": Fd * Sd}[n]) for n in names], axis=1)
            w = ridge(X[tr], y[tr], a.ridge)
            return r2(y[tr], X[tr] @ w), r2(y[te], X[te] @ w), w

        ltr, lte, _ = fit(["F", "S"])
        itr, ite, wi = fit(["F", "S", "FS"])
        X = np.stack([np.ones(len(y)), Fd, Sd, Fd * Sd], axis=1)
        resid = y - X @ ridge(X[tr], y[tr], a.ridge)
        cell = {"L": L, "mean_norm": mean_norm, "r2_linear": {"train": ltr, "test": lte},
                "r2_interaction": {"train": itr, "test": ite}, "c": float(wi[-1]),
                "ar2": ar2(resid),
                "generalizes": bool(ite is not None and ite > 0.05 and lte is not None
                                    and ite - lte > 0.05 and abs(wi[-1]) > 1e-3)}
        res["layers"][str(L)] = cell
        def fnum(x):
            return f"{x:+.3f}" if isinstance(x, (int, float)) else "None"
        print(f"   L{L:<3} lin {fnum(lte)}  int {fnum(ite)}  c {wi[-1]:+.3f}  ar2 {fnum(cell['ar2'])}  "
              f"{'GEN' if cell['generalizes'] else '---'}", flush=True)

    gen_layers = [k for k, v in res["layers"].items() if v["generalizes"]]
    res["verdict"] = "navigable-cell" if gen_layers else "no-signal-across-sites"
    print(f"\n   verdict: {res['verdict']}  (generalizing layers: {gen_layers})", flush=True)
    suf = out / f"wbpgrid_{a.model}_{a.goal1}_{a.goal2}_{a.position}.json"
    suf.write_text(json.dumps(res, indent=2))
    if a.position == "last":   # backward-compatible canonical name for the default view
        (out / f"wbpgrid_{a.model}_{a.goal1}_{a.goal2}.json").write_text(json.dumps(res, indent=2))
    print("wrote", suf, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
