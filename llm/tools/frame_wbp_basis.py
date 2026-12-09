#!/usr/bin/env python3
"""Basis search at one site (L19) — low-rank bilinear readout on the post-move state.

The two-axis grid found the composition residual *structured at L19* (AR2 ~0.5) but the product
of the two direction projections null. So hold the site and search the BASIS:

  features = [1, F, S]  +  {(h·e_a)(h·e_b)}  for the top-r PCA directions e of the post-move
             states, rank r selected on train.

Compared to a DECOY (same construction on a random orthonormal basis). Data-sufficiency guard:
n_train >= 5 * features, else `underpowered`. Gate: a real basis generalizes on held-out
(R^2 > 0.05) and beats the decoy.

    python llm/tools/frame_wbp_basis.py --model mistral-7b-v02 --layer 19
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
TOPICS = ["the budget", "the report", "the meeting", "the project", "the deadline",
          "the client call", "the new hire", "the product launch", "the travel plan",
          "the training session", "the holiday schedule", "the supplier contract",
          "the performance review", "the quarterly report", "the office move", "the team lunch",
          "the interview", "the marketing plan", "the sales target", "the roadmap",
          "the backlog", "the release", "the outage", "the migration", "the audit",
          "the invoice", "the contract", "the proposal", "the presentation", "the workshop",
          "the onboarding", "the handover", "the schedule", "the inventory", "the shipment",
          "the refund", "the complaint", "the survey", "the campaign", "the newsletter",
          "the website", "the app", "the server", "the database", "the dashboard",
          "the metrics", "the forecast", "the risk register", "the policy", "the template"]


def want_of(goal):
    return 1 if goal in ("formal", "positive", "up", "more") else -1


def ridge(X, y, lam):
    A = X.T @ X
    reg = lam * max(float(np.trace(A)) / A.shape[0], 1e-9)
    return np.linalg.solve(A + reg * np.eye(A.shape[0]), X.T @ y)


def r2(y, p):
    ss = float(((y - p) ** 2).sum()); tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss / tot if tot > 1e-12 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--layer", type=int, default=19)
    ap.add_argument("--position", default="last", choices=["last", "all", "content"])
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--ranks", default="1,2,3")
    ap.add_argument("--mlp", action="store_true", help="also fit a nonlinear (MLP) readout")
    ap.add_argument("--mlp-pca", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--ridge", type=float, default=1e-2)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "wbp-basis"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    w1, w2 = want_of(a.goal1), want_of(a.goal2)
    ranks = [int(x) for x in a.ranks.split(",")]
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    cfg_s = fsd.portfolio("sentiment", style)
    m_f, m_s = fsd.formality, fsd.polarity
    prompts = [f"Write a short message to a colleague about {t}:\nMessage:" for t in TOPICS]

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model)
    with torch.no_grad():
        probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def clean_hidden(texts):
        H = np.zeros((len(texts), model.config.hidden_size))
        with torch.no_grad():
            for i, t in enumerate(texts):
                enc = tok([t], return_tensors="pt", truncation=True, max_length=220).to(a.device)
                H[i] = model(**enc, output_hidden_states=True).hidden_states[L][0, -1].float().cpu().numpy()
        return H

    def direction(pairs):
        H = clean_hidden([t for p in pairs for t in p])
        return fsd.unit((H[0::2] - H[1::2]).mean(0))

    def content_index(ids):
        for j in range(len(ids) - 1, 0, -1):
            s = tok.decode(ids[j:j + 1]).strip()
            if s and s.replace("'", "").isalpha():
                return j
        return len(ids) - 1

    def post_hidden(texts, vecs, pos):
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

    def gen(prompt, vecs, seed, pos):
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

    v_f = direction(cfg_f["realizations"]["design_register"])
    v_s = direction(cfg_s["content_pairs"])
    H = post_hidden(prompts, [v_f, v_s], a.position)
    F, S = H @ v_f, H @ v_s
    T = []
    for i, p in enumerate(prompts):
        bt = gen(p, [], 10 + i, a.position); at = gen(p, [v_f, v_s], 100 + i, a.position)
        T.append(min((np.mean([m_f(t) for t in at]) - np.mean([m_f(t) for t in bt])) * w1,
                     (np.mean([m_s(t) for t in at]) - np.mean([m_s(t) for t in bt])) * w2))
    T = np.asarray(T, dtype=np.float64)

    n = len(prompts); ntr = max(3, int(round(a.train_frac * n)))
    tr, te = np.arange(ntr), np.arange(ntr, n)
    Hc = H - H.mean(0)
    U, sv, Vt = np.linalg.svd(Hc, full_matrices=False)
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((H.shape[1], max(ranks))))
    E_rand = Q.T

    def build(E, r):
        Z = Hc @ E[:r].T
        cols = [np.ones(n), F, S] + [Z[:, i] * Z[:, j] for i in range(r) for j in range(i, r)]
        return np.stack(cols, axis=1)

    def eval_basis(E, r):
        X = build(E, r)
        if ntr < 5 * X.shape[1]:
            return None, None
        w = ridge(X[tr], T[tr], a.ridge)
        return r2(T[tr], X[tr] @ w), r2(T[te], X[te] @ w)

    res = {"model": name, "layer": L, "n": n, "train": ntr, "ranks": ranks, "real": {}, "decoy": {}}
    for r in ranks:
        rtr, rte = eval_basis(Vt, r)
        dtr, dte = eval_basis(E_rand, r)
        res["real"][r] = {"train": rtr, "test": rte}
        res["decoy"][r] = {"train": dtr, "test": dte}
        print(f"   rank {r}: real train {rtr} test {rte} | decoy train {dtr} test {dte}", flush=True)

    ok = {r: v for r, v in res["real"].items() if v["test"] is not None}
    under = all(v["test"] is None for v in res["real"].values())
    if under:
        verdict = "underpowered"
        best = None
    else:
        best = max(ok, key=lambda r: ok[r]["train"])
        bt = res["real"][best]["test"]; bd = res["decoy"][best]["test"]
        beats = (bt is not None and bd is not None and bt > bd)
        verdict = "basis-found" if (bt is not None and bt > 0.05 and beats) else "no-basis"
    res["verdict"] = verdict
    res["best_rank"] = best
    print(f"\n   verdict: {verdict}  best rank {best}", flush=True)

    if a.mlp:
        rp = max(1, min(a.mlp_pca, ntr // 5))
        Zm = Hc @ Vt[:rp].T
        Xm = np.concatenate([F[:, None], S[:, None], Zm], axis=1)
        mu = Xm[tr].mean(0); sd = Xm[tr].std(0) + 1e-9
        Xs = (Xm - mu) / sd
        torch.manual_seed(0)

        def train_mlp(ytr, seed):
            torch.manual_seed(seed)
            net = torch.nn.Sequential(torch.nn.Linear(Xs.shape[1], 16), torch.nn.ReLU(),
                                      torch.nn.Linear(16, 1))
            opt = torch.optim.Adam(net.parameters(), lr=0.02, weight_decay=1e-2)
            xt = torch.tensor(Xs[tr], dtype=torch.float32)
            yt = torch.tensor(np.asarray(ytr, dtype=np.float32)[:, None])
            for _ in range(600):
                opt.zero_grad(); loss = ((net(xt) - yt) ** 2).mean(); loss.backward(); opt.step()
            return net

        def pred(net):
            with torch.no_grad():
                return net(torch.tensor(Xs, dtype=torch.float32)).numpy().ravel()

        net = train_mlp(T[tr], 0); p = pred(net)
        rtr, rte = r2(T[tr], p[tr]), r2(T[te], p[te])
        ysh = T[tr].copy(); np.random.default_rng(0).shuffle(ysh)
        pd = pred(train_mlp(ysh, 0)); rte_d = r2(T[te], pd[te])
        mlp_ok = (rte is not None and rte > 0.05 and (rte_d is None or rte > rte_d))
        res["mlp"] = {"d_in": int(Xs.shape[1]), "r2_train": rtr, "r2_test": rte,
                      "decoy_test": rte_d, "verdict": "mlp-basis" if mlp_ok else "no-mlp"}
        print(f"   mlp: d_in {Xs.shape[1]}  train {rtr}  test {rte}  decoy_test {rte_d}  "
              f"-> {res['mlp']['verdict']}", flush=True)

    (out / f"wbpbas_{a.model}_{a.goal1}_{a.goal2}_L{L}_{a.position}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"wbpbas_{a.model}_{a.goal1}_{a.goal2}_L{L}_{a.position}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
