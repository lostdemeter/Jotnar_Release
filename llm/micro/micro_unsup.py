#!/usr/bin/env python3
"""Unsupervised micro-LLM: does a factor need a predictive role to be a frame?

No cell label. The model is a causal LM over sentences

    <bos> <marker1> <marker2> the <noun> <verb> <cont> .

and the continuation word `<cont>` is the only thing the marker can influence.
Two objectives:

  predictive  cont cell = marker cell        (the factor predicts the output)
  null        cont cell = noun index % 4     (the factor is present but has no
                                              predictive role)

For each: run the battery on marker-based pairs (does the direction *separate*
the pairs?) and then steer the verb hidden state with the recovered marker
direction, decoding the continuation cell (does the direction *control* the
output?). The `null` case is the control for "transfer 1.00 but no causal role".

    python llm/micro/micro_unsup.py --objective predictive --regime factorized --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from micro_frame import (TinyGPT, VOCAB, W2I, marker_for, content_pool, NOUNS,
                         BOS, THE, DOT, unit, cos, battery)

# continuation words, distinct from the markers; 4 sets = 4 cells
CONT_WORDS = {
    0: ["splendidly", "admirably", "commendably", "superbly", "excellently", "stellarly"],
    1: ["coolly", "sweetly", "fondly", "awesomely", "nicely", "greatly"],
    2: ["dismally", "regrettably", "poorly", "grimly", "sadly", "badly"],
    3: ["lousily", "awfully", "terribly", "crappily", "mehly", "horribly"],
}
CONT_FLAT = [w for c in range(4) for w in CONT_WORDS[c]]
CONT_CELL = [c for c in range(4) for _ in CONT_WORDS[c]]

VOCAB2 = VOCAB + [w for w in CONT_FLAT if w not in W2I]
W2I2 = {w: i for i, w in enumerate(VOCAB2)}
CONT_IDS = torch.tensor([W2I2[w] for w in CONT_FLAT])
CONT_CELL_T = torch.tensor(CONT_CELL)
NOUN_CELL = {n: i % 4 for i, n in enumerate(NOUNS)}
READOUT = 5   # verb position predicts <cont> at index 6


def make_split(regime, objective, n_train, n_test, seed):
    rng = np.random.default_rng(seed)
    combos = content_pool(seed + 1)
    train_c = combos[:n_train]
    test_c = combos[n_train:n_train + n_test]

    def encode(cl):
        ids, marker_cells, cont_cells = [], [], []
        for noun, verb, prep, place in cl:
            for cell in range(4):
                m1, m2 = marker_for(regime, cell, rng)
                cont_cell = cell if objective == "predictive" else NOUN_CELL[noun]
                cont = str(rng.choice(CONT_WORDS[cont_cell]))
                seq = [BOS, m1, m2, THE, noun, verb, cont, DOT]
                ids.append([W2I2[w] for w in seq])
                marker_cells.append(cell)
                cont_cells.append(cont_cell)
        return (torch.tensor(ids), torch.tensor(marker_cells), torch.tensor(cont_cells))

    return encode(train_c), encode(test_c)


def train_lm(data, steps=1500, batch=256, lr=1e-3, device="cuda", seed=0, ctx=8):
    torch.manual_seed(seed)
    model = TinyGPT(len(VOCAB2), ctx=ctx).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    ids = data[0]
    n = len(ids)
    model.train()
    for _ in range(steps):
        sel = torch.randint(0, n, (batch,))
        xb = ids[sel].to(device)
        x, y = xb[:, :-1], xb[:, 1:]
        logits = model(x)
        logits = model.head(model.ln_f(logits))
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def hidden(model, data, device="cuda"):
    ids = data[0]
    hs = []
    for i in range(0, len(ids), 512):
        hs.append(model(ids[i:i + 512].to(device))[:, READOUT].cpu())
    return torch.cat(hs)


@torch.no_grad()
def decode_cont(model, H, v, alpha, device="cuda"):
    H = H.to(device)
    v = torch.tensor(v, dtype=H.dtype, device=device)
    proj = H @ v
    scale = proj.std().clamp(min=1e-6)
    logits = model.logits_from(H + alpha * scale * v[None])
    sub = logits[:, CONT_IDS.to(device)]
    return CONT_CELL_T.to(sub.device)[sub.argmax(dim=1)].cpu()


def causal_cont(model, H, cont_cells, bat, alphas=(0.5, 1.0, 2.0, 4.0, 8.0), seed=0):
    base = decode_cont(model, H, np.zeros(H.shape[1]), 0.0)
    correct = base == cont_cells
    rng = np.random.default_rng(seed)
    rand = rng.standard_normal(H.shape[1]); rand /= np.linalg.norm(rand)
    dirs = {"sent": bat["v_sent"], "form": bat["v_form"],
            "sum": unit(bat["v_sent"] + bat["v_form"]), "random": rand}
    cc = cont_cells.numpy()
    neg, pos = cc >= 2, cc < 2
    inf, form = (cc & 1) == 1, (cc & 1) == 0
    out = {"base_acc": float(correct.float().mean()), "sweep": {}}
    m = correct
    for alpha in alphas:
        row = {}
        for name, v in dirs.items():
            pred = decode_cont(model, H, v, alpha)
            pn = pred[m].numpy()
            cm = cc[m]
            nneg, npos = neg[m], pos[m]
            ninf, nform = inf[m], form[m]
            row[name] = {
                "neg_to_pos": float((pn[nneg] < 2).mean()) if nneg.any() else 0.0,
                "form_kept": float((pn[nneg] == (cm[nneg] ^ 2)).mean()) if nneg.any() else 0.0,
                "pos_stayed": float((pn[npos] < 2).mean()) if npos.any() else 0.0,
                "inf_to_formal": float(((pn[ninf] & 1) == 0).mean()) if ninf.any() else 0.0,
                "sent_kept": float((pn[ninf] == (cm[ninf] ^ 1)).mean()) if ninf.any() else 0.0,
                "formal_stayed": float(((pn[nform] & 1) == 0).mean()) if nform.any() else 0.0,
            }
        out["sweep"][str(alpha)] = row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--objective", choices=["predictive", "null"], default="predictive")
    ap.add_argument("--regime", choices=["factorized", "fused", "fixed"], default="factorized")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--train-content", type=int, default=1200)
    ap.add_argument("--test-content", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "micro-unsup"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    tr, te = make_split(a.regime, a.objective, a.train_content, a.test_content, a.seed)
    model = train_lm(tr, steps=a.steps, device=a.device, seed=a.seed)
    Htr = hidden(model, tr, a.device)
    Hte = hidden(model, te, a.device)
    mtr, cte = tr[1], te[2]
    mte = te[1]

    bat = battery(Htr, mtr, Hte, mte, a.train_content)
    caus = causal_cont(model, Hte, cte, bat, seed=a.seed)
    res = {
        "objective": a.objective, "regime": a.regime, "seed": a.seed,
        "battery": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in bat.items()},
        "causal": caus,
    }
    (out / f"unsup_{a.objective}_{a.regime}_s{a.seed}.json").write_text(json.dumps(res, indent=2))

    b = bat
    print(f"== {a.objective} / {a.regime} (seed {a.seed}) ==")
    print(f"cont base acc       {caus['base_acc']:.3f}")
    print(f"transfer sent/form  {b['transfer_sent']:.2f} / {b['transfer_form']:.2f}")
    print(f"battery cross s_on_f {b['cross_sent_on_form']:.2f}  f_on_s {b['cross_form_on_sent']:.2f}")
    r = caus["sweep"]["1.0"]
    print(f"+v_sent  neg->pos {r['sent']['neg_to_pos']:.2f}  form_kept {r['sent']['form_kept']:.2f}")
    print(f"+v_form  inf->form {r['form']['inf_to_formal']:.2f}  sent_kept {r['form']['sent_kept']:.2f}")
    print(f"random   neg->pos {r['random']['neg_to_pos']:.2f}")
    print("alpha sweep (sent: neg->pos/form_kept, random: neg->pos):")
    for alpha, row in caus["sweep"].items():
        print(f"  a={alpha:>4s}  {row['sent']['neg_to_pos']:.2f}/{row['sent']['form_kept']:.2f}"
              f"   rand {row['random']['neg_to_pos']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
