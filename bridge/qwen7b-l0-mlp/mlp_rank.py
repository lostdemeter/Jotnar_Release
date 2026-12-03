#!/usr/bin/env python3
"""Intrinsic rank of the 18944-dim MLP intermediate (input to down_proj)."""
import json

import numpy as np
import torch

OUT = "/tmp/opencode/mlp_act"
nl = 28
dev = "cuda" if torch.cuda.is_available() else "cpu"


def spectrum(X, quotient=False):
    Xt = torch.tensor(X, device=dev, dtype=torch.float32)
    Xt = Xt - Xt.mean(0, keepdim=True)
    G = Xt @ Xt.T
    if quotient:
        _l, v = torch.linalg.eigh(G)
        u = Xt.T @ v[:, -1]
        u = u / (u.norm() + 1e-30)
        Xt = Xt - (Xt @ u)[:, None] * u[None, :]
        G = Xt @ Xt.T
    return torch.linalg.eigvalsh(G).flip(0).clamp_min(0).cpu().numpy()


def erank(lam):
    return float(lam.sum() ** 2 / (lam ** 2).sum())


def ec(lam, f):
    return int(np.searchsorted(np.cumsum(lam) / lam.sum(), f) + 1)


def frac(lam, k):
    return float(lam[:k].sum() / lam.sum())


rows = []
for l in range(nl):
    X = np.load(f"{OUT}/l{l}.npy").astype(np.float32)
    lam = spectrum(X)
    lamq = spectrum(X, quotient=True)
    r = dict(layer=l, pr=erank(lam), r50=ec(lam, .5), r90=ec(lam, .9),
             r95=ec(lam, .95), r99=ec(lam, .99), top1=frac(lam, 1),
             t256=frac(lam, 256), t512=frac(lam, 512), t1024=frac(lam, 1024),
             t2048=frac(lam, 2048), t4096=frac(lam, 4096),
             prq=erank(lamq), r90q=ec(lamq, .9), t1024q=frac(lamq, 1024),
             t2048q=frac(lamq, 2048))
    rows.append(r)
    print(f"l{l:>2} PR={r['pr']:>6.1f} r50={r['r50']:>5d} r90={r['r90']:>5d} "
          f"r95={r['r95']:>5d} r99={r['r99']:>5d} top1={r['top1']:.3f} "
          f"t512={r['t512']:.3f} t1024={r['t1024']:.3f} t2048={r['t2048']:.3f} "
          f"PRq={r['prq']:>6.1f} r90q={r['r90q']:>5d}", flush=True)

json.dump(rows, open(f"{OUT}/profile.json", "w"), indent=1)
print("\nsummary:")
for name, lo, hi in (("ball 0-25", 0, 26), ("early 0-8", 0, 9),
                     ("mid 9-19", 9, 20), ("late 20-25", 20, 26),
                     ("funnel 26-27", 26, 28)):
    s = rows[lo:hi]
    def m(k): return float(np.mean([x[k] for x in s]))
    print(f"{name:>12}: PR={m('pr'):6.1f} r90={m('r90'):6.0f} r95={m('r95'):6.0f} "
          f"t1024={m('t1024'):.3f} t2048={m('t2048'):.3f} PRq={m('prq'):6.1f} r90q={m('r90q'):6.0f}")
