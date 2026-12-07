#!/usr/bin/env python3
"""Shape atlas: per-layer intrinsic dimension, section/gauge, concept discriminant.

Reads the captured hidden states (exploratory acceptance lane) and emits a
per-layer yarn-ball profile.  No contract change; no certificate.

The residual stream carries a very large common strand (the attention sink /
massive activation).  We therefore report both the raw spectrum and the
spectrum after quotienting the top common strand: the raw rank is the stream,
the quotient rank is the idea.
"""
import json
import sys
import numpy as np
import torch

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/opencode/shape_atlas_fp16"
H = np.load(f"{OUT}/H.npy", mmap_mode="r")      # (28, N, d)
X0 = np.load(f"{OUT}/X0.npy")                    # (N, d)
meta = json.load(open(f"{OUT}/meta.json"))
N, d = X0.shape
nl = H.shape[0]
pos = np.array([m["pos"] for m in meta])
pair = np.array([m["pair_id"] for m in meta])
side = np.array([m["side"] for m in meta])
diff = np.array([m["diff_pos"] for m in meta])
source = np.array([m["source"] for m in meta])
idx = np.where(pos != 0)[0]                      # drop the attention sink row
dev = "cuda" if torch.cuda.is_available() else "cpu"

def spectrum(X, quotient=False):
    Xt = torch.tensor(X, device=dev, dtype=torch.float32)
    Xt = Xt - Xt.mean(0, keepdim=True)
    G = Xt @ Xt.T
    if quotient:
        _lam, vecs = torch.linalg.eigh(G)
        v = vecs[:, -1]
        u = Xt.T @ v
        u = u / (u.norm() + 1e-30)
        Xt = Xt - (Xt @ u)[:, None] * u[None, :]
        G = Xt @ Xt.T
    return torch.linalg.eigvalsh(G).flip(0).clamp_min(0).cpu().numpy()

def erank(lam):
    return float(lam.sum() ** 2 / (lam ** 2).sum())

def ecount(lam, frac):
    c = np.cumsum(lam) / lam.sum()
    return int(np.searchsorted(c, frac) + 1)

rows = []
for l in range(nl):
    Xh = np.asarray(H[l][idx], dtype=np.float32)
    lam = spectrum(Xh)
    lam_q = spectrum(Xh, quotient=True)
    inp = X0 if l == 0 else np.asarray(H[l - 1])
    E = np.asarray(H[l], dtype=np.float32) - np.asarray(inp, dtype=np.float32)
    Ei = E[idx]
    lam_e = spectrum(Ei)
    lam_e_q = spectrum(Ei, quotient=True)
    # section/gauge split
    U = np.asarray(inp[idx], dtype=np.float64)
    un = np.linalg.norm(U, axis=1)
    En = np.linalg.norm(Ei, axis=1)
    cos = np.einsum("ij,ij->i", Ei, U) / (En * un + 1e-12)
    orth = np.sqrt(np.clip(1.0 - cos ** 2, 0.0, 1.0))

    def pair_disc(which, section=False):
        vals = []
        for pid in np.unique(pair[pair >= 0]):
            for p in (diff, diff + 1):
                a = np.where((pair == pid) & (side == 0) & (pos == p))[0]
                b = np.where((pair == pid) & (side == 1) & (pos == p))[0]
                if len(a) == 0 or len(b) == 0:
                    continue
                a, b = a[0], b[0]
                if which == "edit":
                    va, vb = E[a].astype(np.float64), E[b].astype(np.float64)
                else:
                    va, vb = np.asarray(H[l][a], np.float64), np.asarray(H[l][b], np.float64)
                if section:
                    ua = np.asarray(inp[a], np.float64); ub = np.asarray(inp[b], np.float64)
                    va = va - (va @ ua) / (ua @ ua) * ua
                    vb = vb - (vb @ ub) / (ub @ ub) * ub
                A, B, C = va @ va, va @ vb, vb @ vb
                if A > 0 and C > 0:
                    vals.append(1.0 - (B * B) / (A * C))
        return float(np.mean(vals)) if vals else float("nan")

    rows.append(dict(
        layer=l,
        pr_hidden=erank(lam), e90=ecount(lam, .90), e95=ecount(lam, .95),
        e99=ecount(lam, .99), top1=float(lam[:1].sum() / lam.sum()),
        pr_hidden_q=erank(lam_q), e90_q=ecount(lam_q, .90), e99_q=ecount(lam_q, .99),
        h10=float(lam_q[:10].sum() / lam_q.sum()),
        h50=float(lam_q[:50].sum() / lam_q.sum()),
        h100=float(lam_q[:100].sum() / lam_q.sum()),
        h200=float(lam_q[:200].sum() / lam_q.sum()),
        h500=float(lam_q[:500].sum() / lam_q.sum()),
        pr_edit=erank(lam_e), e90_e=ecount(lam_e, .90), e99_e=ecount(lam_e, .99),
        top1_e=float(lam_e[:1].sum() / lam_e.sum()),
        pr_edit_q=erank(lam_e_q), e90_e_q=ecount(lam_e_q, .90),
        e10=float(lam_e_q[:10].sum() / lam_e_q.sum()),
        e50=float(lam_e_q[:50].sum() / lam_e_q.sum()),
        e100=float(lam_e_q[:100].sum() / lam_e_q.sum()),
        e200=float(lam_e_q[:200].sum() / lam_e_q.sum()),
        e500=float(lam_e_q[:500].sum() / lam_e_q.sum()),
        orth=float(orth.mean()),
        d_edit=pair_disc("edit"), d_edit_sec=pair_disc("edit", section=True),
        d_hidden=pair_disc("hidden"),
    ))
    if l % 4 == 0:
        print(f"layer {l} done", flush=True)

json.dump(rows, open(f"{OUT}/profile.json", "w"), indent=1)

hdr = (f"{'l':>2} {'PRhq':>5} {'h10':>5} {'h50':>5} {'h100':>5} {'h200':>5} {'h500':>5} {'e99q':>5} "
       f"{'PReq':>5} {'e10':>5} {'e50':>5} {'e100':>5} {'e200':>5} {'e500':>5} "
       f"{'orth':>5} {'D_ed':>6} {'D_sec':>6} {'D_h':>6}")
print(hdr); print("-" * len(hdr))
for r in rows:
    print(f"{r['layer']:>2} {r['pr_hidden_q']:>5.1f} {r['h10']:>5.3f} {r['h50']:>5.3f} "
          f"{r['h100']:>5.3f} {r['h200']:>5.3f} {r['h500']:>5.3f} {r['e99_q']:>5d} "
          f"{r['pr_edit_q']:>5.1f} {r['e10']:>5.3f} {r['e50']:>5.3f} {r['e100']:>5.3f} "
          f"{r['e200']:>5.3f} {r['e500']:>5.3f} {r['orth']:>5.3f} "
          f"{r['d_edit']:>6.4f} {r['d_edit_sec']:>6.4f} {r['d_hidden']:>6.4f}")

print()
for name, lo, hi in (("early 0-8", 0, 9), ("mid 9-19", 9, 20),
                     ("late 20-26", 20, 27), ("funnel 27", 27, 28)):
    sub = rows[lo:hi]
    def m(k): return np.nanmean([r[k] for r in sub])
    print(f"{name:>10}: PRh={m('pr_hidden'):.1f} t1h={m('top1'):.3f} PRhq={m('pr_hidden_q'):.1f} "
          f"PRe={m('pr_edit'):.1f} e90e={m('e90_e'):.0f} t1e={m('top1_e'):.3f} "
          f"PReq={m('pr_edit_q'):.1f} orth={m('orth'):.3f} D_ed={m('d_edit'):.4f} "
          f"D_sec={m('d_edit_sec'):.4f} D_h={m('d_hidden'):.4f}")
