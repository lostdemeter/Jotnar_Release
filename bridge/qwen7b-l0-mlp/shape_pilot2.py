#!/usr/bin/env python3
"""Shape-first pilot, part 2: representation rank and the idea-difference gauge.

For each layer:
  - effective rank of the hidden state set (5 positions x 2 prompts),
  - how the France-vs-Japan difference sits relative to the residual stream:
    along the stream = gauge (a dose), orthogonal = section (a new direction),
  - the same for the two-prompt edit difference.
Read-only; no contract change.
"""
import numpy as np

P = "/tmp/opencode/prompts"
H = {p: np.load(f"{P}/{p}/ref_hidden_f32.npy") for p in ("p1", "p2")}
PRE = {p: np.load(f"{P}/{p}/ref_pre_norm_f32.npy") for p in ("p1", "p2")}
S = 5

def layer_out(p, l):
    return H[p][l + 1] if l < 27 else PRE[p]

def edit(p, l):
    inp = H[p][l]
    return layer_out(p, l) - inp

def erank(M):
    sv = np.linalg.svd(M, compute_uv=False)
    lam = sv ** 2
    return float(lam.sum() ** 2 / (lam ** 2).sum())

def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0

hdr = (f"{'l':>2} {'er_H':>6} {'er_E':>6} {'dH_p':>7} {'dH_pos':>7} "
       f"{'dE_p':>7} {'|diff|/|E|':>10} {'cos_diff_H':>10} {'orth_diff':>9}")
print(hdr); print("-" * len(hdr))
rows = []
for l in range(28):
    hp = np.concatenate([H["p1"][l], H["p2"][l]], axis=0)
    ep = np.concatenate([edit("p1", l), edit("p2", l)], axis=0)
    # hidden-state rank over the 10 samples
    erH = erank(hp)
    # edit rank over the 10 samples
    erE = erank(ep)
    # discrimination at the final position (t=4): France vs Japan
    dh = H["p1"][l][4] - H["p2"][l][4]
    de = edit("p1", l)[4] - edit("p2", l)[4]
    e1 = edit("p1", l)[4]
    dnorm = np.linalg.norm(de) / max(np.linalg.norm(e1), 1e-12)
    cd = cos(de, H["p1"][l][4])
    # per-position France-vs-Japan discriminant on the hidden state
    dH = []
    for t in range(S):
        a, b = H["p1"][l][t], H["p2"][l][t]
        A, B, C = a @ a, a @ b, b @ b
        dH.append(1 - (B * B) / (A * C) if A > 0 and C > 0 else 0.0)
    # adjacent position discriminant on the hidden state
    dHp = []
    for t in range(S - 1):
        a, b = H["p1"][l][t], H["p1"][l][t + 1]
        A, B, C = a @ a, a @ b, b @ b
        dHp.append(1 - (B * B) / (A * C) if A > 0 and C > 0 else 0.0)
    row = dict(layer=l, erH=erH, erE=erE, dH_p=float(np.mean(dH)),
               dH_pos=float(np.mean(dHp)), dE_p=None,
               diff_ratio=float(dnorm), cos_diff_H=cd, orth_diff=float(np.sqrt(max(0, 1 - cd * cd))))
    # two-prompt edit discriminant
    dp = []
    for t in range(S):
        a, b = edit("p1", l)[t], edit("p2", l)[t]
        A, B, C = a @ a, a @ b, b @ b
        dp.append(1 - (B * B) / (A * C) if A > 0 and C > 0 else 0.0)
    row["dE_p"] = float(np.mean(dp))
    rows.append(row)
    print(f"{l:>2} {erH:>6.2f} {erE:>6.2f} {row['dH_p']:>7.4f} {row['dH_pos']:>7.4f} "
          f"{row['dE_p']:>7.4f} {row['diff_ratio']:>10.3f} {cd:>10.3f} {row['orth_diff']:>9.3f}")

print()
for name, lo, hi in (("yarn 0-26", 0, 27), ("funnel 27", 27, 28)):
    sub = rows[lo:hi]
    def m(k): return sum(r[k] for r in sub) / len(sub)
    print(f"{name:>11}: er_H={m('erH'):.2f} er_E={m('erE'):.2f} dH_prompt={m('dH_p'):.4f} "
          f"dH_pos={m('dH_pos'):.4f} dE_prompt={m('dE_p'):.4f} diff_ratio={m('diff_ratio'):.3f} "
          f"cos_diff_H={m('cos_diff_H'):.3f} orth_diff={m('orth_diff'):.3f}")
