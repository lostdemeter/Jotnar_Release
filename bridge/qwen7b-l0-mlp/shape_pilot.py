#!/usr/bin/env python3
"""Shape-first pilot: per-layer yarn-ball regime of the Qwen2-7B residual stream.

Read-only analysis of the captured f32 hidden states (no contract change).
For each layer we form residual edits E = H[l+1] - H[l] and ask the yarn-ball
questions:
  - how much of the edit lies along the stream (gauge) vs orthogonal (section),
  - whether two prompts / two positions produce the same edit direction
    (two-strand discriminant D = A C - B^2, normalized to 1 - cos^2),
  - how many independent edit directions the layer actually uses (effective rank).
"""
import json
import numpy as np

P = "/tmp/opencode/prompts"
ps = ("p1", "p2")
H = {p: np.load(f"{P}/{p}/ref_hidden_f32.npy") for p in ps}   # [29,5,3584]
PRE = {p: np.load(f"{P}/{p}/ref_pre_norm_f32.npy") for p in ps}
S = 5

def layer_out(p, l):
    """Output of layer l (pre-norm for the last layer)."""
    return H[p][l + 1] if l < 27 else PRE[p]

def edits(p):
    X = H[p][0]
    E = np.stack([layer_out(p, l) - (H[p][l] if l < 27 else H[p][27]) for l in range(28)])
    return X, E   # E: [28,5,3584]

X, E = {}, {}
for p in ps:
    X[p], E[p] = edits(p)

def norm(v):
    return float(np.linalg.norm(v))

rows = []
for l in range(28):
    ep1, ep2 = E["p1"][l], E["p2"][l]        # [5,3584]
    # residual-stream direction per position (input to layer l)
    hp1 = H["p1"][l]
    # edit magnitude relative to stream
    rel = np.array([norm(ep1[t]) / norm(hp1[t]) for t in range(S)])
    # gauge: cosine of edit with stream direction
    cos_h = np.array([
        float(ep1[t] @ hp1[t] / (norm(ep1[t]) * norm(hp1[t])))
        for t in range(S)
    ])
    # orthogonal (section) energy fraction
    orth = np.sqrt(np.clip(1.0 - cos_h ** 2, 0.0, 1.0))
    # two-prompt discriminant, per position (same idea? d = 1 - cos^2)
    d12 = []
    for t in range(S):
        a, b = ep1[t], ep2[t]
        A, B, C = a @ a, a @ b, b @ b
        d12.append(float(1.0 - (B * B) / (A * C)) if A > 0 and C > 0 else 0.0)
    d12 = np.array(d12)
    # adjacent-position discriminant within prompt 1 (does the edit direction change?)
    dpos = []
    for t in range(S - 1):
        a, b = ep1[t], ep1[t + 1]
        A, B, C = a @ a, a @ b, b @ b
        dpos.append(float(1.0 - (B * B) / (A * C)) if A > 0 and C > 0 else 0.0)
    dpos = np.array(dpos)
    # effective rank of the edit matrix over positions x prompts
    M = np.concatenate([ep1, ep2], axis=0)     # [10,3584]
    sv = np.linalg.svd(M, compute_uv=False)
    lam = sv ** 2
    erank = float(lam.sum() ** 2 / (lam ** 2).sum())
    rows.append(dict(
        layer=l,
        rel_edit=float(rel.mean()),
        cos_stream=float(cos_h.mean()),
        orth_frac=float(orth.mean()),
        d12=float(d12.mean()),
        dpos=float(dpos.mean()),
        erank=erank,
    ))

hdr = f"{'l':>2} {'rel_edit':>9} {'cos_stream':>10} {'orth':>7} {'D_prompt':>9} {'D_pos':>8} {'erank':>6}"
print(hdr)
print("-" * len(hdr))
for r in rows:
    print(f"{r['layer']:>2} {r['rel_edit']:>9.3f} {r['cos_stream']:>10.3f} "
          f"{r['orth_frac']:>7.3f} {r['d12']:>9.4f} {r['dpos']:>8.4f} {r['erank']:>6.2f}")

# phase summary: yarn ball (0..26) vs funnel (27)
print()
for name, lo, hi in (("yarn 0-26", 0, 27), ("funnel 27", 27, 28), ("all", 0, 28)):
    sub = rows[lo:hi]
    def m(k):
        return sum(r[k] for r in sub) / len(sub)
    print(f"{name:>11}: rel_edit={m('rel_edit'):.3f} cos_stream={m('cos_stream'):.3f} "
          f"orth={m('orth_frac'):.3f} D_prompt={m('d12'):.4f} D_pos={m('dpos'):.4f} erank={m('erank'):.2f}")

json.dump(rows, open("/tmp/opencode/shape_pilot.json", "w"), indent=1)
print("\nwrote /tmp/opencode/shape_pilot.json")
