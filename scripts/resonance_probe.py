#!/usr/bin/env python3
"""Geometric probe: does Riemann-phase resonance track the KV/attention geometry?

Host-side experiment. Extracts exact Q/K/V and attention for one Qwen2 layer,
builds phase signatures from the KV manifold, and reports geometric measures:

  - effective rank / participation ratio of the KV manifold
  - attention mass captured by top-k resonant keys
  - isotonic monotone fit and Kendall order between attention and resonance
  - torus distance vs k-NN geodesic stress
  - k-NN neighborhood overlap (KV vs phase)
  - Wasserstein distance along the phase coordinate
  - fixed-state output error (Euclidean, not cosine)

No model arithmetic is changed.
"""
import heapq
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

SNAP = ("/home/balrog/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/"
        "snapshots/f2826a00ceef68f0f2b946d945ecc0477ce4450c")
TOKENS = json.load(open('/tmp/opencode/t2z_direct/hf_long_ref.json'))['tokens']
L = int(os.environ.get('L', '1024'))
LAYER = int(os.environ.get('LAYER', '14'))
HEADS = [int(x) for x in os.environ.get('HEADS', '0,7,14,21').split(',')]
DS = [int(x) for x in os.environ.get('DS', '1,2,4,8,16').split(',')]
LAMS = [float(x) for x in os.environ.get('LAMS', '0.02,0.05,0.1,0.2,0.5').split(',')]
TOPK = [32, 64, 128]
GEO_D = int(os.environ.get('GEO_D', '8'))
GEO_LAM = float(os.environ.get('GEO_LAM', '0.1'))
SUB = int(os.environ.get('SUB', '256'))

GAMMAS = np.array([
    14.1347251417, 21.0220396388, 25.0108575801, 30.4248761259,
    32.9350615877, 37.5861781588, 40.9187190121, 43.3270732809,
    48.0051508812, 49.7738324777, 52.9703214777, 56.4462476971,
    59.3470440026, 60.8317785246, 65.1125440481, 67.0798105295,
    69.5464017112, 72.0671576745, 75.7046906991, 77.1448400689,
])


# ─── geometry primitives (numpy only) ─────────────────────────────────

def pava(x, y):
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    val, cnt = [], []
    for yi in ys:
        val.append(float(yi)); cnt.append(1)
        while len(val) >= 2 and val[-2] > val[-1]:
            v = (val[-2] * cnt[-2] + val[-1] * cnt[-1]) / (cnt[-2] + cnt[-1])
            c = cnt[-2] + cnt[-1]
            val = val[:-2] + [v]
            cnt = cnt[:-2] + [c]
    yhat = np.repeat(val, cnt)
    return xs, yhat


def iso_r2(x, y):
    xs, yhat = pava(x, y)
    ys = y[np.argsort(x)]
    ss_res = ((ys - yhat) ** 2).sum()
    ss_tot = ((ys - ys.mean()) ** 2).sum()
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def kendall(x, y, n=200000, seed=1):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(x), n)
    j = rng.integers(0, len(x), n)
    m = i != j
    dx = x[i[m]] - x[j[m]]
    dy = y[i[m]] - y[j[m]]
    c = np.sum((dx * dy) > 0)
    d = np.sum((dx * dy) < 0)
    return float((c - d) / max(c + d, 1))


def knn_adj(X, k):
    n = len(X)
    sq = np.sum(X * X, 1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
    adj = [[] for _ in range(n)]
    idx = np.argpartition(D2, k + 1, axis=1)[:, :k + 1]
    for i in range(n):
        for j in idx[i]:
            if j == i:
                continue
            w = math.sqrt(float(D2[i, j]))
            adj[i].append((int(j), w))
            adj[j].append((int(i), w))
    return adj, D2


def dijkstra_all(adj):
    n = len(adj)
    all_d = np.full((n, n), np.inf)
    for s in range(n):
        dist = [np.inf] * n
        dist[s] = 0.0
        pq = [(0.0, s)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist[u]:
                continue
            for v, w in adj[u]:
                nd = du + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        all_d[s] = dist
    return all_d


def phase_arrays(Z, zq, D, lam):
    """Return query torus distance, real kernel, |complex kernel|."""
    arg = lam * GAMMAS[:D][None, :] * (zq[None, :] - Z)  # [L,D]
    wrapped = np.angle(np.exp(1j * arg))
    dphi = np.sqrt(np.mean(wrapped ** 2, axis=1))
    r_real = np.cos(arg).mean(1)
    r_abs = np.abs(np.exp(1j * arg).mean(1))
    return dphi, r_real, r_abs


def state_error(Z, zq, V, o, D, lam):
    s = np.exp(1j * lam * GAMMAS[:D][None, :] * Z)      # [L,D]
    sq = np.exp(1j * lam * GAMMAS[:D] * zq)             # [D]
    S = s.T @ V                                          # [D,dh]
    Zs = s.sum(0)
    den = np.real(np.conj(sq) @ Zs)
    if abs(den) < 1e-9:
        return float('inf')
    out = np.real(np.conj(sq) @ S) / den
    return float(np.linalg.norm(out - o) / max(np.linalg.norm(o), 1e-9))


def wasserstein(dphi, p, q):
    order = np.argsort(dphi)
    ps = p[order] / max(p.sum(), 1e-12)
    qs = q[order] / max(q.sum(), 1e-12)
    cp = np.cumsum(ps)
    cq = np.cumsum(qs)
    dd = np.diff(dphi[order])
    return float(np.sum(np.abs(cp - cq)[:-1] * dd))


# ─── model extraction ─────────────────────────────────────────────────

def load_layer():
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda",
        attn_implementation="eager", local_files_only=True)
    model.eval()
    ids = torch.tensor([TOKENS[:L]], device="cuda")
    pos = torch.arange(L, device="cuda")[None]
    cap = {}
    attn_mod = model.model.layers[LAYER].self_attn

    def hook(_m, _i, out):
        cap['w'] = out[1].detach()

    h = attn_mod.register_forward_hook(hook)
    with torch.no_grad():
        out = model.model(ids, attention_mask=torch.ones_like(ids),
                          position_ids=pos, use_cache=False,
                          output_attentions=False, output_hidden_states=True)
    h.remove()

    cfg = model.config
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    dh = getattr(attn_mod, 'head_dim', cfg.hidden_size // nh)
    h16 = out.hidden_states[LAYER][0]
    layer = model.model.layers[LAYER]
    attn = layer.self_attn
    with torch.no_grad():
        hn = layer.input_layernorm(h16)
        q = attn.q_proj(hn).view(L, nh, dh).transpose(0, 1)
        k = attn.k_proj(hn).view(L, nkv, dh).transpose(0, 1)
        v = attn.v_proj(hn).view(L, nkv, dh).transpose(0, 1)
        cos, sin = model.model.rotary_emb(h16[None], pos)
        q_rot, k_rot = apply_rotary_pos_emb(q[None], k[None], cos, sin)
        key = repeat_kv(k_rot, nh // nkv)
        scores = (q_rot[:, :, -1:, :].float() @ key.float().transpose(2, 3)) * attn.scaling
        w = torch.softmax(scores, dim=-1)[0, :, 0, :].float().cpu().numpy()
        w_model = cap['w'][0, :, -1, :].float().cpu().numpy()
        maxdiff = float(np.abs(w - w_model).max())
        v_rep = repeat_kv(v[None], nh // nkv)[0].float().cpu().numpy()
        o = np.einsum('nl,nld->nd', w, v_rep)
    del model
    torch.cuda.empty_cache()
    return (q_rot[0].float().cpu().numpy(), k_rot[0].float().cpu().numpy(),
            v.float().cpu().numpy(), w, o, maxdiff, nh, nkv, dh)


def main():
    q, k, v, w, o, maxdiff, nh, nkv, dh = load_layer()
    report = {'layer': LAYER, 'L': L, 'nh': nh, 'nkv': nkv, 'dh': dh,
              'attention_check_maxdiff': maxdiff, 'heads': {}}

    for h in HEADS:
        g = h // (nh // nkv)
        Kg = k[g]                      # [L,dh]
        qg = q[h, -1]                  # [dh]
        Vg = v[g]                      # [L,dh]
        wh = w[h]
        oh = o[h]

        mean = Kg.mean(0)
        Kc = Kg - mean
        _, S, Vt = np.linalg.svd(Kc, full_matrices=False)
        e = S * S
        cum = np.cumsum(e) / e.sum()
        eff = {p: int(np.searchsorted(cum, p) + 1) for p in (0.90, 0.95, 0.99)}
        pr = float(e.sum() ** 2 / (e ** 2).sum())

        rec = {'head': h, 'group': g, 'eff_rank': eff, 'participation_ratio': pr,
               'sweep': [], 'geo': None, 'random_dirs': None, 'position': None}

        for D in DS:
            W = Vt[:D]
            Z = (Kc @ W.T)
            zq = (qg - mean) @ W.T
            std = Z.std(0)
            std[std < 1e-8] = 1.0
            Z = Z / std
            zq = zq / std
            for lam in LAMS:
                dphi, r_real, r_abs = phase_arrays(Z, zq, D, lam)
                mass = {K: float(wh[np.argsort(-r_abs)[:K]].sum()) for K in TOPK}
                err = state_error(Z, zq, Vg, oh, D, lam)
                rec['sweep'].append({
                    'D': D, 'lam': lam,
                    'mass_top': mass,
                    'kendall': kendall(wh, r_abs),
                    'iso_r2': iso_r2(r_abs, wh),
                    'state_rel_err': err,
                    'w1_phase': wasserstein(dphi, wh, r_abs),
                })

        # geometry at one representative D/lam
        D, lam = GEO_D, GEO_LAM
        W = Vt[:D]
        Z = (Kc @ W.T)
        zq = (qg - mean) @ W.T
        std = Z.std(0); std[std < 1e-8] = 1.0
        Z = Z / std; zq = zq / std
        dphi, r_real, r_abs = phase_arrays(Z, zq, D, lam)

        sub = np.linspace(0, L - 1, min(SUB, L)).astype(int)
        Ksub = Kg[sub]
        Zsub = Z[sub]
        adj, _ = knn_adj(Ksub, 8)
        dgeo = dijkstra_all(adj)
        # phase distance between keys on the torus
        diff = lam * GAMMAS[:D][None, None, :] * (Zsub[:, None, :] - Zsub[None, :, :])
        dphi_sub = np.sqrt(np.mean(np.angle(np.exp(1j * diff)) ** 2, axis=2))
        iu = np.triu_indices(len(sub), 1)
        gp = dgeo[iu]
        pp = dphi_sub[iu]
        finite = np.isfinite(gp)
        gp, pp = gp[finite], pp[finite]
        stress = None
        if len(gp) > 10:
            _, yhat = pava(pp, gp)
            ss_res = ((gp[np.argsort(pp)] - yhat) ** 2).sum()
            ss_tot = ((gp - gp.mean()) ** 2).sum()
            stress = float(math.sqrt(ss_res / ss_tot)) if ss_tot > 0 else None
        kt = kendall(pp, gp, n=100000, seed=2) if len(gp) > 10 else None

        # neighborhood overlap (k=8)
        kmax = 8
        _, D2 = knn_adj(Ksub, kmax)
        kmax_idx = np.argpartition(D2, kmax + 1, axis=1)[:, 1:kmax + 1]
        ph_idx = np.argpartition(dphi_sub, kmax + 1, axis=1)[:, 1:kmax + 1]
        jac = []
        for a in range(len(sub)):
            sa = set(kmax_idx[a].tolist())
            sb = set(ph_idx[a].tolist())
            jac.append(len(sa & sb) / len(sa | sb))
        rec['geo'] = {'D': D, 'lam': lam,
                      'stress': stress, 'kendall_dist': kt,
                      'neighborhood_jaccard': float(np.mean(jac))}

        # random-direction control: multiple random orthonormal bases
        rng = np.random.default_rng(7)
        rd_mass = {K: [] for K in TOPK}
        rd_iso = []
        rd_err = []
        for _ in range(16):
            Wr = np.linalg.qr(rng.standard_normal((dh, D)))[0].T
            Zr = Kc @ Wr.T
            zqr = (qg - mean) @ Wr.T
            std = Zr.std(0); std[std < 1e-8] = 1.0
            Zr = Zr / std; zqr = zqr / std
            _, _, ra = phase_arrays(Zr, zqr, D, lam)
            for K in TOPK:
                rd_mass[K].append(float(wh[np.argsort(-ra)[:K]].sum()))
            rd_iso.append(iso_r2(ra, wh))
            rd_err.append(state_error(Zr, zqr, Vg, oh, D, lam))
        rec['random_dirs'] = {
            'mass_top_mean': {K: float(np.mean(v)) for K, v in rd_mass.items()},
            'mass_top_max': {K: float(np.max(v)) for K, v in rd_mass.items()},
            'iso_r2_mean': float(np.mean(rd_iso)),
            'state_rel_err_mean': float(np.mean(rd_err)),
        }

        # unconditional random-subset and last-K baselines
        rng = np.random.default_rng(11)
        sub_mass = {}
        for K in TOPK:
            vals = []
            for _ in range(200):
                idx = rng.choice(L, K, replace=False)
                vals.append(float(wh[idx].sum()))
            sub_mass[K] = float(np.mean(vals))
        rec['random_subset_mass'] = sub_mass
        rec['last_k_mass'] = {K: float(wh[-K:].sum()) for K in TOPK}

        # position-only phase
        Zp = (np.arange(L)[:, None] / max(L - 1, 1))
        zqp = np.array([1.0])
        dp, rp, rap = phase_arrays(Zp, zqp, 1, lam)
        rec['position'] = {
            'mass_top': {K: float(wh[np.argsort(-rap)[:K]].sum()) for K in TOPK},
            'kendall': kendall(wh, rap),
            'iso_r2': iso_r2(rap, wh),
        }

        report['heads'][h] = rec
        print(f"head {h} g={g} eff90={eff[0.90]} PR={pr:.1f} "
              f"bestIso={max(s['iso_r2'] for s in rec['sweep']):.3f} "
              f"geoStress={stress} geoKT={kt} jac={np.mean(jac):.3f}", flush=True)

    print(json.dumps(report, indent=1))
    Path('/tmp/opencode/t2z_direct/resonance_probe.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
