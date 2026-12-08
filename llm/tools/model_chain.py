#!/usr/bin/env python3
"""Chain contract probe: the transport between local systems on a visited frame.

    from model_chain import chain
    rec = chain(acts, "L{l}_OUT", "L{l}_D", [14,15,16,17,18,19],
                rank=256, train_frac=0.7)

Each interface L -> L+1 is two systems with a contract: the input frame state
`A_L` (the residual `OUT_L` in a common visited frame `U`) and the output frame
state `A_{L+1}`. The contract is the transport `S_L` with `A_{L+1} ~ A_L S_L`.
The residual chain writes `OUT_{L+1} = OUT_L + O_{L+1} + D_{L+1}`, so `S_L` is
`I` plus the layer's write.

Measurements:

  1. Contract test: does `S_L` fit on train prompts predict held-out prompts
     better than the identity `S = I`? If not, the write is context-specific
     and there is no contract at that interface.
  2. Held vs written: eigenvalues of `S_L` near 1 are held directions; the
     deviation `|lambda - 1|` is the write. `n_near_unit` counts held.
  3. Chain: compose `S_L` across the range and compare with the direct
     first->last regression on held-out prompts.

Activations are model_hidden.collect rows=N output: one [P, N, dim] array per
stream plus `lengths`. `fmt_out` and `fmt_d` name the residual and write streams
(`L14_OUT`, `L14_D`); `RES = OUT - D` is derived.

Falsifier: if err_contract is not below err_identity on held-out prompts, the
interface has no contract; the write is a gauge, not a stored transport.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _rows(raw, lens, pidx):
    raw = np.asarray(raw, dtype=np.float64)
    L = np.asarray(lens, dtype=np.int64)
    return np.concatenate([raw[i, :max(1, int(L[i]))] for i in pidx], axis=0)


def _basis(X, r):
    r = int(min(r, X.shape[0], X.shape[1]))
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt[:r].T


def _err(Y, Yhat):
    d = np.linalg.norm(Y)
    return 0.0 if d == 0 else float(np.linalg.norm(Y - Yhat) / d)


def _near_unit(ev, tol):
    return int(np.sum(np.abs(ev - 1.0) < tol))


def chain(acts, fmt_out, fmt_d, layers, rank=256, train_frac=0.7, seed=0,
          unit_tol=0.02):
    lens = np.asarray(acts["lengths"])
    P = len(lens)
    outs = [np.asarray(acts[fmt_out.format(l=l)]) for l in layers]
    ds = [np.asarray(acts[fmt_d.format(l=l)]) for l in layers]
    d = outs[0].shape[-1]

    # One common frame for every layer, so transports are comparable.
    all_rows = np.concatenate([_rows(o, lens, np.arange(P)) for o in outs],
                              axis=0)
    U = _basis(all_rows, rank)
    r = U.shape[1]

    pidx = np.random.default_rng(seed).permutation(P)
    ntr = max(2, int(round(train_frac * P)))
    trp, tep = pidx[:ntr], pidx[ntr:]

    A = [[_rows(o, lens, p) @ U for p in (trp, tep)] for o in outs]
    D = [[_rows(x, lens, p) @ U for p in (trp, tep)] for x in ds]

    rows = []
    Ss = []
    for i in range(len(layers) - 1):
        Xtr, Ytr = A[i][0], A[i + 1][0]
        Xte, Yte = A[i][1], A[i + 1][1]
        S = np.linalg.lstsq(Xtr, Ytr, rcond=None)[0]  # rows: Ytr ~ Xtr S
        ev = np.linalg.eigvals(S)
        err_S = _err(Yte, Xte @ S)
        err_I = _err(Yte, Xte)
        err_mean = _err(Yte, np.broadcast_to(Ytr.mean(0), Yte.shape))
        write = float(np.linalg.norm(Ytr - Xtr) / max(1e-12, np.linalg.norm(Ytr)))
        rows.append({
            "i": i, "L": layers[i], "r": r,
            "write_frac": write,
            "err_identity": err_I,
            "err_contract": err_S,
            "err_mean": err_mean,
            "contract_over_identity": (err_S / err_I) if err_I else None,
            "contract_over_mean": (err_S / err_mean) if err_mean else None,
            "n_near_unit": _near_unit(ev, unit_tol),
            "n_dirs": int(len(ev)),
            "max_dev": float(np.max(np.abs(ev - 1.0))),
            "top_dev": [float(x) for x in
                        sorted(np.abs(ev - 1.0))[-5:][::-1]],
        })
        Ss.append(S)

    # Chain: compose transports; compare with the direct first->last fit.
    Xtr0, Ytr0 = A[0][0], A[-1][0]
    Xte0, Yte0 = A[0][1], A[-1][1]
    S_direct = np.linalg.lstsq(Xtr0, Ytr0, rcond=None)[0]
    S_chain = np.eye(r)
    for S in Ss:
        S_chain = S @ S_chain
    chain_rec = {
        "layers": [layers[0], layers[-1]],
        "err_direct": _err(Yte0, Xte0 @ S_direct),
        "err_chain": _err(Yte0, Xte0 @ S_chain),
        "err_identity": _err(Yte0, Xte0),
    }

    return {
        "stream": fmt_out, "layers": list(layers), "rank": r,
        "prompts": P, "train": int(len(trp)), "test": int(len(tep)),
        "dim": d, "unit_tol": unit_tol,
        "interfaces": rows, "chain": chain_rec,
    }


def write_subspace(acts, fmt_d, layers, rank=128, train_frac=0.7, seed=0):
    """Shared write subspace: does one frame capture every layer's write?

    Builds U from the union of train-prompt writes, then measures (a) the
    energy of each layer's *held-out* write in U, (b) depth generalisation
    (build U without a layer, test that layer), and (c) each write's effective
    rank. Random baseline is rank/dim.
    """
    lens = np.asarray(acts["lengths"])
    P = len(lens)
    ds = [np.asarray(acts[fmt_d.format(l=l)]) for l in layers]
    dim = ds[0].shape[-1]
    pidx = np.random.default_rng(seed).permutation(P)
    ntr = max(2, int(round(train_frac * P)))
    trp, tep = pidx[:ntr], pidx[ntr:]

    def rows(x, p):
        return _rows(x, lens, p)

    U = _basis(np.concatenate([rows(x, trp) for x in ds], axis=0), rank)

    def cap(X, B):
        d = np.linalg.norm(X)
        return 0.0 if d == 0 else float(np.linalg.norm(X @ B) ** 2 / d ** 2)

    hold = []
    for i, l in enumerate(layers):
        Xte = rows(ds[i], tep)
        hold.append({"L": l, "capture": cap(Xte, U)})

    depth = []
    for i, l in enumerate(layers):
        others = [x for j, x in enumerate(ds) if j != i]
        Ul = _basis(np.concatenate([rows(x, trp) for x in others], axis=0), rank)
        depth.append({"held": l, "capture": cap(rows(ds[i], tep), Ul)})

    eff = []
    for l, x in zip(layers, ds):
        s = np.linalg.svd(rows(x, np.arange(P)), compute_uv=False)
        e = np.cumsum(s * s) / np.sum(s * s)
        eff.append({"L": l,
                    "k99": int(np.searchsorted(e, 0.99) + 1),
                    "k999": int(np.searchsorted(e, 0.999) + 1),
                    "top1": float(e[0])})

    return {"stream": fmt_d, "layers": list(layers), "rank": rank,
            "prompts": P, "train": int(len(trp)), "test": int(len(tep)),
            "dim": dim, "random": rank / dim,
            "holdout": hold, "depth": depth, "effective_rank": eff}


def _summary_write(rec):
    print(f"{rec['stream'].replace('{l}', '*')}  layers={rec['layers']}  "
          f"rank={rec['rank']}  prompts={rec['prompts']} "
          f"(random capture {rec['random']:.3f})")
    print("  held-out-prompt capture: " +
          "  ".join(f"L{x['L']}:{x['capture']:.2f}" for x in rec["holdout"]))
    print("  depth generalisation  : " +
          "  ".join(f"L{x['held']}:{x['capture']:.2f}" for x in rec["depth"]))
    print("  effective rank        : " +
          "  ".join(f"L{x['L']}:{x['k99']}/{x['k999']}" for x in rec["effective_rank"]))


def _summary(rec):
    print(f"{rec['stream']}  layers={rec['layers']}  rank={rec['rank']}  "
          f"prompts={rec['prompts']} (train {rec['train']}, test {rec['test']})")
    print(f"  {'L->L+1':>9} {'write':>7} {'err_id':>8} {'err_S':>8} "
          f"{'err_mu':>8} {'S/id':>5} {'S/mu':>5} {'near1':>7} {'maxdev':>7}")
    for x in rec["interfaces"]:
        print(f"  {x['L']:>3}->{x['L']+1:<3} {x['write_frac']:7.3f} "
              f"{x['err_identity']:8.4f} {x['err_contract']:8.4f} "
              f"{x['err_mean']:8.4f} "
              f"{x['contract_over_identity']:5.2f} "
              f"{x['contract_over_mean']:5.2f} "
              f"{x['n_near_unit']:>3}/{x['n_dirs']:<2} {x['max_dev']:7.3f}")
    c = rec["chain"]
    print(f"  chain {c['layers'][0]}->{c['layers'][1]}: "
          f"err_identity={c['err_identity']:.4f} "
          f"err_direct={c['err_direct']:.4f} err_chain={c['err_chain']:.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--acts", required=True)
    ap.add_argument("--out-fmt", default="L{l}_OUT")
    ap.add_argument("--d-fmt", default="L{l}_D")
    ap.add_argument("--layers", default="14,15,16,17,18,19")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unit-tol", type=float, default=0.02)
    ap.add_argument("--mode", choices=["chain", "write"], default="chain")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    acts = np.load(a.acts)
    layers = [int(x) for x in a.layers.split(",") if x.strip()]
    if a.mode == "write":
        rec = write_subspace(acts, a.d_fmt, layers, rank=a.rank,
                             train_frac=a.train_frac, seed=a.seed)
        if a.json:
            print(json.dumps(rec, indent=1))
        else:
            _summary_write(rec)
        return 0
    rec = chain(acts, a.out_fmt, a.d_fmt, layers, rank=a.rank,
                train_frac=a.train_frac, seed=a.seed, unit_tol=a.unit_tol)
    if a.json:
        print(json.dumps(rec, indent=1))
    else:
        _summary(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
