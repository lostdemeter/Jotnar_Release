#!/usr/bin/env python3
"""Replace L14's write with the frame projection or the store prediction.

    from model_write_replace import run
    rec = run(WORK, SNAP, "acts_chain_14_19.npz", layer=14, rank=256,
              modes=["zero","frame","store"])

Modes, all applied at `L{layer}_OUT = ADD(L{layer}_RES, L{layer}_D)`:

  zero   L_OUT = RES + (D + 0)                  -- pipeline sanity; == reference
  frame  L_OUT = RES + D U U^T                  -- keep the in-frame write
  store  L_OUT = RES + (RES K) (G V^T) + b      -- predict the write from state

The store/frame are fit on **train prompts** (held out by prompt from
`model_store`), then baked as f16 constants (MATMUL_F16) plus an f32 bias. The
edited artifact serves f32 LOGITS; we compare KL/top-1/top-5 to the unmodified
model on the **held-out** prompts.

CLI:

    python llm/tools/model_write_replace.py WORK --snap SNAP --acts acts.npz \
        --layer 14 --rank 256 --modes zero,frame,store [--json]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import setup_model as sm
from model_build import jotnar_bin
from model_logits import LogitsProbe, _encode, ensure_artifact
from model_store import _rows, _regress

PREFIX = "EDT_"


def _top_basis(X, r):
    r = int(min(r, X.shape[0], X.shape[1]))
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt[:r].T


def fit_constants(acts, layer, rank, train_frac=0.7, seed=0, ridge=1e-3,
                  frame_acts=None, store_acts=None, need_store=True):
    lens = np.asarray(acts["lengths"])
    P = len(lens)
    pidx = np.random.default_rng(seed).permutation(P)
    ntr = max(2, int(round(train_frac * P)))
    trp, tep = pidx[:ntr], pidx[ntr:]

    d = int(np.asarray(acts[f"L{layer}_D"]).shape[-1])
    # Frame source: same checkpoint by default, or a different one (cross).
    fsrc = acts if frame_acts is None else frame_acts
    flens = np.asarray(fsrc["lengths"])
    Uf = _top_basis(_rows(fsrc, f"L{layer}_D", flens, trp), rank)

    store = None
    r = int(Uf.shape[1])
    if need_store:
        sa = acts if store_acts is None else store_acts
        slens = np.asarray(sa["lengths"])

        def xy(p):
            out = _rows(sa, f"L{layer}_OUT", slens, p)
            w = _rows(sa, f"L{layer}_D", slens, p)
            return out - w, w

        Xtr, Ytr = xy(trp)
        mx, my = Xtr.mean(0), Ytr.mean(0)
        Xc, Yc = Xtr - mx, Ytr - my
        W = _regress(Xc, Yc, ridge)
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        rs = int(min(rank, len(S), Xtr.shape[0]))
        K = U[:, :rs]                        # [d, r]  input directions
        V = Vt[:rs, :].T                     # [d, r]  output directions
        G = S[:rs]
        GV = G[:, None] * V.T                # [r, d]
        B = (my - mx @ (K @ GV))[None, :]    # [1, d]
        store = {"K": K, "GV": GV, "B": B}
        r = min(r, rs)
        Uf = Uf[:, :r]
    return {
        "layer": layer, "rank": r, "dim": d,
        "store": store,
        "frame": {"U": Uf, "UT": Uf.T},
        "test_prompts": [int(i) for i in tep],
    }


def _write_consts(work, consts, mode):
    io = Path(work) / "prefill1024_io"
    io.mkdir(exist_ok=True)
    files = []
    if mode == "frame":
        np.asarray(consts["frame"]["U"], np.float16).tofile(io / f"{PREFIX}U.f16")
        np.asarray(consts["frame"]["UT"], np.float16).tofile(io / f"{PREFIX}UT.f16")
        files = [f"{PREFIX}U", f"{PREFIX}UT"]
    elif mode == "store":
        np.asarray(consts["store"]["K"], np.float16).tofile(io / f"{PREFIX}K.f16")
        np.asarray(consts["store"]["GV"], np.float16).tofile(io / f"{PREFIX}GV.f16")
        np.asarray(consts["store"]["B"], np.float32).tofile(io / f"{PREFIX}B.f32")
        files = [f"{PREFIX}K", f"{PREFIX}GV", f"{PREFIX}B"]
    elif mode == "zero":
        d = consts["dim"]
        np.zeros((1, d), np.float32).tofile(io / f"{PREFIX}Z.f32")
        files = [f"{PREFIX}Z"]
    return io, files


def _edit_block(mode, layer, r):
    p = PREFIX
    L = layer
    if mode == "zero":
        return (f"L{L}_DMOD = ADD_BIAS(L{L}_D, {p}Z)",
                f"L{L}_OUT = ADD(L{L}_RES, L{L}_DMOD)")
    if mode == "frame":
        return (f"L{L}_EDT = MATMUL_F16(L{L}_D, {p}U)\n"
                f"L{L}_DMOD = MATMUL_F16(L{L}_EDT, {p}UT)",
                f"L{L}_OUT = ADD(L{L}_RES, L{L}_DMOD)")
    if mode == "store":
        return (f"L{L}_EDT = MATMUL_F16(L{L}_RES, {p}K)\n"
                f"L{L}_DMOD = ADD_BIAS(MATMUL_F16(L{L}_EDT, {p}GV), {p}B)",
                f"L{L}_OUT = ADD(L{L}_RES, L{L}_DMOD)")
    raise SystemExit(f"unknown mode {mode}")


def ensure_edited(work, mode, consts, S=1024, rebuild=False):
    work = Path(work)
    layer, r = consts["layer"], consts["rank"]
    key = f"{mode}-L{layer}-r{r}"
    src = work / "listings" / f"prefill{S}.asm"
    shapes = work / "listings" / f"prefill{S}_shapes.json"
    run = work / "runs" / f"agent-write-{key}"
    if (run / "model").exists() and not rebuild:
        return run
    text = src.read_text()
    ins = []
    half = []
    if mode == "frame":
        ins += [f"IN {PREFIX}U AS F:[{consts['frame']['U'].shape[0]},{r}]",
                f"IN {PREFIX}UT AS F:[{r},{consts['frame']['UT'].shape[1]}]"]
        half += [f"{PREFIX}U", f"{PREFIX}UT"]
    elif mode == "store":
        ins += [f"IN {PREFIX}K AS F:[{consts['store']['K'].shape[0]},{r}]",
                f"IN {PREFIX}GV AS F:[{r},{consts['store']['GV'].shape[1]}]",
                f"IN {PREFIX}B AS F:[1,{consts['store']['B'].shape[1]}]"]
        half += [f"{PREFIX}K", f"{PREFIX}GV"]
    elif mode == "zero":
        ins += [f"IN {PREFIX}Z AS F:[1,{consts['dim']}]"]
    anchor = "IN P_IDX AS I:[1]"
    if anchor not in text:
        raise SystemExit(f"{src} has no P_IDX input anchor")
    text = text.replace(anchor, anchor + "\n" + "\n".join(ins), 1)
    old = f"L{layer}_OUT = ADD(L{layer}_RES, L{layer}_D)"
    if old not in text:
        raise SystemExit(f"{src} has no `{old}`")
    pre, out = _edit_block(mode, layer, r)
    text = text.replace(old, pre + "\n" + out, 1)
    if "CONFIG serve_outputs P_TOK" not in text:
        raise SystemExit(f"{src} does not serve P_TOK")
    text = text.replace("CONFIG serve_outputs P_TOK",
                        "CONFIG serve_outputs LOGITS", 1)
    text = text.replace("CONFIG gemm_f16_out 1\n", "")
    if half:
        import re
        m = re.search(r"^(CONFIG half_inputs .*)$", text, re.M)
        if not m:
            raise SystemExit("no half_inputs config")
        text = text.replace(m.group(1), m.group(1) + "," + ",".join(half), 1)
    dst = work / "listings" / f"write-{key}.asm"
    dst.write_text(text)
    # payload copy with the new IN shapes so shape-only build is complete
    payload = json.load(open(shapes))
    st = payload.setdefault("streams", {})
    for line in ins:
        nm = line.split()[1]
        shp = line.split("[", 1)[1].rstrip("]")
        st[nm] = {"kind": "F", "shape": [int(x) for x in shp.split(",")]}
    pfile = work / "listings" / f"write-{key}_shapes.json"
    json.dump(payload, open(pfile, "w"))
    jotnar = jotnar_bin()
    cmd = [str(jotnar), "build", str(dst), "--payload", str(pfile),
           "--outputs", "LOGITS", "--target", "hip", "--shape-only",
           "--opt=2", "--workdir", str(run), "--name", "model"]
    r_ = __import__("subprocess").run(cmd, capture_output=True, text=True)
    if r_.returncode != 0:
        raise SystemExit("edited build failed:\n" +
                         ((r_.stdout or "") + (r_.stderr or ""))[-2000:])
    return run


class _Logits:
    """LogitsProbe against a custom run dir (same frame protocol)."""

    def __init__(self, work, run_dir, man, io, env, S=1024):
        import kv_common as kv
        self.work = Path(work)
        self.man = man
        self.S = int(man["shapes"]["P_X"][0])
        self.H = int(man["shapes"]["L0_LN1"][0])
        self.V = int(man["shapes"]["LOGITS"][1])
        self.emb = np.load(self.work / "embed_f32.npy", mmap_mode="r")
        dec_run = self.work / "runs" / "agent-jotnar"
        self.man_dec = json.load(open(dec_run / "model.manifest.json"))
        os.environ.update(env)
        self.dec = kv.start(dec_run / "model", self.man_dec,
                            self.work / "decode_io")
        frame = (np.zeros(self.H, np.float32).tobytes()
                 + np.zeros(1, np.int64).tobytes()
                 + np.zeros(1, np.int64).tobytes())
        self.dec.stdin.write(frame)
        self.dec.stdin.flush()
        if len(self.dec.stdout.read(8)) != 8:
            raise RuntimeError("decode warmup failed")
        self.lg = kv.start(run_dir / "model", self.man, io)

    def logits(self, ids):
        ids = list(ids)
        S, H = self.S, self.H
        x = np.zeros((S, H), np.float32)
        x[:len(ids)] = self.emb[np.asarray(ids, dtype=np.int64)]
        pos = np.arange(S, dtype=np.int64)
        mask = np.full((S, S), -1e9, np.float32)
        for i in range(len(ids)):
            mask[i, :i + 1] = 0.0
        idx = np.array([max(len(ids) - 1, 0)], dtype=np.int64)
        self.lg.stdin.write(x.tobytes() + pos.tobytes()
                            + mask.tobytes() + idx.tobytes())
        self.lg.stdin.flush()
        data = self.lg.stdout.read(self.V * 4)
        if len(data) != self.V * 4:
            raise RuntimeError(f"short LOGITS {len(data)}")
        return np.frombuffer(data, dtype=np.float32).copy()

    def close(self):
        for p in (getattr(self, "lg", None), getattr(self, "dec", None)):
            if p is not None:
                try:
                    p.stdin.close()
                except Exception:
                    pass
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()


def _softmax(x):
    z = np.asarray(x, np.float64)
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def _cmp(ref, cur, topk=5):
    p, q = _softmax(ref), _softmax(cur)
    kr = np.argsort(ref)[-topk:][::-1]
    kc = np.argsort(cur)[-topk:][::-1]
    return {
        "top1": bool(kr[0] == kc[0]),
        "top5": len(set(map(int, kr)) & set(map(int, kc))) / topk,
        "kl": float(np.sum(p * np.log((p + 1e-12) / (q + 1e-12)))),
        "max_abs": float(np.abs(np.asarray(ref) - np.asarray(cur)).max()),
    }


def run(work, snapshot, acts_path, layer=14, rank=256,
        modes=("zero", "frame", "store"), S=1024, tmax=4096,
        train_frac=0.7, seed=0, ridge=1e-3, frame_acts_path=None,
        store_acts_path=None):
    work, snapshot = Path(work), Path(snapshot)
    acts = np.load(acts_path)
    frame_acts = np.load(frame_acts_path) if frame_acts_path else None
    store_acts = np.load(store_acts_path) if store_acts_path else None
    consts = fit_constants(acts, layer, rank, train_frac, seed, ridge,
                           frame_acts=frame_acts, store_acts=store_acts,
                           need_store=("store" in modes))
    prompts = json.loads((REPO / "llm" / "prompts" / "visits_128.json")
                         .read_text())
    test_prompts = [prompts[i] for i in consts["test_prompts"]]
    env = sm.base_env(tmax, "hip", work, snapshot, False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    ids = [_encode(tok, p) for p in test_prompts]

    ensure_artifact(work, S=S)
    ref = []
    probe = LogitsProbe(work, env, S=S)
    try:
        ref = [probe.logits(i) for i in ids]
    finally:
        probe.close()

    out = {"layer": layer, "rank": consts["rank"],
           "test_prompts": len(test_prompts), "modes": {}}
    for mode in modes:
        _write_consts(work, consts, mode)
        run_dir = ensure_edited(work, mode, consts, S=S, rebuild=True)
        man = json.load(open(run_dir / "model.manifest.json"))
        got = []
        lg = _Logits(work, run_dir, man, work / f"prefill{S}_io", env, S=S)
        try:
            got = [lg.logits(i) for i in ids]
        finally:
            lg.close()
        rows = [_cmp(a, b) for a, b in zip(ref, got)]
        out["modes"][mode] = {
            "top1": sum(r["top1"] for r in rows) / len(rows),
            "top5": sum(r["top5"] for r in rows) / len(rows),
            "kl": sum(r["kl"] for r in rows) / len(rows),
            "max_abs": max(r["max_abs"] for r in rows),
        }
    return out


def profile(work_i, work_b, snapshot, acts_i_path, acts_b_path, layers,
            rank=256, S=1024, tmax=4096, train_frac=0.7, seed=0, ridge=1e-3):
    """2x2 at every layer: each model with its own frame and the other's."""
    work_i, work_b, snapshot = Path(work_i), Path(work_b), Path(snapshot)
    acts_i = np.load(acts_i_path)
    acts_b = np.load(acts_b_path)
    first = fit_constants(acts_i, layers[0], rank, train_frac, seed, ridge,
                          need_store=False)
    prompts = json.loads((REPO / "llm" / "prompts" / "visits_128.json")
                         .read_text())
    test_prompts = [prompts[i] for i in first["test_prompts"]]
    env_i = sm.base_env(tmax, "hip", work_i, snapshot, False)
    env_b = sm.base_env(tmax, "hip", work_b, snapshot, False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    ids = [_encode(tok, p) for p in test_prompts]

    refs = {}
    for tag, work, env in (("instruct", work_i, env_i), ("base", work_b, env_b)):
        ensure_artifact(work, S=S)
        pr = LogitsProbe(work, env, S=S)
        try:
            refs[tag] = [pr.logits(x) for x in ids]
        finally:
            pr.close()

    out = {"layers": list(layers), "rank": rank,
           "test_prompts": len(test_prompts), "cells": []}
    for L in layers:
        ci = fit_constants(acts_i, L, rank, train_frac, seed, ridge,
                           need_store=False)
        cb = fit_constants(acts_b, L, rank, train_frac, seed, ridge,
                           need_store=False)
        ci_x = fit_constants(acts_i, L, rank, train_frac, seed, ridge,
                             frame_acts=acts_b, need_store=False)
        cb_x = fit_constants(acts_b, L, rank, train_frac, seed, ridge,
                             frame_acts=acts_i, need_store=False)
        cells = [("instruct", "own", work_i, ci, env_i, "instruct"),
                 ("instruct", "base", work_i, ci_x, env_i, "instruct"),
                 ("base", "own", work_b, cb, env_b, "base"),
                 ("base", "instruct", work_b, cb_x, env_b, "base")]
        for model, frame, work, consts, env, reftag in cells:
            _write_consts(work, consts, "frame")
            run_dir = ensure_edited(work, "frame", consts, S=S, rebuild=True)
            man = json.load(open(run_dir / "model.manifest.json"))
            lg = _Logits(work, run_dir, man, work / f"prefill{S}_io", env, S=S)
            try:
                got = [lg.logits(x) for x in ids]
            finally:
                lg.close()
            rows = [_cmp(a, b) for a, b in zip(refs[reftag], got)]
            cell = {"L": L, "model": model, "frame": frame,
                    "top1": sum(r["top1"] for r in rows) / len(rows),
                    "top5": sum(r["top5"] for r in rows) / len(rows),
                    "kl": sum(r["kl"] for r in rows) / len(rows),
                    "max_abs": max(r["max_abs"] for r in rows)}
            out["cells"].append(cell)
            print(f"L{L} {model}+{frame}: top1={cell['top1']:.2f} "
                  f"kl={cell['kl']:.3e}", flush=True)
    return out


def _summary_profile(rec):
    print(f"2x2 by layer  rank={rec['rank']}  "
          f"test prompts={rec['test_prompts']}")
    print(f"  {'L':>3} {'i+own':>7} {'i+base':>7} {'b+own':>7} "
          f"{'b+instr':>8}   (top-1)")
    by = {}
    for c in rec["cells"]:
        by.setdefault(c["L"], {})[(c["model"], c["frame"])] = c["top1"]
    for L in rec["layers"]:
        d = by[L]
        print(f"  {L:3d} {d[('instruct','own')]:7.2f} "
              f"{d[('instruct','base')]:7.2f} {d[('base','own')]:7.2f} "
              f"{d[('base','instruct')]:8.2f}")


def _summary(rec):
    print(f"L{rec['layer']} write replacement  rank={rec['rank']}  "
          f"test prompts={rec['test_prompts']}")
    print(f"  {'mode':>7} {'top1':>7} {'top5':>7} {'KL(ref||x)':>12} {'max_abs':>9}")
    for m, x in rec["modes"].items():
        print(f"  {m:>7} {x['top1']:7.2f} {x['top5']:7.2f} "
              f"{x['kl']:12.3e} {x['max_abs']:9.3e}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work")
    ap.add_argument("--snap", required=True)
    ap.add_argument("--acts", required=True)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--modes", default="zero,frame,store")
    ap.add_argument("--frame-acts", default="",
                    help="npz to fit the frame from (cross-checkpoint)")
    ap.add_argument("--store-acts", default="",
                    help="npz to fit the store from (cross-checkpoint)")
    ap.add_argument("--work-b", default="",
                    help="second work dir; enables the 2x2 layer profile")
    ap.add_argument("--acts-b", default="", help="second acts npz (for profile)")
    ap.add_argument("--layers", default="14,15,16,17,18,19")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.work_b:
        layers = [int(x) for x in a.layers.split(",") if x.strip()]
        rec = profile(a.work, a.work_b, a.snap, a.acts, a.acts_b, layers,
                      rank=a.rank)
        print(json.dumps(rec, indent=1) if a.json else "", end="")
        if not a.json:
            _summary_profile(rec)
        return 0
    rec = run(a.work, a.snap, a.acts, layer=a.layer, rank=a.rank,
              modes=[m.strip() for m in a.modes.split(",") if m.strip()],
              frame_acts_path=(a.frame_acts or None),
              store_acts_path=(a.store_acts or None))
    print(json.dumps(rec, indent=1) if a.json else "", end="")
    if not a.json:
        _summary(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
