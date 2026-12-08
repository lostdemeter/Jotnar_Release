#!/usr/bin/env python3
"""Delta-W rank-1 contract: exact threads, then a measured effect.

    from model_threads import contract, effect_sweep
    c = contract(base_work, inst_work, "L14_WQKV.f16")
    e = effect_sweep(base_work, inst_work, out_work, "L14_WQKV.f16",
                     ks=[0,8,32,128,"full"], snapshot=SNAP)

The object is a task vector at one stream:

    ΔW = W_instruct − W_base = Σ_i s_i u_i v_iᵀ

The contract is algebraic and exact where it can be:

  1. k=0 is the base, byte-for-byte (f16).
  2. add/remove is by recomputation, not floating subtraction; the empty set
     is the base.
  3. the full set recomposes ΔW to f64 precision (relative Frobenius error).
  4. the full set cast to f16 is compared with the instruct bytes: equality is
     *measured*, not assumed. A mismatch is a gap, not a failure of the SVD.
  5. the spectrum is reported: how many threads carry 99 % / 99.9 % of the
     energy. Rank is the cost.

The effect is measured, not certified: apply the first k threads to the stream,
restart the logits probe, and compare with base and instruct (KL, top-1,
top-5). The stream is restored and verified afterwards.

CLI:

    python llm/tools/model_threads.py --a BASE --b INSTRUCT --stream L14_WQKV.f16
        [--out WORK --snap SNAP --ks 0,8,32,128,full --prompts FILE]
        [--contract-only] [--json]
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import setup_model as sm
from model_logits import LogitsProbe, _encode, ensure_artifact
from model_merge import weight_files

DEFAULT_PROMPTS = [
    "The capital of France is",
    "The quick brown fox jumps over",
    "1, 2, 3, 4, 5,",
    "def fibonacci(n):",
    "The chemical symbol for water is",
    "In 1492, Columbus sailed",
    "The opposite of hot is",
    "Once upon a time",
]


def _load_prompts(path):
    if not path:
        return DEFAULT_PROMPTS
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("prompts") or []
    return [(x["prompt"] if isinstance(x, dict) else str(x)) for x in d] \
        or DEFAULT_PROMPTS


def _shape(work, name):
    man = json.load(open(Path(work) / "runs" / "agent-jotnar"
                         / "model.manifest.json"))
    stem = Path(name).stem
    sh = man["shapes"].get(stem)
    if sh is None:
        raise SystemExit(f"{stem} not in the decode manifest")
    return tuple(int(x) for x in sh)


def _load(work, name, shape):
    a = np.fromfile(Path(work) / "decode_io" / name, dtype=np.float16)
    if a.size != int(np.prod(shape)):
        raise SystemExit(f"{name}: {a.size} != {shape}")
    return a.reshape(shape)


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decompose(base_work, inst_work, name):
    shape = _shape(base_work, name)
    A = _load(base_work, name, shape).astype(np.float64)
    B = _load(inst_work, name, shape).astype(np.float64)
    D = B - A
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    return {"shape": shape, "A": A, "B": B, "D": D,
            "U": U, "s": s, "Vt": Vt}


def _recon(A, U, s, Vt, k):
    if k <= 0:
        return A.copy()
    return A + (U[:, :k] * s[:k]) @ Vt[:k, :]


def contract(base_work, inst_work, name):
    d = decompose(base_work, inst_work, name)
    A, B, D, U, s, Vt = d["A"], d["B"], d["D"], d["U"], d["s"], d["Vt"]
    r = len(s)
    rec_full = _recon(A, U, s, Vt, r)
    rel = float(np.linalg.norm(D - (rec_full - A)) / np.linalg.norm(D))
    # naive add-then-subtract (reported as a gap, not a contract failure)
    M = A.copy()
    for i in range(r):
        M = M + s[i] * np.outer(U[:, i], Vt[i, :])
    for i in range(r):
        M = M - s[i] * np.outer(U[:, i], Vt[i, :])
    naive_exact = bool(np.array_equal(M, A))
    energy = np.cumsum(s * s) / np.sum(s * s)
    return {
        "stream": name, "shape": list(d["shape"]), "rank": r,
        "params": int(np.prod(d["shape"])),
        "sigma_max": float(s[0]) if r else 0.0,
        "sigma_min": float(s[-1]) if r else 0.0,
        "energy_top8": float(energy[7]) if r >= 8 else float(energy[-1]),
        "energy_top32": float(energy[31]) if r >= 32 else float(energy[-1]),
        "k99": int(np.searchsorted(energy, 0.99) + 1),
        "k999": int(np.searchsorted(energy, 0.999) + 1),
        "checks": {
            "k0_bytes_equal_base": bool(np.array_equal(
                _recon(A, U, s, Vt, 0).astype(np.float16).tobytes(),
                A.astype(np.float16).tobytes())),
            "empty_set_is_base": bool(np.array_equal(
                _recon(A, U, s, Vt, 0), A)),
            "full_recompose_rel_err": rel,
            "full_recompose_le_1e12": bool(rel <= 1e-12),
            "full_f16_equal_instruct": bool(np.array_equal(
                _recon(A, U, s, Vt, r).astype(np.float16).tobytes(),
                B.astype(np.float16).tobytes())),
            "naive_add_subtract_exact": naive_exact,
        },
        "ok": bool(rel <= 1e-12),
        "_d": d,
    }


def _softmax(x):
    z = np.asarray(x, dtype=np.float64)
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def _compare(parent, cur, tok, topk):
    p = np.asarray(parent, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    kp = np.argsort(p)[-topk:][::-1]
    kc = np.argsort(c)[-topk:][::-1]
    pp, pc = _softmax(p), _softmax(c)
    return {
        "top1_match": bool(kp[0] == kc[0]),
        "top1_parent": tok.decode([int(kp[0])]),
        "top1_cur": tok.decode([int(kc[0])]),
        "topk_overlap": len(set(map(int, kp)) & set(map(int, kc))) / topk,
        "max_abs": float(np.abs(p - c).max()),
        "mean_abs": float(np.abs(p - c).mean()),
        "kl_parent_cur": float(np.sum(pp * np.log((pp + 1e-12)
                                                  / (pc + 1e-12)))),
    }


def _measure(work, ids, env, S=1024):
    ensure_artifact(work, S=S)
    probe = LogitsProbe(work, env, S=S)
    try:
        return [probe.logits(i) for i in ids]
    finally:
        probe.close()


def _assert_base(out, base_work, target_name):
    """The out dir must equal base on every stream except the one we edit."""
    base, out = Path(base_work), Path(out)
    for p in weight_files(base):
        if p.name == target_name:
            continue
        rel = p.relative_to(base)
        q = out / rel
        if not q.exists() or q.read_bytes() != p.read_bytes():
            raise SystemExit(
                f"out is not base at {rel}; rebase with model_merge first")
    if (base / "embed_f32.npy").read_bytes() != \
            (out / "embed_f32.npy").read_bytes():
        raise SystemExit("out embed is not base; rebase first")


def effect_sweep(base_work, inst_work, out_work, name, ks, snapshot,
                 prompts=None, topk=5, S=1024):
    base_work, inst_work, out = (Path(base_work), Path(inst_work),
                                 Path(out_work))
    _assert_base(out, base_work, name)
    c = contract(base_work, inst_work, name)
    d = c.pop("_d")
    A, B, U, s, Vt = d["A"], d["B"], d["U"], d["s"], d["Vt"]
    r = len(s)
    resolved = [r if k == "full" else int(k) for k in ks]
    target = out / "decode_io" / name
    if not target.exists():
        raise SystemExit(f"missing {target}; build the out work dir first")
    orig = target.read_bytes()
    orig_sha = _sha(target)
    out_man = json.load(open(out / "manifest.json"))
    tmax = int(out_man.get("tmax", 4096))
    env = sm.base_env(tmax, "hip", out, snapshot, False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    ids = [_encode(tok, p) for p in (prompts or DEFAULT_PROMPTS)]

    base = _measure(base_work, ids, env, S=S)
    inst = _measure(inst_work, ids, env, S=S)
    rows = []
    try:
        for k in resolved:
            W = _recon(A, U, s, Vt, k).astype(np.float16)
            W.tofile(target)
            cur = _measure(out, ids, env, S=S)
            cb = [_compare(p, q, tok, topk) for p, q in zip(base, cur)]
            ci = [_compare(p, q, tok, topk) for p, q in zip(inst, cur)]
            rows.append({
                "k": k,
                "kl_base": sum(x["kl_parent_cur"] for x in cb) / len(cb),
                "kl_instr": sum(x["kl_parent_cur"] for x in ci) / len(ci),
                "top1_base": sum(1 for x in cb if x["top1_match"]) / len(cb),
                "top1_instr": sum(1 for x in ci if x["top1_match"]) / len(ci),
                "top5_base": sum(x["topk_overlap"] for x in cb) / len(cb),
                "top5_instr": sum(x["topk_overlap"] for x in ci) / len(ci),
                "mean_abs_base": sum(x["mean_abs"] for x in cb) / len(cb),
                "mean_abs_instr": sum(x["mean_abs"] for x in ci) / len(ci),
            })
    finally:
        target.write_bytes(orig)
        if _sha(target) != orig_sha:
            raise SystemExit(f"restore hash mismatch: {target}")
    return {"base": str(base_work), "inst": str(inst_work),
            "out": str(out), "contract": c, "ks": resolved,
            "table": rows, "restored": True, "ok": c["ok"]}


def _summary(rec):
    c = rec["contract"]
    print(f"stream {c['stream']}  shape={c['shape']}  rank={c['rank']}  "
          f"params={c['params']:,}")
    print(f"sigma  {c['sigma_max']:.4g} .. {c['sigma_min']:.4g}  "
          f"energy top8={c['energy_top8']:.4f} top32={c['energy_top32']:.4f}  "
          f"k99={c['k99']} k999={c['k999']}")
    for k, v in c["checks"].items():
        print(f"  {k}: {v}")
    if "table" not in rec:
        print(f"contract {'ok' if c['ok'] else 'FAILED'}")
        return
    print(f"{'k':>5} {'KL(base)':>10} {'KL(instr)':>10} "
          f"{'top1_b':>7} {'top1_i':>7} {'top5_b':>7} {'top5_i':>7}")
    for r in rec["table"]:
        print(f"{r['k']:5d} {r['kl_base']:10.3e} {r['kl_instr']:10.3e} "
              f"{r['top1_base']:7.2f} {r['top1_instr']:7.2f} "
              f"{r['top5_base']:7.2f} {r['top5_instr']:7.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True, help="base work dir")
    ap.add_argument("--b", required=True, help="instruct work dir")
    ap.add_argument("--stream", default="L14_WQKV.f16")
    ap.add_argument("--out", default="", help="work dir to apply into")
    ap.add_argument("--snap", default="")
    ap.add_argument("--ks", default="0,8,32,128,full")
    ap.add_argument("--prompts", default="")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--contract-only", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.contract_only or not a.out:
        c = contract(a.a, a.b, a.stream)
        c.pop("_d", None)
        rec = {"contract": c}
    else:
        if not a.snap:
            ap.error("--snap is required for the effect sweep")
        ks = [x.strip() for x in a.ks.split(",") if x.strip()]
        ks = [x if x == "full" else int(x) for x in ks]
        rec = effect_sweep(a.a, a.b, a.out, a.stream, ks, a.snap,
                           prompts=_load_prompts(a.prompts), topk=a.topk)
    rec.pop("_d", None)
    print(json.dumps(rec, indent=1, default=str) if a.json else "", end="")
    if not a.json:
        _summary(rec)
    return 0 if rec.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
