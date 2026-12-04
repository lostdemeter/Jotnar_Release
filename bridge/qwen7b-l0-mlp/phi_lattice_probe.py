#!/usr/bin/env python3
"""Phi-lattice probe on Qwen2 weights and activations.

Measurement, not a certificate. Encodes samples with the T2/phi form

    sign * phi^((e - BIAS)/K) * (1 + m / 2^M)

and measures:
  1. closure under x -> phi*x and x -> x/phi (level shift + mantissa),
  2. fit against other bases at matched lattice spacing.

The encoder is self-checked against the trusted jotnar_t2_encode on four
values. The sample is small; this is an empirical probe, not a proof.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from precision_probe import SNAP  # noqa

PHI = (1 + 5 ** 0.5) / 2
K = 512
BIAS = 32768
MB = 30
BASES = {"phi": PHI, "e": math.e, "silver": 1 + 2 ** 0.5,
         "2": 2.0, "10": 10.0}
KNOWN = [(1.0, 1, 32768, 0),
         (20.3549, 1, 35974, 116573),
         (0.001, 1, 25418, 285694),
         (-3.5, -1, 34101, -85399)]


def encode(vals, base=PHI, k=K, bias=BIAS, mb=MB):
    x = np.asarray(vals, dtype=np.float64).reshape(-1)
    a = np.abs(x)
    z = (a == 0)
    nz = ~z
    e = np.full(a.shape, bias, dtype=np.int64)
    if nz.any():
        e[nz] = np.round(k * np.log(a[nz]) / np.log(base)).astype(np.int64) + bias
    e = np.clip(e, 0, 65535)
    b = np.zeros_like(a)
    if nz.any():
        b[nz] = base ** ((e[nz].astype(np.float64) - bias) / k)
    m = np.zeros(a.shape, dtype=np.int64)
    if nz.any():
        m[nz] = np.round((a[nz] / b[nz] - 1.0) * (1 << mb)).astype(np.int64)
    m = np.clip(m, -(1 << mb), (1 << mb) - 1)
    s = np.where(x >= 0, 1, -1).astype(np.int8)
    s[z] = 1
    xq = s.astype(np.float64) * b * (1.0 + m.astype(np.float64) / (1 << mb))
    return dict(x=x, s=s, e=e, m=m, z=z.astype(np.uint8), xq=xq, b=b)


def self_check():
    for x, s, e, m in KNOWN:
        r = encode([x])
        ok = (int(r["s"][0]) == s and int(r["e"][0]) == e
              and int(r["m"][0]) == m)
        if not ok:
            raise SystemExit(f"encoder self-check failed at {x}: {r}")
    print("encoder self-check: OK (matches jotnar_t2_encode on 4 values)")


def sample(values, n, seed):
    a = np.asarray(values).reshape(-1)
    a = a[np.isfinite(a)]
    if len(a) <= n:
        return a.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(a), size=n, replace=False)
    return a[idx].astype(np.float64)


def base_metrics(vals, base, mb=0):
    kb = K if abs(base - PHI) < 1e-12 else max(
        16, round(K * math.log(base) / math.log(PHI)))
    r = encode(vals, base=base, k=kb, mb=mb)
    x, xq, b = r["x"], r["xq"], r["b"]
    nz = x != 0
    rel = np.abs(x[nz] - xq[nz]) / np.abs(x[nz])
    res = np.abs(x[nz]) / b[nz] - 1.0
    hist, _ = np.histogram(res, bins=64)
    p = hist / hist.sum()
    ent = -float(np.sum(p[p > 0] * np.log2(p[p > 0])))
    e = r["e"][nz]
    hist2, _ = np.histogram(e, bins=min(64, max(2, len(np.unique(e)))))
    p2 = hist2 / hist2.sum()
    ent2 = -float(np.sum(p2[p2 > 0] * np.log2(p2[p2 > 0])))
    return dict(base=round(base, 6), K=kb, m_bits=mb, n=int(nz.sum()),
                zeros=int((~nz).sum()),
                mean_rel=float(rel.mean()),
                p95_rel=float(np.percentile(rel, 95)),
                max_rel=float(rel.max()),
                residual_std=float(res.std()),
                residual_entropy_bits=ent,
                level_entropy_bits=ent2)


def closure(vals, direction):
    r = encode(vals)
    mask = (r["xq"] != 0) & (r["e"] > K) & (r["e"] < 65535 - K)
    y = r["xq"][mask] * (PHI if direction > 0 else 1.0 / PHI)
    r2 = encode(y)
    level = (r2["e"] == r["e"][mask] + K * direction)
    mant = (r2["m"] == r["m"][mask])
    within = (np.abs(r2["m"] - r["m"][mask]) <= 1)
    return dict(n=int(mask.sum()),
                level_exact=float(level.mean()),
                mantissa_exact=float(mant.mean()),
                mantissa_within1=float(within.mean()))


def weight_sample(tensor, n, seed):
    flat = tensor.detach().reshape(-1)
    g = torch.Generator(device=flat.device).manual_seed(seed)
    idx = torch.randperm(flat.numel(), device=flat.device,
                         generator=g)[:min(n, flat.numel())]
    return flat[idx].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--out", default="/tmp/opencode/jobs/phi_probe/results.json")
    a = ap.parse_args()
    self_check()

    print("loading Qwen2 fp16 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        SNAP, dtype=torch.float16, device_map="cuda", local_files_only=True)
    model.eval()

    layers = model.model.layers
    w_samples = {
        "w_q0": weight_sample(layers[0].self_attn.q_proj.weight, a.n, 0),
        "w_down13": weight_sample(layers[13].mlp.down_proj.weight, a.n, 1),
        "w_o27": weight_sample(layers[27].self_attn.o_proj.weight, a.n, 2),
    }
    w_samples["w_mix"] = np.concatenate([
        weight_sample(layers[i].self_attn.q_proj.weight, 1024, 10 + i)
        for i in (0, 7, 14, 21, 27)])

    enc = tok("The capital of France is", return_tensors="pt")
    with torch.no_grad():
        out = model(enc["input_ids"].cuda(), output_hidden_states=True)
    act = []
    for layer in (0, 7, 14, 21, 28):
        h = out.hidden_states[layer][0, -1].float().cpu().numpy()
        act.append(sample(h, 1024, 20 + layer))
    a_samples = {"act_mix": np.concatenate(act)}

    samples = {**w_samples, **a_samples}
    results = {}
    print(f"\n{'source':10} {'base':7} {'m':>2} {'n':>5} {'mean_rel':>10} "
          f"{'p95_rel':>10} {'res_std':>9} {'res_H':>7} {'lvl_H':>7}")
    for name, vals in samples.items():
        rows = [base_metrics(vals, b) for b in BASES.values()]
        results[name] = dict(
            n=len(vals), zeros=int((vals == 0).sum()), bases=rows,
            closure_plus=closure(vals, +1),
            closure_minus=closure(vals, -1))
        for r in rows:
            print(f"{name:10} {r['base']:<7} {r['m_bits']:2d} {r['n']:5d} "
                  f"{r['mean_rel']:10.2e} {r['p95_rel']:10.2e} "
                  f"{r['residual_std']:9.2e} "
                  f"{r['residual_entropy_bits']:7.3f} "
                  f"{r['level_entropy_bits']:7.3f}")
        best = min(rows, key=lambda r: r["mean_rel"])
        print(f"  -> lowest mean rel error: base {best['base']}")
        cp, cm = results[name]["closure_plus"], results[name]["closure_minus"]
        print(f"  closure x*phi: level {cp['level_exact']:.4f} "
              f"mant {cp['mantissa_exact']:.4f} "
              f"(within1 {cp['mantissa_within1']:.4f}, n={cp['n']})")
        print(f"  closure x/phi: level {cm['level_exact']:.4f} "
              f"mant {cm['mantissa_exact']:.4f} "
              f"(within1 {cm['mantissa_within1']:.4f}, n={cm['n']})")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)

    print("\nsummary (best base by mean relative error):")
    for name in samples:
        best = min(results[name]["bases"], key=lambda r: r["mean_rel"])
        print(f"  {name:10} -> {best['base']} "
              f"(mean {best['mean_rel']:.2e})")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
