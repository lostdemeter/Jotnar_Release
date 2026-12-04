#!/usr/bin/env python3
"""Exact T2 audit at the p7 near-tie.

Feeds the f32 gold prefix (prompt + gold[:32] = 37 tokens) to the exact T2
prefill chain and to the f32 model, then compares the next-token argmax:
  f32 gold vs exact T2 vs fp16 full-forward.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

SNAP = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2-7B-Instruct/snapshots/"
    "f2826a00ceef68f0f2b946d945ecc0477ce4450c"
)
PHI = (1 + 5 ** 0.5) / 2
BIAS, K, MB, NLVL = 32768, 512, 30, 65536
H, V = 3584, 152064
CACHE = "/tmp/opencode/qwen_cache"
BIAS37 = "/tmp/opencode/qwen_cache_s37bias"
HEADP = "/tmp/opencode/qwen_cache/head"
D = "/tmp/opencode/prefix_audit"
ATTN = {"WQ", "BQ", "WK", "BK", "WV", "BV", "WO", "LN1", "LN2"}
BIASES = {"BQ", "BK", "BV"}
MLP = {"WGATE", "WUP", "WDOWN"}


def enc(name, vals, d):
    flat = np.asarray(vals, np.float64).reshape(-1)
    a = np.abs(flat); z = (a == 0).astype(np.uint8)
    e = np.clip(np.round(K * np.log(a + 1e-15) / np.log(PHI)).astype(np.int64) + BIAS, 0, NLVL - 1)
    base = PHI ** ((e - BIAS) / K)
    m = np.clip(np.round((a / base - 1.0) * (1 << MB)).astype(np.int64), -(1 << MB), (1 << MB) - 1)
    s = np.where(flat >= 0, 1, -1).astype(np.int8); s[z != 0] = 1; e[z != 0] = BIAS; m[z != 0] = 0
    s.tofile(os.path.join(d, f"{name}.s.bin"))
    e.astype(np.uint16).tofile(os.path.join(d, f"{name}.e.bin"))
    m.astype(np.int32).tofile(os.path.join(d, f"{name}.m.bin"))
    z.tofile(os.path.join(d, f"{name}.z.bin"))


def dec(d, name, shape):
    s = np.fromfile(os.path.join(d, f"out_{name}.s.bin"), np.int8)
    e = np.fromfile(os.path.join(d, f"out_{name}.e.bin"), np.int32)
    m = np.fromfile(os.path.join(d, f"out_{name}.m.bin"), np.int32)
    z = np.fromfile(os.path.join(d, f"out_{name}.z.bin"), np.uint8)
    v = s.astype(np.float64) * PHI ** ((e.astype(np.int64) - BIAS) / K) * (1.0 + m.astype(np.float64) / (2 ** MB))
    return np.where(z != 0, 0.0, v).reshape(shape)


def run(exe, man, dirs, out):
    argv = [exe]
    for name in man["inputs"]:
        d = dirs[name]
        if name == "POS":
            argv.append(os.path.join(d, "POS.bin"))
        else:
            for p in ("s", "e", "m", "z"):
                argv.append(os.path.join(d, f"{name}.{p}.bin"))
    for name in man["outputs"]:
        for p in ("s", "e", "m", "z"):
            argv.append(os.path.join(out, f"out_{name}.{p}.bin"))
    r = subprocess_run(argv)
    if r != 0:
        raise RuntimeError(f"{exe} rc={r}")


def subprocess_run(argv):
    import subprocess
    r = subprocess.run(argv, capture_output=True)
    if r.returncode != 0:
        print(r.stderr.decode("utf-8", "replace")[:400], flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", default="p7")
    ap.add_argument("--prefix-len", type=int, default=32)
    ap.add_argument("--out", default="/tmp/opencode/jobs/audit/p7_prefix37.json")
    ap.add_argument("--no-f32", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(32)

    drift = json.load(open("/tmp/opencode/jobs/drift/drift128.json"))
    res = drift["results"][a.pid]
    gold, full = res["gold"], res["full"]
    meta = json.load(open(f"/tmp/opencode/prompts/{a.pid}/meta.json"))
    ids = list(meta["ids"]) + list(gold[:a.prefix_len])
    S = len(ids)
    gold_next = int(gold[a.prefix_len])
    full_next = int(full[a.prefix_len])
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    print(f"{a.pid}: prefix {S} tokens; gold_next={gold_next} "
          f"({tok.decode([gold_next])!r}); fp16_full_next={full_next} "
          f"({tok.decode([full_next])!r})", flush=True)

    f32_out = None
    if not a.no_f32:
        print("loading f32 for the prefix logits ...", flush=True)
        f32 = AutoModelForCausalLM.from_pretrained(
            SNAP, dtype=torch.float32, local_files_only=True)
        f32.eval()
        with torch.no_grad():
            lg = f32(torch.tensor([ids])).logits[0, -1].float()
        top = torch.topk(lg, 5)
        f32_out = dict(top1=int(top.indices[0]),
                       top5=[dict(id=int(i), text=tok.decode([int(i)]),
                                  logit=round(float(v), 4))
                             for v, i in zip(top.values, top.indices)],
                       margin=round(float(top.values[0] - top.values[1]), 4))
        print("f32 prefix top1", f32_out["top1"], tok.decode([f32_out["top1"]]),
              "margin", f32_out["margin"], "top5", f32_out["top5"], flush=True)
        del f32

    # ---- exact T2 chain over the prefix ----
    WMAP = json.load(open("/tmp/opencode/qwen_full/weight_map.json"))
    with safe_open(os.path.join(SNAP, WMAP["model.embed_tokens.weight"]), framework="pt") as f:
        EMB = f.get_tensor("model.embed_tokens.weight").float().numpy()
    X = EMB[ids].astype(np.float32)
    os.makedirs(D, exist_ok=True)
    os.makedirs(os.path.join(D, "mlp"), exist_ok=True)
    os.makedirs(os.path.join(D, "head"), exist_ok=True)
    enc("X", X, D)
    enc("MASK", np.where(np.triu(np.ones((S, S)), 1) > 0, -60.0, 0.0), D)
    np.arange(S, dtype=np.int64).tofile(os.path.join(D, "POS.bin"))
    att_man = json.load(open("/tmp/opencode/build_prefill_attn_t37/prefill_attn_t37.manifest.json"))
    mlp_man = json.load(open("/tmp/opencode/build_mlp_b37/mlp_b37.manifest.json"))
    h1_man = json.load(open("/tmp/opencode/build_head_s1/head_s1.manifest.json"))
    exe_att = "/tmp/opencode/build_prefill_attn_t37/prefill_attn_t37"
    exe_mlp = "/tmp/opencode/build_mlp_b37/mlp_b37"
    exe_h = "/tmp/opencode/build_head_s1/head_s1"
    t0 = time.time()
    for i in range(28):
        enc("X", X, D)
        dirs = {}
        for n in att_man["inputs"]:
            if n in BIASES:
                dirs[n] = os.path.join(BIAS37, f"layer{i}")
            elif n in ATTN:
                dirs[n] = os.path.join(CACHE, f"layer{i}")
            else:
                dirs[n] = D
        run(exe_att, att_man, dirs, D)
        for name in ("RES", "N2"):
            for p in ("s", "e", "m", "z"):
                os.replace(os.path.join(D, f"out_{name}.{p}.bin"),
                           os.path.join(D, "mlp", f"{name}.{p}.bin"))
        dirs = {n: (os.path.join(CACHE, f"layer{i}") if n in MLP
                    else os.path.join(D, "mlp")) for n in mlp_man["inputs"]}
        run(exe_mlp, mlp_man, dirs, os.path.join(D, "mlp"))
        X = dec(os.path.join(D, "mlp"), "OUT", (S, H))
        if i % 4 == 3:
            print(f"  exact layer {i+1}/28 ({time.time()-t0:.1f}s)", flush=True)
    enc("X", X[-1:], os.path.join(D, "head"))
    dirs = {n: (os.path.join(D, "head") if n == "X" else HEADP)
            for n in h1_man["inputs"]}
    run(exe_h, h1_man, dirs, os.path.join(D, "head"))
    lg = dec(os.path.join(D, "head"), "LOGITS", (1, V))[0]
    top = np.argsort(lg)[-5:][::-1]
    exact_out = dict(top1=int(top[0]),
                     top5=[dict(id=int(i), text=tok.decode([int(i)]),
                                logit=float(lg[i])) for i in top],
                     margin=float(lg[top[0]] - lg[top[1]]))
    print(f"exact T2 top1 {exact_out['top1']} {tok.decode([exact_out['top1']])!r} "
          f"margin {exact_out['margin']:.4f}", flush=True)
    print("exact top5", exact_out["top5"], flush=True)

    man = dict(job="exact-prefix-audit", pid=a.pid, prefix_len=a.prefix_len,
               prefix_tokens=S, gold_next=gold_next, full_next=full_next,
               exact=exact_out, f32=f32_out,
               exact_matches_gold=exact_out["top1"] == gold_next,
               exact_matches_full=exact_out["top1"] == full_next,
               elapsed_s=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(man, open(a.out, "w"), indent=1)
    print("VERDICT", "exact==gold" if man["exact_matches_gold"] else "exact!=gold",
          "wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
