#!/usr/bin/env python3
"""Canonical, fusion-independent layer graph for a converted model.

    from model_graph import load_graph, diff
    g = load_graph("/work/dir")          # or a model path
    print(g["graph_hash"])
    d = diff(load_graph(a), load_graph(b))

The generated listings are specialized: the 7B decode is a 300-line fused
graph, the unfused decode is 748 lines, prefill carries a fixed S. Those are
deployment artifacts. This module emits the *architecture* they instantiate:
one canonical layer template (unfused, sequence length 1), its stream shapes,
the constants, and a hash over all of it.

Two checkpoints of the same architecture have the same graph hash; the model
is the weights. A graph diff therefore answers architectural questions, not
capability ones.

CLI:

    python llm/tools/model_graph.py TARGET [--diff OTHER] [--json]

TARGET is a work dir (manifest.json) or a model path (.gguf / snapshot).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from model_probe import plan, probe


def _sig_facts(sig):
    """Bias/tied are encoded in the signature; recover them for old manifests."""
    out = {}
    if ":tied" in sig:
        out["tied"] = True
    elif ":untied" in sig:
        out["tied"] = False
    if ":bias" in sig:
        out["attn_bias"] = True
    elif ":nobias" in sig:
        out["attn_bias"] = False
    return out


def _facts_from_work(work):
    work = Path(work)
    man = json.load(open(work / "manifest.json"))
    g = dict(man)
    sig = man.get("geometry_sig") or ""
    g.update(_sig_facts(sig))
    # plan.json (model_convert) carries the full probe, including tied/bias.
    pj = work / "plan.json"
    if pj.exists():
        try:
            pg = json.load(open(pj))["probe"]["geometry"]
            for k in ("tied", "attn_bias"):
                if pg.get(k) is not None:
                    g[k] = pg[k]
            sig = sig or json.load(open(pj))["probe"].get("geometry_sig", "")
        except Exception:
            pass
    return g, man.get("arch") or g.get("arch") or "", sig


def _facts_from_model(target):
    p = probe(str(target))
    q = plan(p, "hip")
    return p["geometry"], p["arch"], p.get("geometry_sig") or "", q


def load_graph(target):
    """Return the canonical graph for a work dir or a model path."""
    p = Path(target)
    plan_obj = None
    if p.is_dir() and (p / "manifest.json").exists():
        g, arch, sig = _facts_from_work(p)
        kv_dtype = "f16" if int(g.get("head_dim", 0)) == 128 else "f32"
    else:
        g, arch, sig, plan_obj = _facts_from_model(p)
        kv_dtype = (plan_obj.get("kv") or {}).get("dtype", "f16")
    H = int(g["hidden"])
    nh = int(g["n_head"])
    nkv = int(g["n_kv"])
    hd = int(g["head_dim"])
    I = int(g["intermediate"])
    V = int(g["vocab"])
    L = int(g["layers"])
    T = int(g.get("tmax", 4096))
    W = (nh + 2 * nkv) * hd
    kv = nkv * hd
    bias = bool(g.get("attn_bias"))
    tied = g.get("tied")

    def op(out, name, args, shape):
        return {"out": out, "op": name, "args": args, "shape": shape}

    qkv = "QKVb" if bias else "QKV"
    tpl = [
        op("N1", "RMSNORM", ["X", "LN1"], [1, H]),
        op("QKV", "MATMUL_F16", ["N1", "WQKV"], [1, W]),
    ]
    if bias:
        tpl.append(op("QKVb", "ADD", ["QKV", "BQKV"], [1, W]))
    tpl += [
        op("Q", "SLICE", [qkv, 1, 0, nh * hd], [1, nh * hd]),
        op("K", "SLICE", [qkv, 1, nh * hd, (nh + nkv) * hd], [1, nkv * hd]),
        op("V", "SLICE", [qkv, 1, (nh + nkv) * hd, W], [1, nkv * hd]),
        op("QROT", "ROPE", ["Q", "POS", nh, hd], [1, nh * hd]),
        op("KROT", "ROPE", ["K", "POS", nkv, hd], [1, nkv * hd]),
        op("A", "QWEN_ATTN_KV",
           ["QROT", "KROT", "V", "KC", "VC", "LEN", nh, nkv, hd],
           [1, nh * hd]),
        op("O", "MATMUL_F16", ["A", "WO"], [1, H]),
        op("RES", "ADD", ["X", "O"], [1, H]),
        op("N2", "RMSNORM", ["RES", "LN2"], [1, H]),
        op("GU", "MATMUL_F16", ["N2", "WGU"], [1, 2 * I]),
        op("M", "SWIGLU", ["GU", I], [1, I]),
        op("D", "MATMUL_F16", ["M", "WDOWN"], [1, H]),
        op("OUT", "ADD", ["RES", "D"], [1, H]),
        op("KCA", "KV_APPEND", ["KC", "KROT", "LEN"], [T, kv]),
        op("VCA", "KV_APPEND", ["VC", "V", "LEN"], [T, kv]),
    ]
    head = [
        op("NORM", "RMSNORM", ["OUT", "R"], [1, H]),
        op("LOGITS", "MATMUL_F16", ["NORM", "HEAD"], [1, V]),
        op("TOK", "ARGMAX", ["LOGITS", 1], [1]),
    ]
    shapes = {
        "X": [1, H], "WQKV": [H, W], "WGU": [H, 2 * I],
        "WDOWN": [I, H], "WO": [H, H], "KC": [T, kv], "VC": [T, kv],
        "HEAD": [H, V], "R": [H], "LN1": [H], "LN2": [H],
    }
    scaling = {}
    if g.get("rope_factor") and g.get("rope_orig"):
        scaling = {"type": "llama3", "factor": g["rope_factor"],
                   "low": g.get("rope_low", 1.0),
                   "high": g.get("rope_high", 4.0),
                   "orig": int(g["rope_orig"])}
    const = {
        "arch": arch, "signature": sig, "layers": L, "tmax": T,
        "eps_rms": g.get("rms_norm_eps"),
        "rope_base": g.get("rope_theta"),
        "rope_scaling": scaling,
        "bias": bias, "tied": tied,
        "head_source": ("embed" if tied else "lm_head") if tied is not None
        else "unknown",
        "attn_scale": "dh^-0.5", "kv_dtype": kv_dtype,
    }
    body = {"template": tpl, "head": head, "shapes": shapes,
            "constants": const}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return {"signature": sig, "graph_hash": digest[:16], "layers": L,
            "template": tpl, "head": head, "shapes": shapes,
            "constants": const}


def _opseq(g):
    return [(o["out"], o["op"], tuple(map(str, o["args"])))
            for o in g["template"]]


def _opnames(g):
    return [(o["out"], o["op"]) for o in g["template"]]


def diff(a, b):
    """Architectural diff. Same hash means the same graph (different weights)."""
    d = {"same_graph": a["graph_hash"] == b["graph_hash"],
         "a": {"signature": a["signature"], "hash": a["graph_hash"]},
         "b": {"signature": b["signature"], "hash": b["graph_hash"]},
         "layers": [a["layers"], b["layers"]],
         "same_op_sequence": _opnames(a) == _opnames(b),
         "same_ops": _opseq(a) == _opseq(b),
         "shape_deltas": [], "constant_deltas": [], "op_deltas": []}
    for k in sorted(set(a["shapes"]) | set(b["shapes"])):
        x, y = a["shapes"].get(k), b["shapes"].get(k)
        if x != y:
            d["shape_deltas"].append({"name": k, "a": x, "b": y})
    for k in sorted(set(a["constants"]) | set(b["constants"])):
        x, y = a["constants"].get(k), b["constants"].get(k)
        if x != y:
            d["constant_deltas"].append({"name": k, "a": x, "b": y})
    oa, ob = _opseq(a), _opseq(b)
    for i in range(min(len(oa), len(ob))):
        if oa[i] != ob[i]:
            d["op_deltas"].append({"index": i, "a": oa[i], "b": ob[i]})
    if len(oa) != len(ob):
        d["op_deltas"].append({"index": min(len(oa), len(ob)),
                               "a": f"{len(oa)} ops", "b": f"{len(ob)} ops"})
    return d


def _summary(g):
    c = g["constants"]
    print(f"graph   {g['signature']}")
    print(f"hash    {g['graph_hash']}  layers={g['layers']}  "
          f"tmax={c['tmax']}  kv={c['kv_dtype']}")
    print(f"const   eps={c['eps_rms']}  rope={c['rope_base']}  "
          f"scaling={c['rope_scaling'] or 'none'}  bias={c['bias']}  "
          f"tied={c['tied']}  head={c['head_source']}")
    print("shapes  " + "  ".join(f"{k}{v}" for k, v in g["shapes"].items()))
    print(f"template (x{g['layers']}):")
    for o in g["template"]:
        print(f"  {o['out']:<6} {o['op']:<14} "
              f"{','.join(map(str, o['args'])):<34} -> {o['shape']}")
    print("head:")
    for o in g["head"]:
        print(f"  {o['out']:<6} {o['op']:<14} "
              f"{','.join(map(str, o['args'])):<34} -> {o['shape']}")


def _diff_summary(d):
    print(f"A {d['a']['signature']}  [{d['a']['hash']}]")
    print(f"B {d['b']['signature']}  [{d['b']['hash']}]")
    print(f"same graph   {d['same_graph']}")
    print(f"same op seq  {d['same_op_sequence']}")
    print(f"same op args {d['same_ops']}")
    print(f"layers       {d['layers'][0]} -> {d['layers'][1]}")
    for row in d["shape_deltas"]:
        print(f"shape  {row['name']}: {row['a']} -> {row['b']}")
    for row in d["constant_deltas"]:
        print(f"const  {row['name']}: {row['a']} -> {row['b']}")
    for row in d["op_deltas"]:
        print(f"op     {row['index']}: {row['a']} -> {row['b']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("target", help="work dir or model path")
    ap.add_argument("--diff", default="", help="second work dir or model path")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    g = load_graph(a.target)
    if a.diff:
        d = diff(g, load_graph(a.diff))
        print(json.dumps(d, indent=1)) if a.json else _diff_summary(d)
        return 0
    if a.json:
        print(json.dumps(g, indent=1))
    else:
        _summary(g)
    return 0


if __name__ == "__main__":
    sys.exit(main())
