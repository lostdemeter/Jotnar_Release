#!/usr/bin/env python3
"""Convert Qwen2-7B safetensors or GGUF to the Jotnar LLM stream layout.

The Jotnar Qwen2 runtime reads row-major [in, out] weight streams, applies the
interleaved RoPE on Q/K, and expects Q to carry the attention scale
(head_dim ** -0.5) because the decode kernel does not apply it. This tool
performs those transforms and writes:

  <out>/model_f16_io/   per-layer f16/f32 weights (L0_WQ, ..., R, HEAD)
  <out>/decode_io/      merged WQKV/WGU/BQKV, KV cache, frame files
  <out>/embed_f32.npy   token embedding table [vocab, hidden]
  <out>/manifest.json

Sources:
  safetensors  an HF snapshot directory with model.safetensors.index.json
               (or a single .safetensors file)
  gguf         a .gguf file; tensors are dequantized to f32 (lossy if the
               source is quantized), then the same transforms are applied

The transforms were checked against the existing 14 GB runtime cache:
  WQ = permute_out(q_proj * scale, 28).T          exact
  WK = permute_out(k_proj, 4).T                   ~1 f16 ULP
  WV/WO/WUP/WGATE/WDOWN/HEAD = W.T                ~1 f16 ULP
  BQ = permute_1d(q_bias * scale, 28)             ~1e-6
  BK = permute_1d(k_bias, 4); BV = v_bias         ~1e-5 / exact
  embedding = embed_tokens.weight                 [vocab, hidden]

No model data is written into the repository; pick --out under a cache/work
directory.
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gen"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_probe import qk_permute_for  # the single Q/K layout rule
from geom import Geom  # noqa: E402

# Qwen2-7B-Instruct defaults; set_geom() overrides from the model config.
H, NH, NKV, HD = 3584, 28, 4, 128
KV, I, VOCAB = NKV * HD, 18944, 152064
SCALE = HD ** -0.5


def set_geom(g):
    global H, NH, NKV, HD, KV, I, VOCAB, SCALE
    H, NH, NKV, HD = g.hidden, g.n_head, g.n_kv, g.head_dim
    KV, I, VOCAB = g.kv, g.intermediate, g.vocab
    SCALE = g.scale


def permute_out(w, nh):
    """[out, in] -> interleaved-RoPE [out, in]."""
    out, inn = w.shape
    hd = out // nh
    return w.reshape(nh, 2, hd // 2, inn).swapaxes(1, 2).reshape(out, inn)


def permute_1d(v, nh):
    o = v.size
    hd = o // nh
    return v.reshape(nh, 2, hd // 2).swapaxes(1, 2).reshape(o)


class SafetensorsSource:
    def __init__(self, path):
        try:
            import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
        except ImportError:
            raise SystemExit(
                "safetensors bf16 needs ml_dtypes (pip install ml_dtypes)")
        from safetensors import safe_open
        self.path = Path(path)
        self.safe_open = safe_open
        idx = self.path / "model.safetensors.index.json"
        self.index = json.load(open(idx))["weight_map"] if idx.exists() else None
        if self.index is None and not list(self.path.glob("*.safetensors")):
            raise SystemExit(f"{path}: no safetensors shards found")

    def get(self, name):
        if self.index is not None:
            shard = self.path / self.index[name]
        elif self.path.is_file():
            shard = self.path
        else:
            shards = sorted(self.path.glob("*.safetensors"))
            shard = next((s for s in shards
                          if name in _safetensors_names(s)), shards[0])
        with self.safe_open(str(shard), framework="numpy") as f:
            return f.get_tensor(name).astype(np.float32)

    def has(self, name):
        if self.index is not None:
            return name in self.index
        if self.path.is_file():
            return name in _safetensors_names(self.path)
        return any(name in _safetensors_names(s)
                   for s in self.path.glob("*.safetensors"))


def _safetensors_names(path):
    from safetensors import safe_open
    with safe_open(str(path), framework="numpy") as f:
        return list(f.keys())


class GGUFSource:
    def __init__(self, path):
        import gguf
        from gguf import GGUFReader
        self.gguf = gguf
        self.reader = GGUFReader(str(path))
        self.by = {t.name: t for t in self.reader.tensors}

    def get(self, name):
        t = self.by[name]
        if int(t.tensor_type) == 0:  # F32
            arr = np.asarray(t.data, dtype=np.float32)
        else:
            arr = self.gguf.quants.dequantize(t.data, t.tensor_type).astype(
                np.float32)
        # Some writers store token_embd/output as [hidden, vocab]; the HF
        # layout is [vocab, hidden]. Normalize the tied matrices.
        if name in ("token_embd.weight", "output.weight") and \
                arr.ndim == 2 and arr.shape[0] < arr.shape[1]:
            arr = arr.T
        return arr

    def has(self, name):
        return name in self.by

    def meta(self):
        out = {}
        for k, f in self.reader.fields.items():
            try:
                out[k] = f.contents()
            except Exception:
                pass
        return out


def layer_getters(i):
    return {
        "q": f"model.layers.{i}.self_attn.q_proj.weight",
        "k": f"model.layers.{i}.self_attn.k_proj.weight",
        "v": f"model.layers.{i}.self_attn.v_proj.weight",
        "o": f"model.layers.{i}.self_attn.o_proj.weight",
        "up": f"model.layers.{i}.mlp.up_proj.weight",
        "gate": f"model.layers.{i}.mlp.gate_proj.weight",
        "down": f"model.layers.{i}.mlp.down_proj.weight",
        "ln1": f"model.layers.{i}.input_layernorm.weight",
        "ln2": f"model.layers.{i}.post_attention_layernorm.weight",
        "qb": f"model.layers.{i}.self_attn.q_proj.bias",
        "kb": f"model.layers.{i}.self_attn.k_proj.bias",
        "vb": f"model.layers.{i}.self_attn.v_proj.bias",
    }


def gguf_getters(i):
    return {
        "q": f"blk.{i}.attn_q.weight", "k": f"blk.{i}.attn_k.weight",
        "v": f"blk.{i}.attn_v.weight", "o": f"blk.{i}.attn_output.weight",
        "up": f"blk.{i}.ffn_up.weight", "gate": f"blk.{i}.ffn_gate.weight",
        "down": f"blk.{i}.ffn_down.weight",
        "ln1": f"blk.{i}.attn_norm.weight", "ln2": f"blk.{i}.ffn_norm.weight",
        "qb": f"blk.{i}.attn_q.bias", "kb": f"blk.{i}.attn_k.bias",
        "vb": f"blk.{i}.attn_v.bias",
    }


def head_names(src):
    if isinstance(src, GGUFSource):
        return {"r": "output_norm.weight", "head": "output.weight",
                "emb": "token_embd.weight"}
    return {"r": "model.norm.weight", "head": "lm_head.weight",
            "emb": "model.embed_tokens.weight"}


def convert_layer(src, i, getters, permute=True):
    g = getters(i)
    q, k, v = src.get(g["q"]), src.get(g["k"]), src.get(g["v"])
    o, up, gate = src.get(g["o"]), src.get(g["up"]), src.get(g["gate"])
    down = src.get(g["down"])
    ln1, ln2 = src.get(g["ln1"]), src.get(g["ln2"])
    qb = src.get(g["qb"]) if src.has(g["qb"]) else np.zeros(q.shape[0], np.float32)
    kb = src.get(g["kb"]) if src.has(g["kb"]) else np.zeros(k.shape[0], np.float32)
    vb = src.get(g["vb"]) if src.has(g["vb"]) else np.zeros(v.shape[0], np.float32)

    # HF safetensors keep the half-split rotary layout, so Q/K (and their
    # biases) are permuted into adjacent pairs for the ROPE kernel. GGUF
    # already stores them in that interleaved order (llama.cpp permutes on
    # export), so permuting again would double-apply it and break RoPE for
    # every position except 0.
    wq = (permute_out(q * SCALE, NH) if permute else q * SCALE).T.astype(
        np.float16)
    wk = (permute_out(k, NKV) if permute else k).T.astype(np.float16)
    wv = v.T.astype(np.float16)
    wo = o.T.astype(np.float16)
    wup = up.T.astype(np.float16)
    wgate = gate.T.astype(np.float16)
    wdown = down.T.astype(np.float16)
    # The per-layer cache stores five broadcast bias rows; the merged BQKV
    # uses row 0. Keep the 5-row shape so gen_merged_weights.py and the old
    # cache stay compatible.
    bq = np.repeat((permute_1d(qb * SCALE, NH) if permute else qb * SCALE)
                   [None, :], 5, axis=0)
    bk = np.repeat((permute_1d(kb, NKV) if permute else kb)[None, :], 5,
                   axis=0)
    bv = np.repeat(vb[None, :], 5, axis=0)
    return {
        "WQ": wq, "WK": wk, "WV": wv, "WO": wo,
        "WUP": wup, "WGATE": wgate, "WDOWN": wdown,
        "LN1": ln1.astype(np.float32), "LN2": ln2.astype(np.float32),
        "BQ": bq, "BK": bk, "BV": bv,
    }


def write_layer(out, i, d):
    for name, arr in d.items():
        ext = "f16" if arr.dtype == np.float16 else "f32"
        arr.tofile(out / f"L{i}_{name}.{ext}")


def write_merged(out, i, d, tmax):
    wqkv = np.concatenate([d["WQ"], d["WK"], d["WV"]], axis=1)
    wgu = np.concatenate([d["WUP"], d["WGATE"]], axis=1)
    bqkv = np.concatenate([d["BQ"][0], d["BK"][0], d["BV"][0]]).reshape(1, -1)
    wqkv.tofile(out / f"L{i}_WQKV.f16")
    wgu.tofile(out / f"L{i}_WGU.f16")
    bqkv.astype(np.float32).tofile(out / f"L{i}_BQKV.f32")
    np.zeros((tmax, KV), dtype=np.float16).tofile(out / f"L{i}_KC.f16")
    np.zeros((tmax, KV), dtype=np.float16).tofile(out / f"L{i}_VC.f16")
    # The decode/prefill listings read these unmerged streams too.
    for name in ("WO", "WDOWN", "LN1", "LN2"):
        ext = "f16" if d[name].dtype == np.float16 else "f32"
        d[name].tofile(out / f"L{i}_{name}.{ext}")


def verify(ref, got_dir, layers, head=False):
    print("\nverify against", ref)
    rows = []
    for i in layers:
        for name in ("WQ", "WK", "WV", "WO", "WUP", "WGATE", "WDOWN",
                     "LN1", "LN2", "BQ", "BK", "BV"):
            for ext in ("f16", "f32"):
                a = Path(ref) / f"L{i}_{name}.{ext}"
                b = Path(got_dir) / f"L{i}_{name}.{ext}"
                if a.exists() and b.exists():
                    x = np.fromfile(a, np.float16 if ext == "f16" else np.float32)
                    y = np.fromfile(b, np.float16 if ext == "f16" else np.float32)
                    d = np.abs(x.astype(np.float32) - y.astype(np.float32))
                    rows.append((f"L{i}_{name}.{ext}", d.max(),
                                 int((d > 0).sum()), d.size))
    if head:
        for name, ext in (("R", "f32"), ("HEAD", "f16")):
            a = Path(ref) / f"{name}.{ext}"
            b = Path(got_dir) / f"{name}.{ext}"
            if a.exists() and b.exists():
                x = np.fromfile(a, np.float16 if ext == "f16" else np.float32)
                y = np.fromfile(b, np.float16 if ext == "f16" else np.float32)
                d = np.abs(x.astype(np.float32) - y.astype(np.float32))
                rows.append((f"{name}.{ext}", d.max(), int((d > 0).sum()), d.size))
    print(f"{'file':24s} {'max_abs':>12s} {'n_diff':>12s}")
    for name, mx, nd, n in rows:
        print(f"{name:24s} {mx:12.3g} {nd:12d}/{n}")
    bad = [r for r in rows if r[1] > 1e-3]
    if bad:
        print(f"WARNING: {len(bad)} file(s) above 1e-3")
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    help="HF snapshot dir / .safetensors file / .gguf file")
    ap.add_argument("--out", required=True, help="output work directory")
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--layers", default="all",
                    help="'all', a single index, or a comma list")
    ap.add_argument("--verify-ref", default="",
                    help="compare per-layer files against this directory")
    ap.add_argument("--no-head", action="store_true",
                    help="skip R/HEAD/embedding (quick per-layer test)")
    ap.add_argument("--no-merge", action="store_true",
                    help="skip the decode_io merged streams")
    ap.add_argument("--no-per-layer", action="store_true",
                    help="skip model_f16_io; write the needed unmerged "
                         "streams into decode_io (saves ~14 GB)")
    ap.add_argument("--config", default="",
                    help="HF config.json; default <model>/config.json")
    ap.add_argument("--manifest", default="",
                    help="plan manifest (model_probe plan); wins over "
                         "--config and GGUF metadata")
    ap.add_argument("--geometry-sig", default="",
                    help="compact shape name from model_probe")
    ap.add_argument("--qk-permute", choices=("auto", "yes", "no"),
                    default="auto",
                    help="apply the HF half-split Q/K permute; auto uses the "
                         "source rule from model_probe (safetensors yes, "
                         "GGUF no)")
    ap.add_argument("--arch", default="auto")
    ap.add_argument("--hidden", type=int, default=0)
    ap.add_argument("--heads", type=int, default=0)
    ap.add_argument("--kv-heads", type=int, default=0)
    ap.add_argument("--head-dim", type=int, default=0)
    ap.add_argument("--intermediate", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--layers-count", type=int, default=0)
    ap.add_argument("--rope-theta", type=float, default=0.0)
    a = ap.parse_args()

    model = Path(a.model)
    if model.suffix == ".gguf":
        src = GGUFSource(model)
        getters = gguf_getters
        source = "gguf"
    else:
        src = SafetensorsSource(model)
        getters = layer_getters
        source = "safetensors"

    cfg_path = (Path(a.config) if a.config
                else (model / "config.json" if model.is_dir() else None))
    if a.manifest:
        plan_man = json.load(open(a.manifest))
        g = Geom.from_manifest(a.manifest)
        arch = a.arch if a.arch != "auto" else str(
            plan_man.get("arch", "qwen2"))
    elif cfg_path and cfg_path.exists():
        cfg = json.load(open(cfg_path))
        g = Geom.from_config(cfg, a.tmax)
        arch = a.arch if a.arch != "auto" else (
            (cfg.get("architectures") or ["qwen2"])[0])
    elif source == "gguf":
        meta = src.meta()
        vocab = int(max(src.get("token_embd.weight").shape))
        g = Geom.from_gguf(meta, vocab, a.tmax)
        arch = a.arch if a.arch != "auto" else str(
            meta.get("general.architecture", "qwen2"))
    else:
        g = Geom.default()
        arch = a.arch if a.arch != "auto" else "qwen2"
    # One rule, no guessing: model_probe owns the Q/K layout decision, and it
    # depends on the source *and* the architecture (Qwen2 GGUF is NEOX).
    if a.qk_permute == "auto":
        permute = qk_permute_for(source, arch)
    else:
        permute = a.qk_permute == "yes"
    if permute is None:
        raise SystemExit(
            f"convert: cannot choose the Q/K layout for source '{source}'; "
            "pass --qk-permute yes|no")
    if a.hidden: g.hidden = a.hidden
    if a.heads: g.n_head = a.heads
    if a.kv_heads: g.n_kv = a.kv_heads
    if a.head_dim: g.head_dim = a.head_dim
    if a.intermediate: g.intermediate = a.intermediate
    if a.vocab: g.vocab = a.vocab
    if a.layers_count: g.layers = a.layers_count
    if a.rope_theta: g.rope_theta = a.rope_theta
    g.tmax = a.tmax
    set_geom(g)
    if a.layers == "all":
        layers = list(range(g.layers))
    else:
        layers = [int(x) for x in a.layers.split(",") if x.strip()]

    out = Path(a.out)
    per = out / "model_f16_io"
    dec = out / "decode_io"
    per.mkdir(parents=True, exist_ok=True)
    dec.mkdir(parents=True, exist_ok=True)

    for i in layers:
        d = convert_layer(src, i, getters, permute=permute)
        if not a.no_per_layer:
            write_layer(per, i, d)
        if not a.no_merge:
            write_merged(dec, i, d, a.tmax)
        print(f"layer {i} ok", flush=True)

    hn = head_names(src)
    if not a.no_head:
        r = src.get(hn["r"]).astype(np.float32)
        head_key = hn["head"] if src.has(hn["head"]) else hn["emb"]
        head = src.get(head_key).T.astype(np.float16)
        emb = src.get(hn["emb"]).astype(np.float32)
        if not a.no_per_layer:
            r.tofile(per / "R.f32")
            head.tofile(per / "HEAD.f16")
        r.tofile(dec / "R.f32")
        head.tofile(dec / "HEAD.f16")
        np.save(out / "embed_f32.npy", emb)
        print(f"head ok: R {r.shape}, HEAD {head.shape}, EMB {emb.shape}",
              flush=True)

    if not a.no_merge:
        np.zeros((1, H), np.float32).tofile(dec / "X.f32")
        np.zeros(1, np.int64).tofile(dec / "POS.i64")
        np.zeros(1, np.int64).tofile(dec / "LEN.i64")
        manifest = {"model": model.name or "model", "source": source,
                    "dtype": "f16", "arch": arch,
                    "qk_permute": permute}
        if a.geometry_sig:
            manifest["geometry_sig"] = a.geometry_sig
        manifest.update(g.as_dict())
        manifest["layer_indices"] = layers
        manifest["layout"] = ("row-major [in,out]; Q pre-scaled; "
                              "Q/K rope-interleaved")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")

    if a.verify_ref:
        if a.no_per_layer:
            print("verify: skipped (--no-per-layer)")
            return 0
        ok = verify(a.verify_ref, per, layers, head=not a.no_head)
        if not ok:
            print("verify: DIFFERENCES above 1e-3")
            return 1
        print("verify: ok (within the T2 round-trip / quantization tolerance)")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
