#!/usr/bin/env python3
"""Model geometry shared by the converter, graph generators, and backend.

The default is Qwen2-7B. A converted model writes manifest.json; later stages
read JOTNAR_GEOM (or JOTNAR_LLM_WORK/manifest.json) so the same generator can
emit Qwen2-1.5B or another RMSNorm/SwiGLU/GQA model without editing constants.
"""
import json
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Geom:
    hidden: int
    n_head: int
    n_kv: int
    head_dim: int
    intermediate: int
    vocab: int
    layers: int
    tmax: int = 4096
    rope_theta: float = 1000000.0
    rms_norm_eps: float = 1e-6

    @property
    def kv(self) -> int:
        return self.n_kv * self.head_dim

    @property
    def scale(self) -> float:
        return self.head_dim ** -0.5

    @classmethod
    def from_config(cls, cfg, tmax=4096):
        hidden = int(cfg["hidden_size"])
        n_head = int(cfg["num_attention_heads"])
        n_kv = int(cfg.get("num_key_value_heads", n_head))
        hd = int(cfg.get("head_dim", hidden // n_head))
        rope = cfg.get("rope_theta")
        if rope is None:
            arch_s = (str(cfg.get("model_type", "")) + " " +
                      " ".join(cfg.get("architectures") or []))
            rope = 10000.0 if "llama" in arch_s.lower() else 1000000.0
        return cls(hidden=hidden, n_head=n_head, n_kv=n_kv, head_dim=hd,
                   intermediate=int(cfg["intermediate_size"]),
                   vocab=int(cfg["vocab_size"]),
                   layers=int(cfg["num_hidden_layers"]),
                   tmax=int(tmax),
                   rope_theta=float(rope),
                   rms_norm_eps=float(cfg.get("rms_norm_eps", 1e-6)))

    @classmethod
    def from_manifest(cls, path):
        m = json.load(open(path))
        layers = m.get("layers", 28)
        if isinstance(layers, list):
            layers = len(layers)
        return cls(hidden=int(m["hidden"]), n_head=int(m["n_head"]),
                   n_kv=int(m["n_kv"]), head_dim=int(m["head_dim"]),
                   intermediate=int(m["intermediate"]), vocab=int(m["vocab"]),
                   layers=int(layers), tmax=int(m.get("tmax", 4096)),
                   rope_theta=float(m.get("rope_theta", 1000000.0)),
                   rms_norm_eps=float(m.get("rms_norm_eps", 1e-6)))

    @classmethod
    def from_gguf(cls, meta, vocab, tmax=4096):
        arch = meta.get("general.architecture", "qwen2")
        if isinstance(arch, bytes):
            arch = arch.decode()
        arch = str(arch)

        def num(key, default=None):
            v = meta.get(f"{arch}.{key}", default)
            if isinstance(v, (list, tuple)) or (
                    hasattr(v, "__len__") and not isinstance(v, (str, bytes))):
                v = v[0]
            return int(v) if v is not None else None

        hidden = num("embedding_length")
        n_head = num("attention.head_count")
        n_kv = num("attention.head_count_kv", n_head)
        hd = num("attention.key_length", hidden // n_head)
        inter = num("feed_forward_length")
        layers = num("block_count")
        rope = meta.get(f"{arch}.rope.freq_base", 1000000.0)
        if isinstance(rope, (list, tuple)):
            rope = rope[0]
        eps = meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
        if isinstance(eps, (list, tuple)):
            eps = eps[0]
        return cls(int(hidden), int(n_head), int(n_kv), int(hd),
                   int(inter), int(vocab), int(layers), int(tmax),
                   float(rope), float(eps))

    @classmethod
    def default(cls):
        return cls(3584, 28, 4, 128, 18944, 152064, 28, 4096,
                   1000000.0, 1e-6)

    def as_dict(self):
        return {"hidden": self.hidden, "n_head": self.n_head,
                "n_kv": self.n_kv, "head_dim": self.head_dim,
                "kv": self.kv, "intermediate": self.intermediate,
                "vocab": self.vocab, "layers": self.layers,
                "tmax": self.tmax, "rope_theta": self.rope_theta,
                "rms_norm_eps": self.rms_norm_eps,
                "attn_scale": self.scale}


def load_geom(path=None):
    if path is None:
        path = os.environ.get("JOTNAR_GEOM")
    if not path:
        work = os.environ.get("JOTNAR_LLM_WORK")
        if work:
            path = str(Path(work) / "manifest.json")
    if path and Path(path).exists():
        return Geom.from_manifest(path)
    return Geom.default()
