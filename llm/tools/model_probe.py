#!/usr/bin/env python3
"""Read-only model probe and plan for the Jotnar LLM lane.

    from model_probe import probe, plan
    p = probe("/path/to/model.gguf", config="/path/to/config.json")
    q = plan(p, target="hip")

``probe`` reads only: a HF ``config.json`` and/or a GGUF header. It never
downloads, converts, or writes. It reports the geometry, the evidence for
each value (which key it came from), which values were defaulted, which
facts are unresolved, and which are hard refusals.

``plan`` is pure: it turns a probe into the conversion policy the current
decode/prefill graph needs. It does not run anything.

The point is refusal, not guessing: an unknown architecture, an unsupported
rope scaling, a missing source, or a sliding window is reported as a fact
and blocks the plan. A build cannot detect those; a plan can.

CLI:

    python llm/tools/model_probe.py PATH [--config FILE] [--tmax N]
        [--target hip|cuda] [--plan] [--json]

Exit status is 0 when the plan is unblocked, 2 when it is blocked.
"""
import argparse
import json
import sys
from pathlib import Path

# Families the current generators/codegen can express. Keep this in step
# with gen_decode_merged/gen_prefill_merged and the ROPE/attention lowerings.
SUPPORTED_ARCH = {"llama", "mistral", "qwen2"}
SUPPORTED_ROPE = {"", "none", "llama3"}
FUSED_QWEN = {"hidden": 3584, "n_head": 28, "n_kv": 4, "head_dim": 128,
              "layers": 28}


def _fmt_theta(theta):
    if not theta:
        return "0"
    base, exp = f"{float(theta):.0e}".split("e")
    return f"{base}e{int(exp)}"


def geometry_sig(g, arch=""):
    """A compact name for the shape.

    qwen2:3584/28/4/128:i18944:v152064:l28:rope1e6:bias:untied
    """
    a = (arch or g.get("arch") or "").lower()
    parts = [a,
             f"{g.get('hidden')}/{g.get('n_head')}/{g.get('n_kv')}/"
             f"{g.get('head_dim')}",
             f"i{g.get('intermediate')}",
             f"v{g.get('vocab')}",
             f"l{g.get('layers')}",
             f"rope{_fmt_theta(g.get('rope_theta'))}"]
    if g.get("rope_factor") and g.get("rope_orig"):
        parts.append(f"llama3-{g['rope_factor']:g}-{int(g['rope_orig'])}")
    parts.append("bias" if g.get("attn_bias") is True else
                 "nobias" if g.get("attn_bias") is False else "bias?")
    parts.append("tied" if g.get("tied") is True else
                 "untied" if g.get("tied") is False else "tied?")
    return ":".join(parts)


def _unwrap(v):
    """GGUF metadata values are occasionally byte strings or 1-element lists."""
    while isinstance(v, (list, tuple)) and len(v) == 1:
        v = v[0]
    if isinstance(v, bytes):
        v = v.decode("utf-8", "replace")
    return v


def _first(v):
    if isinstance(v, (list, tuple)):
        return _unwrap(v[0]) if v else None
    return _unwrap(v)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def _config_path(config):
    """Accept a config.json or a snapshot dir that contains one."""
    p = Path(config)
    if p.is_dir():
        p = p / "config.json"
    return p


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _source_of(path):
    p = Path(path)
    if p.suffix == ".gguf":
        return "gguf"
    if p.is_dir():
        weights = list(p.glob("*.safetensors")) or \
            list(p.glob("*.bin")) or \
            (list(p.glob("model.safetensors.index.json")) or
             list(p.glob("pytorch_model.bin.index.json")))
        if weights:
            return "safetensors"
        if (p / "config.json").exists():
            return "config-only"
    return "unknown"


class GGUFMeta:
    """Lazy, read-only GGUF header access. Uses the ``gguf`` package."""

    def __init__(self, path):
        try:
            from gguf import GGUFReader
        except ImportError as e:  # pragma: no cover - host dependency
            raise SystemExit(
                "probe needs the 'gguf' package to read a GGUF header "
                "(pip install gguf)") from e
        self.reader = GGUFReader(str(path))
        self.fields = self.reader.fields
        self.tensors = {t.name: tuple(int(x) for x in t.shape)
                        for t in self.reader.tensors}

    def get(self, key, default=None):
        f = self.fields.get(key)
        return default if f is None else _unwrap(f.contents())

    def has(self, key):
        return key in self.fields


# ---------------------------------------------------------------------------
# Field assembly
# ---------------------------------------------------------------------------

# ggml has two rope styles. Llama/Mistral use NORM (adjacent pairs) and the
# HF->GGUF converter permutes Q/K to match, so those GGUF files are already
# interleaved. Qwen2 uses NEOX (half-split), so its GGUF keeps the HF order
# and still needs the permute. The kernel here only implements adjacent
# pairs, hence the arch-dependent rule.
GGUF_HALF_SPLIT = {"qwen2"}


def qk_permute_for(source, arch=""):
    """The Q/K layout rule, in one place.

    True  -> apply the HF half-split permute
    False -> leave the rows alone
    None  -> unknown source; the caller must refuse
    """
    arch = (arch or "").lower()
    if source == "safetensors":
        return True
    if source == "gguf":
        return arch in GGUF_HALF_SPLIT
    return None


def _permute_reason(source, arch=""):
    arch = (arch or "").lower()
    if source == "safetensors":
        return "HF half-split -> adjacent pairs"
    if source == "gguf":
        return ("GGUF qwen2 is half-split (NEOX) -> adjacent pairs"
                if arch in GGUF_HALF_SPLIT
                else "GGUF llama/mistral is already interleaved (NORM)")
    return "unknown source"


class Facts:
    """Collects geometry plus per-field evidence and diagnostics."""

    def __init__(self):
        self.geometry = {}
        self.evidence = {}
        self.defaulted = {}
        self.unresolved = []
        self.refusals = []
        self.warnings = []

    def set(self, field, value, source):
        if value is None:
            return
        self.geometry[field] = value
        self.evidence[field] = source

    def default(self, field, value, why):
        self.geometry[field] = value
        self.evidence[field] = "default"
        self.defaulted[field] = why

    def missing(self, field, why, remedy):
        self.unresolved.append({"field": field, "why": why,
                                "remedy": remedy})

    def refuse(self, code, why, remedy):
        self.refusals.append({"code": code, "why": why, "remedy": remedy})

    def warn(self, why):
        self.warnings.append(why)


def _family(cfg):
    arch = ""
    if isinstance(cfg, dict):
        arch = (cfg.get("model_type") or "") + " " + \
            " ".join(cfg.get("architectures") or [])
    arch = arch.lower()
    for name in ("qwen2", "mistral", "llama"):
        if name in arch:
            return name
    return arch.split()[0] if arch.split() else ""


def probe_config(cfg, facts, origin="config.json"):
    """Fill facts from a HF config dict. Returns the architecture string."""
    arch = _family(cfg)
    f = facts
    f.set("arch", arch, f"{origin}:model_type/architectures")

    def put(field, key, required=True):
        v = cfg.get(key)
        if v is not None:
            f.set(field, v, f"{origin}:{key}")
        elif required:
            f.missing(field, f"{origin} has no '{key}'",
                      "pass --config with a complete config.json")
        return v

    hidden = put("hidden", "hidden_size")
    n_head = put("n_head", "num_attention_heads")
    n_kv = cfg.get("num_key_value_heads")
    if n_kv is None and n_head is not None:
        f.default("n_kv", int(n_head), "MHA: num_key_value_heads absent")
        n_kv = n_head
    else:
        f.set("n_kv", n_kv, f"{origin}:num_key_value_heads")
    hd = cfg.get("head_dim")
    if hd is None and hidden and n_head:
        f.default("head_dim", int(hidden) // int(n_head),
                  "head_dim absent; hidden/heads")
    else:
        f.set("head_dim", hd, f"{origin}:head_dim")
    put("intermediate", "intermediate_size")
    put("vocab", "vocab_size")
    put("layers", "num_hidden_layers")

    eps = cfg.get("rms_norm_eps")
    if eps is None:
        f.missing("rms_norm_eps", f"{origin} has no 'rms_norm_eps'",
                  "pass --config; do not assume Qwen2 1e-6 for a Llama")
    else:
        f.set("rms_norm_eps", float(eps), f"{origin}:rms_norm_eps")

    rope = cfg.get("rope_theta")
    if rope is None:
        default = 10000.0 if "llama" in arch else 1000000.0
        f.default("rope_theta", default,
                  f"rope_theta is null; {arch} family default {default:g}")
    else:
        f.set("rope_theta", float(rope), f"{origin}:rope_theta")

    rs = cfg.get("rope_scaling") or {}
    kind = str(rs.get("rope_type") or rs.get("type") or "").lower()
    if kind and kind not in SUPPORTED_ROPE:
        f.refuse("rope_scaling",
                 f"rope_scaling type '{kind}' has no lowering in ROPE",
                 "only llama3 (and no scaling) are implemented")
    if kind == "llama3":
        f.set("rope_factor", float(rs.get("factor", 0.0) or 0.0),
              f"{origin}:rope_scaling.factor")
        f.set("rope_low", float(rs.get("low_freq_factor", 1.0)),
              f"{origin}:rope_scaling.low_freq_factor")
        f.set("rope_high", float(rs.get("high_freq_factor", 4.0)),
              f"{origin}:rope_scaling.high_freq_factor")
        f.set("rope_orig",
              int(rs.get("original_max_position_embeddings", 0) or 0),
              f"{origin}:rope_scaling.original_max_position_embeddings")
        if not f.geometry.get("rope_factor") or not f.geometry.get("rope_orig"):
            f.missing("rope_scaling",
                      "llama3 scaling needs factor and original_max_positions",
                      "pass --config with the full rope_scaling block")
    elif "rope_factor" not in f.geometry:
        f.default("rope_factor", 0.0, "no rope scaling")

    tie = cfg.get("tie_word_embeddings")
    if tie is not None:
        f.set("tied", bool(tie), f"{origin}:tie_word_embeddings")
    bias = cfg.get("attention_bias")
    if bias is not None:
        f.set("attn_bias", bool(bias), f"{origin}:attention_bias")

    # Qwen2 keeps sliding_window in the config but only activates it when
    # use_sliding_window is true (default false). Mistral has no such flag.
    win = cfg.get("sliding_window")
    use_win = cfg.get("use_sliding_window")
    if win and use_win is not False:
        f.refuse("sliding_window",
                 f"sliding_window {win} needs a windowed attention mask",
                 "not expressible with the current QWEN_ATTN mask")
    maxpos = cfg.get("max_position_embeddings")
    if maxpos:
        f.set("max_pos", int(maxpos), f"{origin}:max_position_embeddings")
    return arch


def probe_gguf(meta, facts, origin="gguf"):
    """Fill facts from GGUF metadata. Returns the architecture string."""
    f = facts
    arch = str(meta.get("general.architecture", "")).lower()
    f.set("arch", arch, f"{origin}:general.architecture")

    def num(field, key, required=True):
        v = meta.get(f"{arch}.{key}")
        if v is not None:
            f.set(field, int(_first(v)), f"{origin}:{arch}.{key}")
        elif required:
            f.missing(field, f"{origin} has no {arch}.{key}",
                      "pass --config with the HF config.json")
        return v

    num("hidden", "embedding_length")
    num("n_head", "attention.head_count")
    n_kv = meta.get(f"{arch}.attention.head_count_kv")
    if n_kv is None:
        f.default("n_kv", int(f.geometry.get("n_head", 0)),
                  "MHA: head_count_kv absent")
    else:
        f.set("n_kv", int(_first(n_kv)),
              f"{origin}:{arch}.attention.head_count_kv")
    hd = meta.get(f"{arch}.attention.key_length")
    if hd is None:
        hidden = f.geometry.get("hidden")
        n_head = f.geometry.get("n_head")
        if hidden and n_head:
            f.default("head_dim", int(hidden) // int(n_head),
                      "key_length absent; hidden/heads")
        else:
            f.missing("head_dim", "cannot derive head_dim",
                      "pass --config")
    else:
        f.set("head_dim", int(_first(hd)),
              f"{origin}:{arch}.attention.key_length")
    num("intermediate", "feed_forward_length")
    num("layers", "block_count")
    num("max_pos", "context_length", required=False)

    vocab = None
    emb = meta.tensors.get("token_embd.weight")
    if emb:
        vocab = max(emb)
        f.set("vocab", vocab, f"{origin}:token_embd.weight shape")
    else:
        f.missing("vocab", "no token_embd.weight tensor",
                  "pass --config")

    # GGUF always carries the norm epsilon.
    eps = meta.get(f"{arch}.attention.layer_norm_rms_epsilon")
    if eps is None:
        f.missing("rms_norm_eps", f"no {arch}.attention.layer_norm_rms_epsilon",
                  "pass --config")
    else:
        f.set("rms_norm_eps", float(_first(eps)),
              f"{origin}:{arch}.attention.layer_norm_rms_epsilon")

    rope = meta.get(f"{arch}.rope.freq_base")
    if rope is None:
        f.missing("rope_theta", f"no {arch}.rope.freq_base",
                  "pass --config")
    else:
        f.set("rope_theta", float(_first(rope)),
              f"{origin}:{arch}.rope.freq_base")

    kind = meta.get(f"{arch}.rope.scaling.type")
    kind = "" if kind is None else str(_first(kind)).lower()
    if kind in ("none", "0"):
        kind = ""
    if kind and kind not in SUPPORTED_ROPE:
        f.refuse("rope_scaling",
                 f"rope_scaling type '{kind}' has no lowering in ROPE",
                 "only llama3 (and no scaling) are implemented")
    if kind == "llama3":
        f.set("rope_factor", float(_first(meta.get(
            f"{arch}.rope.scaling.factor")) or 0.0),
            f"{origin}:{arch}.rope.scaling.factor")
        f.set("rope_low", float(_first(meta.get(
            f"{arch}.rope.scaling.low_freq_factor")) or 1.0),
            f"{origin}:{arch}.rope.scaling.low_freq_factor")
        f.set("rope_high", float(_first(meta.get(
            f"{arch}.rope.scaling.high_freq_factor")) or 4.0),
            f"{origin}:{arch}.rope.scaling.high_freq_factor")
        orig = meta.get(f"{arch}.rope.scaling.original_context_length")
        f.set("rope_orig", int(_first(orig)) if orig is not None else 0,
              f"{origin}:{arch}.rope.scaling.original_context_length")
    else:
        f.default("rope_factor", 0.0, "no rope.scaling in the header")
        # Absence is normal for Qwen2/Mistral and for Llama-2. The Llama
        # family at a non-1e4 freq_base is the llama3 layout, whose blend
        # lives only in the HF config, so that case is unresolved.
        theta = float(f.geometry.get("rope_theta", 0.0) or 0.0)
        if arch == "llama" and theta not in (0.0, 10000.0):
            f.missing("rope.scaling",
                      "llama GGUF at freq_base %g has no rope.scaling.*; "
                      "freq_base alone does not reproduce a llama3 blend"
                      % theta,
                      "pass --config with the HF config.json (its "
                      "rope_scaling block is authoritative)")

    out = meta.tensors.get("output.weight")
    if out is not None:
        f.set("tied", False, f"{origin}:output.weight present")
        if emb and max(out) != max(emb):
            f.warn(f"output.weight {out} and token_embd {emb} disagree")
    else:
        f.set("tied", True, f"{origin}:no output.weight (tied)")
    f.set("attn_bias", "blk.0.attn_q.bias" in meta.tensors,
          f"{origin}:blk.0.attn_q.bias present")

    win = meta.get(f"{arch}.attention.sliding_window")
    if win:
        f.refuse("sliding_window",
                 f"sliding_window {win} needs a windowed attention mask",
                 "not expressible with the current QWEN_ATTN mask")
    return arch


# ---------------------------------------------------------------------------
# probe / plan
# ---------------------------------------------------------------------------

def probe(path, config=None, tmax=4096):
    """Read-only probe. Returns a JSON-serialisable dict."""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"probe: no such path {p}")
    source = _source_of(p)
    facts = Facts()
    cfg = None
    cfg_origin = None

    if p.suffix == ".gguf":
        meta = GGUFMeta(p)
        probe_gguf(meta, facts)
        if config:
            cp = _config_path(config)
            cfg = _read_json(cp)
            cfg_origin = str(cp)
    elif p.is_dir() and (p / "config.json").exists():
        cfg = _read_json(p / "config.json")
        cfg_origin = str(p / "config.json")
    elif p.suffix == ".json":
        cfg = _read_json(p)
        cfg_origin = str(p)
        source = "config-only"
    else:
        raise SystemExit(
            f"probe: {p} is not a .gguf, a config.json, or a snapshot dir")

    if cfg is not None:
        # The config is authoritative for geometry and rope scaling. For a
        # GGUF, GGUF-only facts (tensor presence) still stand.
        before = dict(facts.evidence)
        probe_config(cfg, facts, origin=cfg_origin)
        if source == "gguf":
            for k, v in before.items():
                if v.startswith("gguf:") and k in ("tied", "attn_bias",
                                                   "arch"):
                    continue
                facts.evidence.setdefault(k, v)
        # The safetensors index names every tensor; use it for facts the
        # config omits (Qwen2.5 does not set attention_bias).
        if source == "safetensors" and "attn_bias" not in facts.geometry:
            idx = p / "model.safetensors.index.json"
            if idx.exists():
                try:
                    wm = json.load(open(idx)).get("weight_map") or {}
                    facts.set("attn_bias",
                              any(k.endswith("self_attn.q_proj.bias")
                                  for k in wm),
                              f"{idx.name}:q_proj.bias")
                except Exception:
                    pass
            else:
                files = sorted(p.glob("*.safetensors"))
                if files:
                    try:
                        from safetensors import safe_open
                        with safe_open(str(files[0]),
                                       framework="numpy") as f:
                            keys = list(f.keys())
                        facts.set("attn_bias",
                                  any(k.endswith("self_attn.q_proj.bias")
                                      for k in keys),
                                  f"{files[0].name}:q_proj.bias")
                    except Exception:
                        pass

        # A fact the config supplied is no longer unresolved.
        facts.unresolved = [
            u for u in facts.unresolved
            if u["field"] == "source" or u["field"] not in facts.geometry]

    # ``rope.scaling`` is a compound fact: it is resolved when both the
    # factor and the original max positions are known.
    if facts.geometry.get("rope_factor") and facts.geometry.get("rope_orig"):
        facts.unresolved = [u for u in facts.unresolved
                            if u["field"] != "rope.scaling"]

    arch = facts.geometry.get("arch", "")
    if arch and arch not in SUPPORTED_ARCH:
        facts.refuse("arch", f"architecture '{arch}' has no adapter",
                     "add an adapter descriptor and conformance vector")

    if source in ("config-only", "unknown") and not p.suffix == ".gguf":
        facts.missing("source",
                      f"{p} has a config but no weights; the Q/K layout rule "
                      "depends on the source",
                      "point probe at a .gguf or a snapshot with safetensors")

    g = facts.geometry
    g["tmax"] = int(tmax)
    if g.get("max_pos") and int(g["max_pos"]) < int(tmax):
        g["tmax"] = int(g["max_pos"])
        facts.warn(f"tmax clamped to max_position_embeddings {g['max_pos']}")
    if g.get("head_dim") and int(g["head_dim"]) % 2:
        facts.refuse("head_dim", f"head_dim {g['head_dim']} is odd",
                     "ROPE needs an even head_dim")

    return {
        "path": str(p),
        "config": str(config) if config else None,
        "source": source,
        "arch": arch,
        "geometry_sig": geometry_sig(g, arch),
        "geometry": g,
        "evidence": facts.evidence,
        "defaulted": facts.defaulted,
        "unresolved": facts.unresolved,
        "refusals": facts.refusals,
        "warnings": facts.warnings,
    }


def plan(p, target="hip"):
    """Turn a probe into the conversion policy. Pure; no I/O."""
    g = p["geometry"]
    source = p["source"]
    arch = p.get("arch", "")
    blocked = list(p.get("refusals") or [])
    notes = []

    def need(name):
        if name not in g:
            blocked.append({"code": name, "why": f"geometry lacks {name}",
                            "remedy": "pass --config with a complete config"})
            return None
        return g[name]

    hidden = need("hidden")
    n_head = need("n_head")
    n_kv = need("n_kv")
    hd = need("head_dim")
    inter = need("intermediate")
    vocab = need("vocab")
    layers = need("layers")
    eps = need("rms_norm_eps")
    theta = need("rope_theta")
    tmax = g.get("tmax", 4096)

    # The rule that cost a day: GGUF is already interleaved.
    qk_permute = qk_permute_for(source, arch)
    why = _permute_reason(source, arch)
    if qk_permute is None:
        blocked.append({
            "code": "qk_layout",
            "why": "cannot choose the Q/K layout without a weight source",
            "remedy": "give a .gguf or a snapshot with safetensors"})

    kv_dtype = "f16"
    if target == "hip" and hd is not None and int(hd) != 128:
        kv_dtype = "f32"
        blocked.append({
            "code": "kv_dtype",
            "why": f"HIP f16 KV requires head_dim 128, got {hd}",
            "remedy": "use an f32 KV cache or add the kernel"})

    rope = {"base": theta, "scaling": g.get("rope_factor", 0.0) > 0
            and g.get("rope_orig", 0) > 0}
    rope_lines = [f"CONFIG rope_base {theta:g}"]
    if rope["scaling"]:
        rope_lines += [
            "CONFIG rope_scaling 1",
            f"CONFIG rope_factor {g['rope_factor']:g}",
            f"CONFIG rope_low {g.get('rope_low', 1.0):g}",
            f"CONFIG rope_high {g.get('rope_high', 4.0):g}",
            f"CONFIG rope_orig {int(g['rope_orig'])}",
        ]
    for u in p.get("unresolved") or []:
        if u.get("field") == "rope.scaling" and not rope["scaling"]:
            blocked.append({
                "code": "rope_scaling",
                "why": u["why"],
                "remedy": u["remedy"]})

    fused = bool(arch == "qwen2" and hidden == FUSED_QWEN["hidden"]
                 and n_head == FUSED_QWEN["n_head"]
                 and n_kv == FUSED_QWEN["n_kv"] and hd == FUSED_QWEN["head_dim"]
                 and layers == FUSED_QWEN["layers"])
    if fused:
        notes.append("QWEN_LAYER fused decode available (--fused-layer)")

    kv = (n_kv or 0) * (hd or 0)
    streams = {}
    if hidden and n_head and n_kv and hd and inter:
        streams = {
            "WQKV": [hidden, (n_head + 2 * n_kv) * hd],
            "WGU": [hidden, 2 * inter],
            "WDOWN": [inter, hidden],
            "WO": [hidden, hidden],
            "KC": [tmax, kv],
            "VC": [tmax, kv],
        }
    if hidden and vocab:
        streams["HEAD"] = [hidden, vocab]
        streams["EMB"] = [vocab, hidden]

    argv = ["setup_model.py", "--model", "<path>", "--work", "<work>",
            "--target", target, "--no-per-layer", "--no-test"]
    if source == "gguf":
        argv[1:1] = ["--source", "gguf"]
        argv += ["--snapshot", "<tokenizer-snapshot>"]
        if p.get("config"):
            argv += ["--config", p["config"]]
        elif any(u.get("field") == "rope.scaling"
                 for u in p.get("unresolved") or []):
            argv += ["--config", "<config.json>"]
    if fused:
        argv.append("--fused-layer")

    manifest = {
        "hidden": hidden, "n_head": n_head, "n_kv": n_kv, "head_dim": hd,
        "intermediate": inter, "vocab": vocab, "layers": layers,
        "tmax": tmax, "rope_theta": theta,
        "rms_norm_eps": eps,
        "rope_factor": g.get("rope_factor", 0.0),
        "rope_low": g.get("rope_low", 1.0),
        "rope_high": g.get("rope_high", 4.0),
        "rope_orig": g.get("rope_orig", 0),
    }

    bias = g.get("attn_bias")
    if bias is True:
        bias_state = "present"
    elif bias is False:
        bias_state = "zeros"
    else:
        bias_state = "unknown"
        notes.append("attention_bias is not in the config; conversion must "
                     "decide from q_proj.bias presence")

    return {
        "target": target,
        "blocked": bool(blocked),
        "refusals": blocked,
        "source": source,
        "arch": arch,
        "signature": p.get("geometry_sig"),
        "layout": {"qk_permute": qk_permute, "reason": why,
                   "attn_scale": (float(hd) ** -0.5) if hd else None},
        "streams": streams,
        "norm": {"eps": eps},
        "rope": {"base": theta, "scaling": rope["scaling"],
                 "config_lines": rope_lines},
        "head": {"tied": g.get("tied"), "vocab": vocab},
        "bias": {"qkv": bias_state},
        "kv": {"dtype": kv_dtype, "width": kv},
        "fused_layer": fused,
        "tmax": tmax,
        "manifest": manifest,
        "command": argv,
        "notes": notes,
        # Position-sensitive prompts are mandatory: the Q/K double-permute
        # was invisible at position 0 (RoPE is the identity there) and only
        # showed up on multi-token prompts.
        "smoke": [
            {"kind": "position-sensitive",
             "prompt": "The capital of Japan is",
             "why": "layout bugs hide at position 0"},
            {"kind": "arithmetic", "chat": True,
             "prompt": "What is 17 + 25? Answer with the number only."},
            {"kind": "continuation",
             "prompt": "The alphabet begins with A, B, C, D,"},
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _summary(p, q):
    g = p["geometry"]
    print(f"path    {p['path']}")
    print(f"source  {p['source']}   arch {p['arch'] or '?'}")
    keys = ("hidden", "n_head", "n_kv", "head_dim", "intermediate", "vocab",
            "layers", "tmax")
    print("geometry  " + "  ".join(f"{k}={g.get(k)}" for k in keys))
    print(f"sig     {p.get('geometry_sig')}")
    print("rope   base=%s scaling=%s  eps=%s  tied=%s  bias=%s" % (
        g.get("rope_theta"), q["rope"]["scaling"], q["norm"]["eps"],
        g.get("tied"), q["bias"]["qkv"]))
    if p.get("defaulted"):
        print("defaulted  " + "; ".join(f"{k}: {v}"
                                        for k, v in p["defaulted"].items()))
    for w in p.get("warnings") or []:
        print(f"warning  {w}")
    for u in p.get("unresolved") or []:
        print(f"unresolved  {u['field']}: {u['why']} -> {u['remedy']}")
    for r in q["refusals"]:
        print(f"REFUSED  {r['code']}: {r['why']} -> {r['remedy']}")
    print(f"plan  qk_permute={q['layout']['qk_permute']} "
          f"({q['layout']['reason']})  kv={q['kv']['dtype']}  "
          f"fused={q['fused_layer']}  blocked={q['blocked']}")
    print("command  " + " ".join(q["command"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path", help=".gguf, snapshot dir, or config.json")
    ap.add_argument("--config", default="", help="HF config.json override")
    ap.add_argument("--tmax", type=int, default=4096)
    ap.add_argument("--target", choices=("hip", "cuda"), default="hip")
    ap.add_argument("--plan", action="store_true",
                    help="print only the plan")
    ap.add_argument("--json", action="store_true",
                    help="print probe+plan as JSON")
    a = ap.parse_args(argv)

    p = probe(a.path, config=a.config or None, tmax=a.tmax)
    q = plan(p, target=a.target)
    out = {"probe": p, "plan": q}
    if a.json:
        print(json.dumps(out, indent=1))
    elif a.plan:
        print(json.dumps(q, indent=1))
    else:
        _summary(p, q)
    return 2 if q["blocked"] else 0


if __name__ == "__main__":
    sys.exit(main())
