#!/usr/bin/env python3
"""Within-topic ideals: is the sentiment ideal the same across topics?

The "same on two axes" test at the sentence level. For each topic (a content
clause), generate minimal-edit sentiment pairs with varied markers. Then:

  - estimate the sentiment direction *within* each topic;
  - measure the pairwise cosine across topics (is the direction topic-invariant?);
  - transfer: apply topic i's direction to topic j's held-out pairs;
  - causal: steer with the global direction on each topic and check the sign.

If sentiment is a shared frame, per-topic directions and transfer should be high
(the ideal is the same along the topic axis). If it lands in one body, they will
not be.

    python llm/tools/within_topic.py --layer 14 --out target/within-topic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import frame_battery as fb

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SENT_MARKERS = [("delighted", "devastated"), ("thrilled", "furious"),
                ("pleased", "upset"), ("glad", "sad"), ("happy", "miserable"),
                ("content", "disappointed"), ("elated", "dismayed"),
                ("satisfied", "annoyed")]
PROMPT_PREFIX = "I am"


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def get_layers(m):
    for path in ("model.layers", "gpt_neox.layers", "transformer.h", "model.decoder.layers"):
        obj, ok = m, True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__"):
            return obj
    raise SystemExit("no layer list")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--alphas", default="0.25,0.5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "within-topic"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model)

    topics = fb.BASES
    pairs = {}
    for i, b in enumerate(topics):
        ps = []
        for j in range(len(SENT_MARKERS)):
            p, n = SENT_MARKERS[(i + j) % len(SENT_MARKERS)]
            ps.append((f"I am {p} that {b}.", f"I am {n} that {b}."))
        pairs[b] = ps

    def embed(texts, mode):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=128).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                if mode == "last":
                    idx = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(chunk)] = hs[torch.arange(len(chunk)), idx].cpu().numpy()
                else:
                    m = enc["attention_mask"].float(); m[:, 0] = 0.0; m[:, -1] = 0.0
                    H[i:i + len(chunk)] = ((hs * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    v_mean, v_last = {}, {}
    Hmean, Hlast = {}, {}
    for b, ps in pairs.items():
        flat = [t for p in ps for t in p]
        Hmean[b] = embed(flat, "mean")
        Hlast[b] = embed(flat, "last")
        v_mean[b] = unit((Hmean[b][0::2] - Hmean[b][1::2]).mean(0))
        v_last[b] = unit((Hlast[b][0::2] - Hlast[b][1::2]).mean(0))

    global_mean = unit(np.mean(list(v_mean.values()), axis=0))
    global_last = unit(np.mean(list(v_last.values()), axis=0))
    names = list(topics)
    n = len(names)
    cs = [float(v_mean[names[i]] @ v_mean[names[j]]) for i in range(n) for j in range(i + 1, n)]
    cos_global = {b: float(v_mean[b] @ global_mean) for b in names}

    # transfer: topic i direction on topic j's held-out pairs
    def transfer(src, dst):
        d = Hmean[dst][0::2] - Hmean[dst][1::2]
        return float(np.mean([v_mean[src] @ x > 0 for x in d]))

    trans = [transfer(names[i], names[j]) for i in range(n) for j in range(n) if i != j]

    # causal: global last direction on each topic's held-out prefixes
    import re
    def common_prefix(a_, b_):
        i = 0
        while i < min(len(a_), len(b_)) and a_[i] == b_[i]:
            i += 1
        return a_[:i], a_[i] if i < len(a_) else None, b_[i] if i < len(b_) else None

    with torch.no_grad():
        probe = torch.tensor([tok("The meeting went")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def gap(prefix, pt, nt, v, alpha):
        ids = torch.tensor([prefix], device=a.device)
        handle = None
        if alpha != 0.0:
            tv = torch.tensor(v, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
                    h[:, -1, :] = h[:, -1, :] + d[None, :] if h.ndim == 3 else h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = layers[L - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                lg = model(ids).logits[0, -1]
        finally:
            if handle is not None:
                handle.remove()
        return float(lg[pt] - lg[nt])

    causal = {}
    for b, ps in pairs.items():
        prompts = []
        for p, q in ps[-2:]:                 # held-out pairs within the topic
            pre, pt, nt = common_prefix(tok(p)["input_ids"], tok(q)["input_ids"])
            if pt is not None and nt is not None and pre:
                prompts.append((pre, pt, nt))
        if not prompts:
            continue
        base = [gap(pre, pt, nt, global_last, 0.0) for pre, pt, nt in prompts]
        ok = []
        for al in alphas:
            for (pre, pt, nt), g0 in zip(prompts, base):
                gp = gap(pre, pt, nt, global_last, +al) - g0
                gm = gap(pre, pt, nt, global_last, -al) - g0
                ok.append(gp > 0 and gm < 0)
        causal[b] = float(np.mean(ok))

    result = {
        "model": MODEL, "layer": L, "topics": n,
        "mean_pairwise_cos": float(np.mean(cs)), "min_pairwise_cos": float(np.min(cs)),
        "mean_cos_to_global": float(np.mean(list(cos_global.values()))),
        "cos_to_global": cos_global,
        "mean_transfer": float(np.mean(trans)), "min_transfer": float(np.min(trans)),
        "causal_by_topic": causal, "mean_causal": float(np.mean(list(causal.values()))) if causal else 0.0,
        "note": "within-topic sentiment; high pairwise cos / transfer / causal = the ideal is the same along the topic axis",
    }
    (out / f"within_topic_L{L}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("topics", "mean_pairwise_cos", "min_pairwise_cos",
                                             "mean_cos_to_global", "mean_transfer", "min_transfer",
                                             "mean_causal")}, indent=2))
    print("lowest causal topics:", sorted(causal.items(), key=lambda kv: kv[1])[:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
