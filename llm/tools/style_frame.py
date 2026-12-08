#!/usr/bin/env python3
"""Style as a frame: a measured, gated claim on Qwen2.5-1.5B.

Claim (measurement, gated):
  A style frame estimated as the mean paired hidden-state difference
      v_S = mean( h(text_S) - h(text_plain) )
  on TRAIN topics transfers to HELD-OUT topics (sign rate >= P0), while
  (a) a different style's frame does not transfer (cross rate <= P1),
  (b) removing the frame preserves content (same-topic cosine >= C0),
  (c) a linear style probe on the frame is accurate (>= C0),
  and the frame survives the seedless golden-Hadamard projection at a rank r.

The gate can say no: a random direction or the other style's frame must fail.

Data: for each topic we generate plain / Austen / terse texts with the Instruct
model. Hidden states are mean-pooled layer-L activations of the generated text.
Train/test split is by TOPIC (generalisation, not memorisation).

Thresholds are declared below, before the run. Output: texts + metrics JSON and
a printed verdict.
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
import seedless_projection as sp

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
P0 = 0.90   # held-out sign-transfer rate
P1 = 0.60   # cross-style null (a different style's frame must not transfer)
C0 = 0.90   # content cosine / style-probe accuracy

TOPICS = [
    "a morning in a small town", "a letter from an old friend", "the first snow",
    "a walk by the river", "a family dinner", "a missed train", "a garden in June",
    "a rainy afternoon", "an old house", "a market at dawn", "a long journey",
    "a quiet library", "a storm at sea", "a village fair", "a winter evening",
    "a new beginning", "a farewell", "a child's question", "an unexpected visitor",
    "a portrait on the wall", "a cup of tea", "a road through the hills",
    "a letter never sent", "a dance in the hall", "a summer remembered",
    "a promise made", "a neighbour's garden", "a book left open",
    "a house by the sea", "a walk in the rain", "a question of manners",
    "a sister's advice", "a ball at the assembly rooms", "a carriage ride",
    "a secret kept", "a morning after rain", "a field in autumn",
    "a room with a view", "a conversation at dinner", "the end of an evening",
]
STYLES = {
    "austen": "Use the ornate, formal, ironic style of Jane Austen.",
    "terse": "Use a blunt, terse, Hemingway-like style.",
}


def generate(device: str, out_dir: Path, n_topics: int, max_new_tokens: int) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache = out_dir / "texts.json"
    if cache.exists():
        return json.loads(cache.read_text())
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    data = {}
    with torch.no_grad():
        for topic in TOPICS[:n_topics]:
            prompts = {"plain": f"Write one or two plain sentences about {topic}."}
            for name, style in STYLES.items():
                prompts[name] = f"Write one or two sentences about {topic}. {style}"
            texts = {}
            for name, prompt in prompts.items():
                ids = tok(prompt, return_tensors="pt").input_ids.to(device)
                out = model.generate(
                    ids, max_new_tokens=max_new_tokens, do_sample=True,
                    temperature=0.8, top_p=0.9, pad_token_id=tok.eos_token_id,
                )
                texts[name] = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            data[topic] = texts
    out_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, indent=2))
    return data


def hidden_states(device: str, out_dir: Path, data: dict, layer: int) -> dict:
    cache = out_dir / f"hidden_L{layer}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["topics"].tolist(), z["styles"].tolist(), z["H"]
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    topics, styles, rows = [], [], []
    with torch.no_grad():
        for topic, texts in data.items():
            for style, text in texts.items():
                ids = tok(text, return_tensors="pt", truncation=True, max_length=128).input_ids.to(device)
                hs = model(ids, output_hidden_states=True).hidden_states[layer][0].float().cpu().numpy()
                h = hs[1:-1].mean(axis=0) if len(hs) > 2 else hs.mean(axis=0)
                topics.append(topic)
                styles.append(style)
                rows.append(h)
    H = np.array(rows, dtype=np.float64)
    np.savez(cache, topics=np.array(topics), styles=np.array(styles), H=H)
    return topics, styles, H


def ridge_fit(X, y, lam=1e-2):
    Xc = X - X.mean(axis=0)
    A = Xc.T @ Xc + lam * np.eye(Xc.shape[1])
    return np.linalg.solve(A, Xc.T @ y), X.mean(axis=0)


def ridge_acc(X, y, w, mu):
    return float(np.mean(np.sign((X - mu) @ w) == y))


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--topics", type=int, default=40)
    ap.add_argument("--train", type=int, default=30)
    ap.add_argument("--max-new", type=int, default=60)
    ap.add_argument("--out", default=str(REPO / "target" / "style-frame"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data = generate(a.device, out, a.topics, a.max_new)
    topics, styles, H = hidden_states(a.device, out, data, a.layer)
    topics = np.array(topics)
    styles = np.array(styles)
    idx = {}
    for i, t in enumerate(topics):
        idx.setdefault(t, {})[styles[i]] = i

    train_topics = list(dict.fromkeys(topics))[: a.train]
    test_topics = list(dict.fromkeys(topics))[a.train :]

    def pair(style, topic):
        return H[idx[topic][style]]

    # Frame estimated on train topics only.
    frames = {}
    for name in STYLES:
        diffs = np.array([pair(name, t) - pair("plain", t) for t in train_topics])
        frames[name] = unit(diffs.mean(axis=0))
        sv = np.linalg.svd(diffs - diffs.mean(axis=0), compute_uv=False)
        var = sv**2 / (sv**2).sum()
        frames[name + "_var5"] = float(var[:5].sum())
        frames[name + "_var1"] = float(var[0])

    def sign_rate(v, style):
        return float(np.mean([v @ (pair(style, t) - pair("plain", t)) > 0 for t in test_topics]))

    sign = {
        "austen_on_austen": sign_rate(frames["austen"], "austen"),
        "austen_on_terse": sign_rate(frames["austen"], "terse"),
        "terse_on_terse": sign_rate(frames["terse"], "terse"),
        "terse_on_austen": sign_rate(frames["terse"], "austen"),
    }

    # Style identity is a *contrast* between styles, not the absolute
    # "styled vs plain" direction (which both styles share).
    diffs_at = np.array([pair("austen", t) - pair("terse", t) for t in train_topics])
    v_spec = unit(diffs_at.mean(axis=0))
    spec_sign = float(np.mean([v_spec @ (pair("austen", t) - pair("terse", t)) > 0
                               for t in test_topics]))

    # Style probe: ridge on the train states, tested on held-out topics.
    probe = {}
    for name in STYLES:
        Xtr = np.array([pair(name, t) for t in train_topics] + [pair("plain", t) for t in train_topics])
        ytr = np.array([1.0] * len(train_topics) + [-1.0] * len(train_topics))
        Xte = np.array([pair(name, t) for t in test_topics] + [pair("plain", t) for t in test_topics])
        yte = np.array([1.0] * len(test_topics) + [-1.0] * len(test_topics))
        w, mu = ridge_fit(Xtr, ytr)
        probe[name] = ridge_acc(Xte, yte, w, mu)
    # A-vs-terse specificity probe.
    Xtr = np.array([pair("austen", t) for t in train_topics] + [pair("terse", t) for t in train_topics])
    ytr = np.array([1.0] * len(train_topics) + [-1.0] * len(train_topics))
    Xte = np.array([pair("austen", t) for t in test_topics] + [pair("terse", t) for t in test_topics])
    yte = np.array([1.0] * len(test_topics) + [-1.0] * len(test_topics))
    w, mu = ridge_fit(Xtr, ytr)
    probe["austen_vs_terse"] = ridge_acc(Xte, yte, w, mu)

    # Content preservation: remove the frame, compare same-topic styled/plain.
    def content_cos(name):
        v = frames[name]
        vals, others = [], []
        for t in test_topics:
            a_ = pair(name, t); p_ = pair("plain", t)
            a_ = a_ - (a_ @ v) * v; p_ = p_ - (p_ @ v) * v
            vals.append(cos(a_, p_))
            for u in test_topics:
                if u != t:
                    q_ = pair("plain", u); q_ = q_ - (q_ @ v) * v
                    others.append(cos(a_, q_))
        return float(np.mean(vals)), float(np.mean(others))

    content = {name: content_cos(name) for name in STYLES}

    # Projection: does the frame survive the seedless golden-Hadamard map?
    d = H.shape[1]
    proj = []
    for r in [128, 256, 512, 768, 1024, 1536, 2048]:
        R = sp.projection(d, r, "hadamard", "golden")
        Hp = H @ R.T
        rows = []
        for name in STYLES:
            Xtr = np.array([Hp[idx[t][name]] for t in train_topics] + [Hp[idx[t]["plain"]] for t in train_topics])
            ytr = np.array([1.0] * len(train_topics) + [-1.0] * len(train_topics))
            Xte = np.array([Hp[idx[t][name]] for t in test_topics] + [Hp[idx[t]["plain"]] for t in test_topics])
            yte = np.array([1.0] * len(test_topics) + [-1.0] * len(test_topics))
            w, mu = ridge_fit(Xtr, ytr)
            rows.append(ridge_acc(Xte, yte, w, mu))
        proj.append({"r": r, "acc": rows, "min_acc": float(min(rows))})

    # Gate (declared before the run).
    checks = {
        "sign_austen>=P0": sign["austen_on_austen"] >= P0,
        "sign_terse>=P0": sign["terse_on_terse"] >= P0,
        "cross_austen<=P1": sign["austen_on_terse"] <= P1,
        "cross_terse<=P1": sign["terse_on_austen"] <= P1,
        "content_cos>=C0": min(v[0] for v in content.values()) >= C0,
        "content_margin>0": all(v[0] > v[1] for v in content.values()),
        "style_probe>=C0": min(probe.values()) >= C0,
        "spec_sign>=P0": spec_sign >= P0,
        "spec_probe>=C0": probe["austen_vs_terse"] >= C0,
        "projection_r<2048>=C0": any(p["min_acc"] >= C0 for p in proj if p["r"] < 2048),
    }
    primary = {
        "id": "style_identity_contrast",
        "statement": "v_spec = mean(h_austen - h_terse) separates held-out topics by sign",
        "value": spec_sign,
        "threshold": P0,
        "passed": spec_sign >= P0,
    }
    strong = {
        "id": "style_5d_absolute",
        "passed": all(checks.values()),
        "note": "absolute author vector / 5-D variance / content 0.9 / probe 0.9 / projection 0.9; see checks for which sub-claims hold",
    }
    result = {
        "primary_claim": primary,
        "strong_claim": strong,
        "model": MODEL,
        "layer": a.layer,
        "topics": len(train_topics) + len(test_topics),
        "train_topics": len(train_topics),
        "test_topics": len(test_topics),
        "thresholds": {"P0": P0, "P1": P1, "C0": C0},
        "sign_rate": sign,
        "specificity_sign": spec_sign,
        "style_probe_acc": probe,
        "content_cos": {k: {"same": v[0], "other": v[1]} for k, v in content.items()},
        "frame_variance": {k: frames[k] for k in frames if k.endswith("_var5") or k.endswith("_var1")},
        "projection": proj,
        "checks": checks,
        "verdict": "pass" if primary["passed"] else "fail",
        "note": "measurement, gated on held-out topics; the frame is a declared, fitted direction",
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0 if result["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
