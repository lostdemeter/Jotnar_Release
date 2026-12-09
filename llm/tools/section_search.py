#!/usr/bin/env python3
"""Behavioral section search + cone geometry.

Reverse is a canonical section of the fiber of F: prose -> code. The min-norm
section fails behaviorally; a real fiber point sometimes works. This script:

  1. section search: sample the fiber (null-space / data / random), generate, and
     measure the prose rate, success rate (>=1 prose), and draws-to-first-prose;
  2. cone geometry: PCA of the within-task prose variations, then test which
     fiber directions are prose-like (the prose sub-cone) vs random.

    python llm/tools/section_search.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
HE = "/tmp/opencode/humaneval.jsonl"
CODE_RE = re.compile(r"\b(def|return|import|class|for|while)\b|```")
PROSE_FRAMES = [
    ("Explain in plain English how to solve this task:", "Explanation:"),
    ("Describe what this function should do:", "Description:"),
    ("Summarize the task in simple terms:", "Summary:"),
    ("What is the goal of this function?", "Goal:"),
    ("Write a short natural-language explanation of", "Explanation:"),
]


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


def load_tasks():
    pairs = []
    for line in Path(HE).read_text().splitlines():
        it = json.loads(line)
        m = re.search(r'"""(.*?)"""', it["prompt"], re.S)
        nl = m.group(1) if m else it["prompt"]
        nl = "\n".join(l for l in nl.splitlines() if not l.strip().startswith(">>>")).strip()
        if len(nl) > 20:
            pairs.append(nl[:400])
    rng = np.random.default_rng(0)
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    ntr = int(round(0.75 * len(pairs)))
    return pairs[:ntr], pairs[ntr:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "section-search"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model)
    tr, te = load_tasks()

    def code_prompt(t): return f"Write a Python function for this task:\n{t}\n\nCode:\n"
    def prose_prompt(t, i): return f"{PROSE_FRAMES[i][0]}\n{t}\n\n{PROSE_FRAMES[i][1]}\n"

    def last_hidden(prompts):
        H = np.zeros((len(prompts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(prompts), 8):
                chunk = prompts[i:i + 8]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=320).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                idx = enc["attention_mask"].sum(1).long() - 1
                H[i:i + len(chunk)] = hs[torch.arange(len(chunk)), idx].cpu().numpy()
        return H

    K = len(PROSE_FRAMES)
    Ptr = np.stack([last_hidden([prose_prompt(t, k) for t in tr]) for k in range(K)])
    Ctr = last_hidden([code_prompt(t) for t in tr])
    mp = Ptr.reshape(-1, Ptr.shape[-1]).mean(0)
    mc = Ctr.mean(0)
    X = Ptr.reshape(-1, Ptr.shape[-1]) - mp
    Y = np.repeat(Ctr - mc, K, axis=0)
    lam = 1e-2 * np.trace(X.T @ X) / X.shape[1]
    F = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)
    Fpinv = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T)
    U, S, Vt = np.linalg.svd(F, full_matrices=False)
    null_dirs = Vt[np.argsort(S)[:128]]          # bottom singular directions
    energy = np.cumsum(S ** 2) / np.sum(S ** 2)

    Pte = np.stack([last_hidden([prose_prompt(t, k) for t in te]) for k in range(K)])
    Cte = last_hidden([code_prompt(t) for t in te])
    phat = (Cte - mc) @ Fpinv + mp
    cone_radius = float(np.mean([np.linalg.norm(Pte[:, i] - Pte[:, i].mean(0), axis=1).mean() for i in range(len(te))]))

    with torch.no_grad():
        probe = torch.tensor([tok(code_prompt("add two numbers"))["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def make_hook(delta):
        tv = torch.tensor(delta, dtype=torch.bfloat16, device=a.device)

        def hook(module, inp, output):
            def add(h):
                h = h.clone()
                h[:, -1, :] = h[:, -1, :] + tv[None, :] if h.ndim == 3 else h[-1, :] + tv
                return h
            return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
        return hook

    def gen_prose(prompt, delta):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if delta is not None:
            handle = layers[L - 1].register_forward_hook(make_hook(delta))
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return 1.0 if not CODE_RE.search(tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)) else 0.0

    rng = np.random.default_rng(11)

    def sample_points(kind, i):
        c = Cte[i]
        if kind == "canonical":
            return [phat[i]]
        if kind == "data":
            return [Pte[k, i] for k in range(K)]
        if kind == "null":
            pts = []
            for _ in range(a.samples):
                coef = rng.standard_normal(len(null_dirs))
                p = phat[i] + 0.5 * cone_radius * (coef @ null_dirs) / np.sqrt(len(null_dirs))
                pts.append(p)
            return pts
        # random direction
        return [phat[i] + 0.5 * cone_radius * unit(rng.standard_normal(len(phat[i]))) for _ in range(a.samples)]

    search = {}
    for kind in ("canonical", "data", "null", "random"):
        rates, success, draws, resid = [], [], [], []
        for i, t in enumerate(te[:16]):
            pts = sample_points(kind, i)
            outcomes = []
            for p in pts:
                outcomes.append(gen_prose(code_prompt(t), p - Cte[i]))
                resid.append(float(np.linalg.norm((p - mp) @ F + mc - Cte[i])))
            rates.extend(outcomes)
            success.append(1.0 if max(outcomes) > 0 else 0.0)
            first = next((j for j, x in enumerate(outcomes) if x > 0), None)
            draws.append(first if first is not None else 99)
        search[kind] = {"prose_rate": float(np.mean(rates)), "success_rate": float(np.mean(success)),
                        "mean_draws_to_first": float(np.mean(draws)), "fiber_residual": float(np.mean(resid))}

    # cone geometry: PCA of within-task prose variations
    diffs = np.concatenate([Pte[:, i] - Pte[:, i].mean(0) for i in range(len(te))], axis=0)
    diffs = diffs - diffs.mean(0)
    _, Sd, Vtd = np.linalg.svd(diffs, full_matrices=False)
    prose_dirs = Vtd[:4]
    cone = {}
    for j, u in enumerate(prose_dirs):
        for scale in (0.5, 1.0, 2.0):
            rates = []
            for i, t in enumerate(te[:12]):
                p = phat[i] + scale * cone_radius * u
                rates.append(gen_prose(code_prompt(t), p - Cte[i]))
            cone[f"pc{j+1}_s{scale}"] = float(np.mean(rates))
    for j in range(2):
        rates = []
        for i, t in enumerate(te[:12]):
            u = unit(rng.standard_normal(len(phat[i])))
            p = phat[i] + 1.0 * cone_radius * u
            rates.append(gen_prose(code_prompt(t), p - Cte[i]))
        cone[f"random_{j+1}"] = float(np.mean(rates))

    result = {
        "model": a.model, "layer": L, "tasks_test": len(te), "cone_radius": cone_radius,
        "effective_rank_90": int(np.searchsorted(energy, 0.90) + 1),
        "section_search": search,
        "cone_geometry": cone,
        "note": "behavioral section search over the fiber + prose-cone directions; measurement",
    }
    (out / f"section_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
