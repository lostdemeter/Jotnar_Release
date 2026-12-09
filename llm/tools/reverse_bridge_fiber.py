#!/usr/bin/env python3
"""Reverse bridge as a canonical section of a fiber.

Forward (prose -> code) is a path and works (+v at the decision site switches a
neutral prompt to code). The reverse is not the inverse: many prose explanations
map to the same code, so the preimage is a fiber (a cone of possibilities). A
single reverse direction (-v) is one member of a section, not the inverse; the
canonical section is the min-norm preimage (pseudoinverse).

Measured here:
  - fit F: prose decision-state -> code decision-state (ridge) on train tasks;
  - fiber: within-task spread of F(prose variants) vs between-task spread;
  - cone: within-task spread of the prose variants themselves;
  - spectrum of F: effective rank / near-null directions (the fiber);
  - reverse generation: baseline, -v, canonical section F^+ c, random prose
    state, random direction. Does the output become prose?

    python llm/tools/reverse_bridge_fiber.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct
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
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "reverse-fiber"))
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
    Ptr = np.stack([last_hidden([prose_prompt(t, k) for t in tr]) for k in range(K)])  # K x ntr x d
    Ctr = last_hidden([code_prompt(t) for t in tr])                                    # ntr x d

    mp = Ptr.reshape(-1, Ptr.shape[-1]).mean(0)
    mc = Ctr.mean(0)
    X = (Ptr.reshape(-1, Ptr.shape[-1]) - mp)          # (K*ntr, d) prose
    Y = np.repeat(Ctr - mc, K, axis=0)                 # (K*ntr, d) code
    lam = 1e-2 * np.trace(X.T @ X) / X.shape[1]
    F = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)   # prose -> code
    Fpinv = np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T)   # code -> prose (pseudoinverse)

    # fiber / cone metrics on held-out tasks
    Pte = np.stack([last_hidden([prose_prompt(t, k) for t in te]) for k in range(K)])  # K x nte x d
    Cte = last_hidden([code_prompt(t) for t in te])
    Fp = (Pte.reshape(-1, Pte.shape[-1]) - mp) @ F + mc
    Fp = Fp.reshape(K, len(te), -1)
    means = Fp.mean(0)

    def spread(A):  # mean pairwise euclidean distance over first axis
        n = A.shape[0]
        if n < 2:
            return 0.0
        ds = [np.linalg.norm(A[i] - A[j]) for i in range(n) for j in range(i + 1, n)]
        return float(np.mean(ds))

    within_f = float(np.mean([spread(Fp[:, i]) for i in range(len(te))]))
    between_f = float(np.mean([np.linalg.norm(means[i] - means[j]) for i in range(len(te)) for j in range(i + 1, len(te))]))
    within_p = float(np.mean([spread(Pte[:, i]) for i in range(len(te))]))
    between_p = float(np.mean([np.linalg.norm((Pte[:, i].mean(0) - Pte[:, j].mean(0))) for i in range(len(te)) for j in range(i + 1, len(te))]))

    sv = np.linalg.svd(F, compute_uv=False)
    energy = np.cumsum(sv ** 2) / np.sum(sv ** 2)
    rank90 = int(np.searchsorted(energy, 0.90) + 1)
    rank95 = int(np.searchsorted(energy, 0.95) + 1)

    # canonical section distance to the prose cone
    phat = (Cte - mc) @ Fpinv + mp
    canon_dist = float(np.mean([np.linalg.norm(phat[i] - Pte[:, i].mean(0)) for i in range(len(te))]))
    cone_rad = float(np.mean([np.linalg.norm(Pte[:, i] - Pte[:, i].mean(0), axis=1).mean() for i in range(len(te))]))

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

    def gen(prompt, delta):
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
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    v = unit((Ctr - Ptr.mean(0)).mean(0))   # forward prose->code direction at the decision site
    rng = np.random.default_rng(7)
    conds = {}
    for name in ("base", "minus_v", "canonical", "random_prose", "random_dir"):
        rates, examples = [], []
        for i, t in enumerate(te[:16]):
            hp = Pte[:, i]                       # prose cone for this task
            if name == "base":
                delta = None
            elif name == "minus_v":
                delta = -(a.alpha * mean_norm) * v
            elif name == "canonical":
                delta = phat[i] - Cte[i]
            elif name == "random_prose":
                delta = hp[rng.integers(0, K)] - Cte[i]
            else:
                delta = (a.alpha * mean_norm) * unit(rng.standard_normal(v.shape[0]))
            txt = gen(code_prompt(t), delta)
            rates.append(0.0 if CODE_RE.search(txt) else 1.0)   # 1.0 = prose
            if len(examples) < 3:
                examples.append(txt)
        conds[name] = {"prose_rate": float(np.mean(rates)), "examples": examples}

    result = {
        "model": a.model, "layer": L, "tasks_test": len(te), "prose_frames": K,
        "fiber": {
            "within_task_spread_code": within_f, "between_task_spread_code": between_f,
            "within_over_between_code": within_f / (between_f + 1e-30),
            "within_task_spread_prose": within_p, "between_task_spread_prose": between_p,
            "within_over_between_prose": within_p / (between_p + 1e-30),
            "effective_rank_90": rank90, "effective_rank_95": rank95, "dim": int(F.shape[0]),
        },
        "canonical_section": {"canonical_to_cone_center": canon_dist, "cone_radius": cone_rad},
        "reverse_generation": conds,
        "note": "reverse = canonical section of a fiber; prose_rate = 1 - code rate",
    }
    (out / f"reverse_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
