#!/usr/bin/env python3
"""Nonlinear fiber: is the prose->code fiber smaller with a learned decoder?

Fit a small MLP F: prose decision-state -> code decision-state and compare with the
linear F:

  - held-out reconstruction MSE (linear vs MLP);
  - local sensitivity spectrum via finite differences ||J u|| on random directions
    (how many directions are near-null = the fiber width);
  - nonlinear canonical section: minimise ||F(p) - c||^2 + lambda||p - mp||^2 and
    generate from it (is the optimised section behavioral?).

    python llm/tools/nonlinear_fiber.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct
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
FRAMES = [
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
    return pairs[:122], pairs[122:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "nonlinear-fiber"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    L = a.layer

    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model)
    tr, te = load_tasks()

    def code_prompt(t): return f"Write a Python function for this task:\n{t}\n\nCode:\n"
    def prose_prompt(t, i): return f"{FRAMES[i][0]}\n{t}\n\n{FRAMES[i][1]}\n"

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

    K = len(FRAMES)
    Ptr = np.stack([last_hidden([prose_prompt(t, k) for t in tr]) for k in range(K)])
    Ctr = last_hidden([code_prompt(t) for t in tr])
    Pte = np.stack([last_hidden([prose_prompt(t, k) for t in te]) for k in range(K)])
    Cte = last_hidden([code_prompt(t) for t in te])
    mp = Ptr.reshape(-1, Ptr.shape[-1]).mean(0); mc = Ctr.mean(0)
    Xtr = (Ptr.reshape(-1, Ptr.shape[-1]) - mp).astype(np.float32)
    Ytr = np.repeat(Ctr - mc, K, axis=0).astype(np.float32)
    Xte = (Pte.reshape(-1, Pte.shape[-1]) - mp).astype(np.float32)
    Yte = np.repeat(Cte - mc, K, axis=0).astype(np.float32)

    # linear F
    lam = 1e-2 * np.trace(Xtr.astype(np.float64).T @ Xtr) / Xtr.shape[1]
    Fl = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    lin_mse = float(np.mean(np.sum((Xte @ Fl - Yte) ** 2, axis=1)))

    # MLP
    class MLP(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, d))
        def forward(self, x):
            return self.net(x)

    d = Xtr.shape[1]
    mlp = MLP(d).to(a.device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-4) if hasattr(torch.optim, "AdamW") else torch.optim.Adam(mlp.parameters(), lr=1e-3)
    Xtr_t = torch.tensor(Xtr, device=a.device); Ytr_t = torch.tensor(Ytr, device=a.device)
    for step in range(a.steps):
        idx = torch.randint(0, len(Xtr_t), (128,))
        loss = torch.mean(torch.sum((mlp(Xtr_t[idx]) - Ytr_t[idx]) ** 2, dim=1))
        opt.zero_grad(); loss.backward(); opt.step()
    mlp.eval()
    with torch.no_grad():
        pred_te = mlp(torch.tensor(Xte, device=a.device)).cpu().numpy()
    mlp_mse = float(np.mean(np.sum((pred_te - Yte) ** 2, axis=1)))

    # sensitivity spectrum via finite differences
    def sens(Ffn, x, n=64, eps=1e-2):
        rng = np.random.default_rng(0)
        out = []
        with torch.no_grad():
            base = Ffn(x)
        for _ in range(n):
            u = unit(rng.standard_normal(x.shape[0]))
            with torch.no_grad():
                du = (Ffn(x + eps * torch.tensor(u, dtype=torch.float32, device=a.device)) - base) / eps
            out.append(float(torch.norm(du).cpu()))
        return np.array(out)

    Fmlp = lambda z: mlp(z[None, :])[0]
    lin_stats, mlp_stats, null_frac_mlp, null_frac_lin = [], [], [], []
    for i in range(min(8, len(te))):
        x = torch.tensor(Xte[i], dtype=torch.float32, device=a.device)
        sl = sens(lambda z: torch.tensor((z.cpu().numpy() @ Fl), dtype=torch.float32, device=a.device), x)
        sm = sens(Fmlp, x)
        lin_stats.append(np.median(sl)); mlp_stats.append(np.median(sm))
        null_frac_lin.append(float(np.mean(sl < 0.25 * np.median(sl))))
        null_frac_mlp.append(float(np.mean(sm < 0.25 * np.median(sm))))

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

    # nonlinear canonical section: optimise p for F(p)=c with min norm
    sec = []
    for i in range(min(8, len(te))):
        c = torch.tensor(Cte[i] - mc, dtype=torch.float32, device=a.device)
        p = torch.tensor(mp.astype(np.float32), device=a.device, requires_grad=True)
        opt2 = torch.optim.Adam([p], lr=0.1)
        for _ in range(300):
            pred = mlp((p - torch.tensor(mp, dtype=torch.float32, device=a.device))[None, :])[0]
            loss = torch.sum((pred - c) ** 2) + 1e-2 * torch.sum((p - torch.tensor(mp, dtype=torch.float32, device=a.device)) ** 2)
            opt2.zero_grad(); loss.backward(); opt2.step()
        sec.append(gen_prose(code_prompt(te[i]), (p.detach() - torch.tensor(Cte[i], dtype=torch.float32, device=a.device)).cpu().numpy()))

    result = {
        "model": a.model, "layer": L, "hidden": 256, "steps": a.steps,
        "mse_linear": lin_mse, "mse_mlp": mlp_mse,
        "sensitivity": {
            "median_linear": float(np.mean(lin_stats)), "median_mlp": float(np.mean(mlp_stats)),
            "null_frac_linear": float(np.mean(null_frac_lin)), "null_frac_mlp": float(np.mean(null_frac_mlp)),
        },
        "nonlinear_section_prose_rate": float(np.mean(sec)),
        "note": "MLP prose->code fiber vs linear; measurement",
    }
    (out / f"nonlinear_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
