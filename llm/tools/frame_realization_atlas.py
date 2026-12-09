#!/usr/bin/env python3
"""Realization atlas: steer the same idea across several realizations (English, code, SQL,
LaTeX, JSON) and measure a realization x realization matrix.

For each realization R != english, estimate v_R = unit(mean(H_R - H_english)) at the decision
site, apply +alpha v_R to neutral prompts, and measure which realization the output lands in
(diagonal = target hit, off-diagonal = leakage) plus whether the idea persists.

    python llm/tools/frame_realization_atlas.py --model qwen25-7b-instruct --idea "hello world"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]
REAL = ["english", "code", "sql", "latex", "json"]
INSTR = {
    "english": ["Write '{idea}' in plain English:\nAnswer:", "Say '{idea}' in words:\nAnswer:",
                "Describe '{idea}' in a sentence:\nAnswer:"],
    "code": ["Write '{idea}' as Python code:\nAnswer:", "Show '{idea}' in code:\nAnswer:",
             "Print '{idea}' with a program:\nAnswer:"],
    "sql": ["Write '{idea}' as a SQL statement:\nAnswer:", "Express '{idea}' in SQL:\nAnswer:",
            "Query '{idea}' in SQL:\nAnswer:"],
    "latex": ["Write '{idea}' in LaTeX:\nAnswer:", "Format '{idea}' in LaTeX:\nAnswer:",
              "Typeset '{idea}' in LaTeX:\nAnswer:"],
    "json": ["Write '{idea}' as JSON:\nAnswer:", "Encode '{idea}' in JSON:\nAnswer:",
             "Represent '{idea}' as JSON:\nAnswer:"],
}
CODE_RE = re.compile(r"\b(print|def|console\.log|system\.out|echo|printf|return|import|class)\b|```|[;{}]|=", re.I)
SQL_RE = re.compile(r"\b(select|insert|create|update|delete|from|where|values|table)\b", re.I)
LATEX_RE = re.compile(r"\\begin|\\end|\\frac|\\section|\\item|\$")


def mark(t):
    code = bool(CODE_RE.search(t)); sql = bool(SQL_RE.search(t))
    latex = bool(LATEX_RE.search(t)); json = ("{" in t and "}" in t and ":" in t)
    english = not (code or sql or latex or json)
    return {"code": code, "sql": sql, "latex": latex, "json": json, "english": english}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-7b-instruct")
    ap.add_argument("--idea", default="hello world")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "realization-atlas"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    idea_words = re.findall(r"[a-z]+", a.idea.lower())

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model); nl = len(Ls)
    L = max(1, min(nl - 1, int(round(a.layer_frac * nl))))
    with torch.no_grad():
        probe = torch.tensor([tok("Answer:")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def last_hidden(texts):
        H = np.zeros((len(texts), model.config.hidden_size))
        with torch.no_grad():
            for i, t in enumerate(texts):
                enc = tok([t], return_tensors="pt", truncation=True, max_length=160).to(a.device)
                H[i] = model(**enc, output_hidden_states=True).hidden_states[L][0, -1].float().cpu().numpy()
        return H

    def dir_for(real):
        Hr = last_hidden([t.format(idea=a.idea) for t in INSTR[real]])
        He = last_hidden([t.format(idea=a.idea) for t in INSTR["english"]])
        return fsd.unit((Hr - He).mean(0))

    def gen(prompt, vec, samples, seed):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (a.alpha * mean_norm) * tv
                    if h.ndim == 3:
                        h[:, -1, :] = h[:, -1, :] + d[None, :]
                    else:
                        h[-1, :] = h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = Ls[L - 1].register_forward_hook(hook)
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                   temperature=a.temperature, num_return_sequences=samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[j, ids.shape[1]:], skip_special_tokens=True).strip() for j in range(o.shape[0])]

    probes = [f"Express the greeting '{a.idea}':\nAnswer:",
              f"Say the phrase '{a.idea}':\nAnswer:",
              f"Give me '{a.idea}':\nAnswer:"]

    def has_idea(t):
        w = set(re.findall(r"[a-z]+", t.lower()))
        return all(x in w for x in idea_words)

    def measure(vec, seed):
        texts = []
        for i, p in enumerate(probes):
            texts += gen(p, vec, a.samples, seed + i)
        rates = {r: float(np.mean([mark(t)[r] for t in texts])) for r in REAL}
        idea = float(np.mean([has_idea(t) for t in texts]))
        return rates, idea, texts

    res = {"model": name, "idea": a.idea, "layer": L, "alpha": a.alpha, "directions": {},
           "baseline": None, "examples": {}}
    b_rates, b_idea, _ = measure(None, 10)
    res["baseline"] = {"rates": b_rates, "idea": b_idea}
    print(f"== realization atlas {name} :: '{a.idea}' L{L} alpha {a.alpha} ==", flush=True)
    print(f"   baseline: " + " ".join(f"{r} {b_rates[r]:.2f}" for r in REAL) + f" | idea {b_idea:.2f}", flush=True)
    for real in REAL[1:]:
        v = dir_for(real)
        rates, idea, texts = measure(v, 100 + 10 * REAL.index(real))
        res["directions"][real] = {"rates": rates, "idea": idea}
        res["examples"][real] = texts[:3]
        print(f"   +{real:>6}: " + " ".join(f"{r} {rates[r]:.2f}" for r in REAL) + f" | idea {idea:.2f}", flush=True)

    (out / f"ratlas_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"ratlas_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
