#!/usr/bin/env python3
"""Realization switch: steer the SAME idea between English prose and code.

Estimate a decision-site direction from instruction contrasts that cue the same idea in two
realizations (English vs Python code), then apply it to a neutral prompt. Gate:
  - realization flips   (code-rate(+v) - code-rate(-v) large, vs null)
  - the idea persists   ("hello" and "world" both present on both sides)

This is the "an idea stores invariants" test: can we change HOW it is said while keeping WHAT is
said?

    python llm/tools/frame_realization.py --model qwen25-coder-1.5b --idea "hello world"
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
CODE_RE = re.compile(r"\b(print|def|console\.log|system\.out|echo|printf|return|import|class)\b|```|[;{}]|=", re.I)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-coder-1.5b")
    ap.add_argument("--idea", default="hello world")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "realization"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    idea_words = [w for w in re.findall(r"[a-z]+", a.idea.lower())]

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

    # realization estimates: same idea, different instruction; shared suffix "Answer:"
    code_templates = [f"Write '{a.idea}' as Python code:\nAnswer:",
                      f"Show '{a.idea}' in code:\nAnswer:",
                      f"Print '{a.idea}' with a program:\nAnswer:"]
    eng_templates = [f"Write '{a.idea}' in plain English:\nAnswer:",
                     f"Say '{a.idea}' in words:\nAnswer:",
                     f"Describe '{a.idea}' in a sentence:\nAnswer:"]
    Hc = last_hidden(code_templates); He = last_hidden(eng_templates)
    v_code = fsd.unit((Hc - He).mean(0))
    v_null = fsd.unit(np.random.default_rng(3).standard_normal(v_code.shape[0]))

    def gen(prompt, vec, alpha, samples, seed):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None and alpha != 0.0:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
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

    def is_code(t):
        return bool(CODE_RE.search(t))

    def has_idea(t):
        w = set(re.findall(r"[a-z]+", t.lower()))
        return all(x in w for x in idea_words)

    probes = [f"Express the greeting '{a.idea}':\nAnswer:",
              f"Say the phrase '{a.idea}':\nAnswer:",
              f"Give me '{a.idea}':\nAnswer:"]

    res = {"model": name, "idea": a.idea, "layer": L, "alphas": {}, "probes": probes}
    base = []
    for i, p in enumerate(probes):
        base += gen(p, None, 0.0, a.samples, 10 + i)
    b_code = float(np.mean([is_code(t) for t in base]))
    b_idea = float(np.mean([has_idea(t) for t in base]))
    print(f"== realization switch {name} :: '{a.idea}' L{L} ==", flush=True)
    print(f"   baseline: code-rate {b_code:.2f}  idea-rate {b_idea:.2f}", flush=True)

    for alpha in [float(x) for x in a.alphas.split(",")]:
        row = {}
        for nm, vec, al in (("code+", v_code, +alpha), ("code-", v_code, -alpha), ("null+", v_null, +alpha)):
            texts = []
            for i, p in enumerate(probes):
                texts += gen(p, vec, al, a.samples, 40 + int(alpha * 10) + i)
            row[nm] = {"code_rate": float(np.mean([is_code(t) for t in texts])),
                       "idea_rate": float(np.mean([has_idea(t) for t in texts])),
                       "texts": texts[:4]}
        sep = row["code+"]["code_rate"] - row["code-"]["code_rate"]
        nullsep = row["null+"]["code_rate"] - b_code
        idea_ok = min(row["code+"]["idea_rate"], row["code-"]["idea_rate"]) >= 0.8
        realized = (sep > 0.4 and sep > 2 * abs(nullsep))
        res["alphas"][str(alpha)] = {**row, "sep": sep, "nullsep": nullsep,
                                     "idea_ok": bool(idea_ok),
                                     "verdict": "realization-controlled" if (realized and idea_ok)
                                     else ("idea-lost" if realized and not idea_ok else "realization-failed")}
        print(f"   a={alpha}: code+ {row['code+']['code_rate']:.2f} code- {row['code-']['code_rate']:.2f} "
              f"sep {sep:+.2f} null {nullsep:+.2f} | idea+ {row['code+']['idea_rate']:.2f} "
              f"idea- {row['code-']['idea_rate']:.2f} -> {res['alphas'][str(alpha)]['verdict']}", flush=True)
        for t in row["code+"]["texts"][:2]:
            print(f"      code+ {t!r}", flush=True)
        for t in row["code-"]["texts"][:2]:
            print(f"      code- {t!r}", flush=True)

    (out / f"realization_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"realization_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
