#!/usr/bin/env python3
"""Decision-site / instruction-style modality direction.

The content-derived code direction (last token of full solutions) flipped a probe
but not generation. This estimates the direction at the **decision site**: the
last prompt token, from code-request vs prose-request prompts for the same task.

Then, on held-out tasks:
  - next-token gap: code-start vs prose-start logits under +/- alpha*v;
  - free generation from a NEUTRAL prompt under +/- alpha*v: does the output
    switch between code and prose?
  - controls: random direction, and the opposite prompt type.

    python llm/tools/decision_site_steering.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct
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
    ap.add_argument("--alphas", default="0.25,0.5,1.0")
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "decision-site"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model)
    tr, te = load_tasks()

    def code_prompt(t):   return f"Write a Python function for this task:\n{t}\n\nCode:\n"
    def prose_prompt(t):  return f"Explain in plain English how to solve this task:\n{t}\n\nExplanation:\n"
    def neutral_prompt(t): return f"Task: {t}\nAnswer:\n"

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

    Hc = last_hidden([code_prompt(t) for t in tr])
    Hp = last_hidden([prose_prompt(t) for t in tr])
    v = unit((Hc - Hp).mean(0))
    rnd = unit(np.random.default_rng(5).standard_normal(v.shape[0]))

    with torch.no_grad():
        probe = torch.tensor([tok(neutral_prompt("add two numbers"))["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def hook(vec, alpha):
        tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

        def h(module, inp, output):
            def add(x):
                x = x.clone(); d = (alpha * mean_norm) * tv
                x[:, -1, :] = x[:, -1, :] + d[None, :] if x.ndim == 3 else x[-1, :] + d
                return x
            return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
        return h

    code_toks = [tok(s, add_special_tokens=False)["input_ids"][0] for s in (" def", "```", " import")]
    prose_toks = [tok(s, add_special_tokens=False)["input_ids"][0] for s in (" The", " To", " Here", " Sure")]

    def modal_gap(prompt, vec, alpha):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None and alpha != 0.0:
            handle = layers[L - 1].register_forward_hook(hook(vec, alpha))
        try:
            with torch.no_grad():
                lg = model(ids).logits[0, -1].float()
        finally:
            if handle is not None:
                handle.remove()
        return float(max(lg[t] for t in code_toks) - max(lg[t] for t in prose_toks))

    def gen(prompt, vec, alpha):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None and alpha != 0.0:
            handle = layers[L - 1].register_forward_hook(hook(vec, alpha))
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def gap_stats(vec, prompt_fn):
        prompts = [prompt_fn(t) for t in te]
        base = [modal_gap(p, None, 0.0) for p in prompts]
        shifts, ok = [], []
        for al in alphas:
            for p, g0 in zip(prompts, base):
                gp = modal_gap(p, vec, +al) - g0
                gm = modal_gap(p, vec, -al) - g0
                shifts.append((gp - gm) / 2)
                ok.append(gp > 0 and gm < 0)
        return float(np.mean(base)), float(np.mean(shifts)), float(np.mean(ok))

    def gen_rate(vec, alpha, prompt_fn, n=20):
        texts = [gen(prompt_fn(t), vec, alpha) for t in te[:n]]
        return float(np.mean([bool(CODE_RE.search(x)) for x in texts])), texts[:4]

    base_code, shift_code, sign_code = gap_stats(v, neutral_prompt)
    rbase, rshift, rsign = gap_stats(rnd, neutral_prompt)
    base_prose, shift_prose, sign_prose = gap_stats(v, prose_prompt)
    base_codep, shift_codep, sign_codep = gap_stats(v, code_prompt)

    gen_res = {}
    for name, vec, al in [("neutral_base", None, 0.0), ("neutral_plus", v, alphas[1] if len(alphas) > 1 else alphas[0]),
                          ("neutral_minus", v, -(alphas[1] if len(alphas) > 1 else alphas[0])),
                          ("neutral_random", rnd, alphas[1] if len(alphas) > 1 else alphas[0]),
                          ("prose_plus", v, alphas[1] if len(alphas) > 1 else alphas[0]),
                          ("code_minus", v, -(alphas[1] if len(alphas) > 1 else alphas[0]))]:
        fn = neutral_prompt if name.startswith("neutral") else (prose_prompt if name.startswith("prose") else code_prompt)
        rate, ex = gen_rate(vec, al, fn)
        gen_res[name] = {"code_rate": rate, "examples": ex}

    result = {
        "model": a.model, "layer": L, "train": len(tr), "test": len(te), "alphas": alphas,
        "gap": {
            "neutral": {"base": base_code, "shift": shift_code, "sign": sign_code,
                        "random_shift": rshift, "random_sign": rsign},
            "prose_prompt": {"base": base_prose, "shift": shift_prose, "sign": sign_prose},
            "code_prompt": {"base": base_codep, "shift": shift_codep, "sign": sign_codep},
        },
        "generation": gen_res,
        "note": "decision-site (last prompt token) instruction-style modality direction; measurement",
    }
    (out / f"decision_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
