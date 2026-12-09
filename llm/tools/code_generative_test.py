#!/usr/bin/env python3
"""Generative modality test: can a steered representation make a code-tuned model
switch between prose and code?

On Qwen2.5-Coder-1.5B-Instruct (and optionally the instruct model):

  - estimate a code direction at the readout site (last token) on HumanEval
    train pairs;
  - next-token gap: prompt with a task, measure logit("def") - logit("The") under
    +/- alpha*code_dir, and a random direction;
  - free generation: 16 tokens under the same conditions; classify the output as
    code vs prose with a heuristic; report the code rate.

    python llm/tools/code_generative_test.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct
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
CODE_RE = re.compile(r"\b(def|return|import|print|for|while|if|else|elif|class|lambda)\b|=")
PROSE_RE = re.compile(r"\b(is|are|was|the|this|you|can|will)\b")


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


def load_pairs():
    pairs = []
    for line in Path(HE).read_text().splitlines():
        it = json.loads(line)
        m = re.search(r'"""(.*?)"""', it["prompt"], re.S)
        nl = m.group(1) if m else it["prompt"]
        nl = "\n".join(l for l in nl.splitlines() if not l.strip().startswith(">>>")).strip()
        code = it["canonical_solution"].strip()
        if len(nl) > 20 and len(code) > 10:
            pairs.append((nl, code))
    rng = np.random.default_rng(0)
    pairs = [pairs[i] for i in rng.permutation(len(pairs))]
    ntr = int(round(0.75 * len(pairs)))
    return pairs[:ntr], pairs[ntr:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--alphas", default="0.25,0.5,1.0")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "code-gen"))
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
    tr, te = load_pairs()

    def last_hidden(texts):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 16):
                chunk = texts[i:i + 16]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=192).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                idx = enc["attention_mask"].sum(1).long() - 1
                H[i:i + len(chunk)] = hs[torch.arange(len(chunk)), idx].cpu().numpy()
        return H

    Hnl = last_hidden([p[0] for p in tr])
    Hcode = last_hidden([p[1] for p in tr])
    code_dir = unit((Hcode - Hnl).mean(0))
    rnd = unit(np.random.default_rng(2).standard_normal(code_dir.shape[0]))

    with torch.no_grad():
        probe = torch.tensor([tok("Task: add two numbers.\nAnswer:\n")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def make_hook(vec, alpha):
        tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

        def hook(module, inp, output):
            def add(h):
                h = h.clone(); d = (alpha * mean_norm) * tv
                h[:, -1, :] = h[:, -1, :] + d[None, :] if h.ndim == 3 else h[-1, :] + d
                return h
            return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
        return hook

    def forward_logits(prompt, vec, alpha):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None and alpha != 0.0:
            handle = layers[L - 1].register_forward_hook(make_hook(vec, alpha))
        try:
            with torch.no_grad():
                lg = model(ids).logits[0, -1].float()
        finally:
            if handle is not None:
                handle.remove()
        return lg

    code_tok = tok(" def", add_special_tokens=False)["input_ids"][0]
    prose_tok = tok(" The", add_special_tokens=False)["input_ids"][0]

    def gap(prompt, vec, alpha):
        lg = forward_logits(prompt, vec, alpha)
        return float(lg[code_tok] - lg[prose_tok])

    prompts = [f"Task: {nl.strip()[:300]}\nAnswer:\n" for nl, _ in te]

    def gap_stats(vec):
        base = [gap(p, None, 0.0) for p in prompts]
        shifts, ok = [], []
        for al in alphas:
            for p, g0 in zip(prompts, base):
                gp = gap(p, vec, +al) - g0
                gm = gap(p, vec, -al) - g0
                shifts.append((gp - gm) / 2)
                ok.append(gp > 0 and gm < 0)
        return float(np.mean(shifts)), float(np.mean(ok)), float(np.mean(base))

    def gen(prompt, vec, alpha):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None and alpha != 0.0:
            handle = layers[L - 1].register_forward_hook(make_hook(vec, alpha))
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                                   pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    def is_code(text):
        return bool(CODE_RE.search(text))

    gen_res = {}
    for name, vec, al in [("base", None, 0.0), ("plus", code_dir, alphas[0]),
                          ("minus", code_dir, -alphas[0]), ("random", rnd, alphas[0])]:
        texts = [gen(p, vec, al) for p in prompts[:20]]
        gen_res[name] = {"code_rate": float(np.mean([is_code(t) for t in texts])),
                         "examples": texts[:4]}

    shift, sign, base_gap = gap_stats(code_dir)
    rshift, rsign, _ = gap_stats(rnd)

    result = {
        "model": a.model, "layer": L, "test": len(te), "alphas": alphas,
        "next_token_gap": {"base_gap": base_gap, "shift": shift, "sign_consistent": sign,
                           "random_shift": rshift, "random_sign": rsign},
        "generation": gen_res,
        "note": "code-tuned generative modality test; measurement",
    }
    (out / f"code_gen_{a.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
