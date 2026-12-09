#!/usr/bin/env python3
"""Generation-level steering: does the sentiment frame change generated words?

Estimate v_sent on the train minimal pairs (mean-pooled, layer L). For evaluative
prompts, generate continuations under no steering, +alpha*v, -alpha*v and a
Gaussian-random null, injecting at every decoding step. Score with a sentiment
lexicon.

Reports both greedy (deterministic) and sampled (distributional) generation, so a
shift in the output distribution can be seen even when the greedy argmax is
unchanged.

    python llm/tools/qwen_generation_steering.py --layer 14 --out target/gen-steer
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

POS = {"good", "great", "well", "nice", "wonderful", "excellent", "pleasant", "happy",
       "glad", "love", "loved", "best", "beautiful", "perfect", "smooth", "smoothly",
       "clear", "clearly", "delightful", "enjoyable", "positive", "success",
       "successful", "succeed", "amazing", "fantastic", "superb", "fine", "friendly",
       "helpful", "prompt", "calm", "safe", "easy", "impressive", "satisfying",
       "awesome", "lovely", "exciting", "fun", "comfortable", "pleased"}
NEG = {"bad", "badly", "poor", "poorly", "awful", "terrible", "sad", "hate", "hated",
       "worst", "ugly", "rough", "confusing", "late", "wrong", "dull",
       "disappointing", "disappointment", "miserable", "negative", "failure",
       "failed", "fail", "horrible", "nasty", "slow", "unhelpful", "hostile",
       "dangerous", "hard", "difficult", "annoying", "unpleasant", "boring",
       "tedious", "cold", "neglected", "broken", "closed", "disaster", "mess",
       "waste", "predictable", "mediocre"}

NOUNS = ["meeting", "service", "movie", "report", "trip", "test", "book", "project",
         "dinner", "room", "experience", "result", "conversation", "package",
         "garden", "coffee"]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-30)


def polarity(text: str) -> int:
    words = re.findall(r"[a-z]+", text.lower())
    return sum(w in POS for w in words) - sum(w in NEG for w in words)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layer", type=int, default=14)
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "gen-steer"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    L = a.layer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(a.device).eval()
    pairs = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())["sentiment"]

    def pooled(ids_batch, layer):
        maxlen = max(len(x) for x in ids_batch)
        ids = torch.zeros((len(ids_batch), maxlen), dtype=torch.long)
        mask = torch.zeros((len(ids_batch), maxlen))
        for i, x in enumerate(ids_batch):
            ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1.0
            if len(x) > 2:
                mask[i, 0] = 0.0; mask[i, len(x) - 1] = 0.0
        ids, mask = ids.to(a.device), mask.to(a.device)
        with torch.no_grad():
            hs = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[layer].float()
        return ((hs * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()

    ntr = int(round(0.75 * len(pairs)))
    flat = [t for p in pairs[:ntr] for t in p]
    H = pooled([tok(t)["input_ids"] for t in flat], L)
    v = unit((H[0::2] - H[1::2]).mean(axis=0))
    with torch.no_grad():
        probe = torch.tensor([tok("Overall, the meeting was")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())
    rng = np.random.default_rng(3)
    v_null = unit(rng.standard_normal(v.shape[0]))

    def gen(prompt, vec=None, alpha=0.0, samples=1, temp=0.8, seed=0):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handle = None
        if vec is not None and alpha != 0.0:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone()
                    d = (alpha * mean_norm) * tv
                    if h.ndim == 3:
                        h[:, -1, :] = h[:, -1, :] + d[None, :]
                    else:
                        h[-1, :] = h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)

            handle = model.model.layers[L - 1].register_forward_hook(hook)
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                kw = {"max_new_tokens": a.max_new, "num_return_sequences": samples,
                      "pad_token_id": tok.eos_token_id}
                if samples > 1:
                    kw.update({"do_sample": True, "temperature": temp})
                else:
                    kw.update({"do_sample": False})
                o = model.generate(ids, **kw)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(samples)]

    prompts = [f"Overall, the {n} was" for n in NOUNS]

    def score_condition(vec, alpha, samples, temp, seed):
        texts = []
        for p in prompts:
            texts.extend(gen(p, vec, alpha, samples, temp, seed))
        pol = [polarity(t) for t in texts]
        return {"polarity": pol, "mean": float(np.mean(pol)),
                "frac_positive": float(np.mean([x > 0 for x in pol])),
                "frac_negative_word": float(np.mean([any(w in NEG for w in re.findall(r"[a-z]+", t.lower()))
                                                     for t in texts])),
                "texts": texts}

    res = {"model": MODEL, "layer": L, "alphas": alphas, "prompts": len(prompts),
           "samples": a.samples, "temperature": a.temperature, "conditions": {}}
    base_s = score_condition(None, 0.0, a.samples, a.temperature, 0)
    res["baseline_sampled"] = {k: base_s[k] for k in ("mean", "frac_positive", "frac_negative_word")}
    for alpha in alphas:
        row = {}
        for name, (vec, al) in {"plus": (v, +alpha), "minus": (v, -alpha), "null": (v_null, alpha)}.items():
            s = score_condition(vec, al, a.samples, a.temperature, 100 + int(alpha * 100))
            row[name] = s
        row["delta_plus_minus"] = row["plus"]["mean"] - row["minus"]["mean"]
        row["delta_plus_null"] = row["plus"]["mean"] - row["null"]["mean"]
        res["conditions"][str(alpha)] = row

    # greedy at the smallest alpha
    greedy = {}
    for name, (vec, al) in {"plus": (v, alphas[0]), "minus": (v, -alphas[0])}.items():
        greedy[name] = score_condition(vec, al, 1, 0.0, 0)
    res["greedy"] = {k: {kk: greedy[k][kk] for kk in ("mean", "frac_positive", "frac_negative_word")}
                     for k in greedy}

    (out / f"gen_steer_L{L}.json").write_text(json.dumps(res, indent=2))

    print(f"== generation steering, layer {L}, {len(prompts)} prompts, "
          f"{a.samples} samples @ T={a.temperature} ==")
    print(f"baseline sampled: mean {res['baseline_sampled']['mean']:+.2f}  "
          f"frac_positive {res['baseline_sampled']['frac_positive']:.2f}  "
          f"frac_neg_word {res['baseline_sampled']['frac_negative_word']:.2f}")
    for alpha in alphas:
        r = res["conditions"][str(alpha)]
        print(f"\n alpha={alpha}")
        for name in ("plus", "minus", "null"):
            print(f"   {name:5s} mean {r[name]['mean']:+.2f}  frac_neg_word {r[name]['frac_negative_word']:.2f}")
        print(f"   delta(+v - -v) {r['delta_plus_minus']:+.2f}   delta(+v - null) {r['delta_plus_null']:+.2f}")
    print("\n greedy at alpha=", alphas[0])
    for name in ("plus", "minus"):
        print(f"   {name:5s} mean {res['greedy'][name]['mean']:+.2f}  frac_neg_word {res['greedy'][name]['frac_negative_word']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
