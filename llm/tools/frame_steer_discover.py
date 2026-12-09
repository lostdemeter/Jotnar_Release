#!/usr/bin/env python3
"""Automated discovery of a text-level steering knob.

The steering gate established that a direction controls generation when estimated at
the decoding site and gated against a null. This expands that into a search: for a
frame, over a portfolio of REALIZATIONS (content-last, two instruction designs) and
SITES (layers), gate each with the steering gate, rank, and record the winner.

The point: a knob is not just a direction. It is (direction, realization, site, alpha).
Discovery = propose a portfolio of those, gate each, keep the ones that move the text
without degenerating.

For each (layer, realization):
  sep      = marker(+v) - marker(-v) on free generation from neutral prompts
  sep_null = same for a Gaussian null at that layer
  pass     = sep sign-correct AND sep > 2*|sep_null| AND degeneration not up
Rank passing candidates by sep; report the best site per realization and the best overall.

    python llm/tools/frame_steer_discover.py --model qwen25-1.5b-instruct --frame formality
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

REGISTRY = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen25-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "mistral-7b-v02": "mistralai/Mistral-7B-Instruct-v0.2",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}
POS = {"good", "great", "well", "nice", "wonderful", "excellent", "pleasant", "happy", "glad",
       "love", "loved", "best", "beautiful", "perfect", "clear", "delightful", "enjoyable",
       "positive", "success", "successful", "amazing", "fantastic", "fine", "friendly",
       "helpful", "easy", "impressive", "awesome", "lovely", "exciting", "fun", "pleased",
       "recommend", "recommended", "worth", "works"}
NEG = {"bad", "badly", "poor", "poorly", "awful", "terrible", "sad", "hate", "worst", "ugly",
       "rough", "confusing", "late", "wrong", "dull", "disappointing", "miserable", "negative",
       "failure", "failed", "fail", "horrible", "nasty", "slow", "unhelpful", "dangerous",
       "hard", "difficult", "annoying", "unpleasant", "boring", "cold", "neglected", "broken",
       "disaster", "waste", "mediocre", "disappointed", "problem"}
FORMAL = {"commence", "require", "request", "assistance", "regarding", "sincerely", "regards",
          "kindly", "please", "committee", "hereby", "therefore", "furthermore", "pursuant",
          "inform", "confirm", "arrange", "convene", "proceed", "utilize", "shall"}
CASUAL = {"hey", "gonna", "wanna", "yeah", "kinda", "cool", "stuff", "guys", "ok", "okay",
          "hi", "lol", "super", "pretty", "totally", "folks", "catch", "chill"}
NOUNS = ["meeting", "service", "movie", "report", "trip", "test", "book", "project", "dinner",
         "room", "experience", "result", "conversation", "package", "garden", "coffee"]
TOPICS = ["the quarterly report", "the new project", "a meeting time", "the office move",
          "a deadline", "the team lunch", "the budget", "the interview"]
DIR_TEXTS = ["Please send the file.", "The plan is ready.", "We need your help.",
             "The meeting is tomorrow.", "The report is done.", "I will call you later.",
             "The office is closed.", "The budget was approved."]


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
            return list(obj)
    raise SystemExit("no layer list")


def polarity(text):
    w = re.findall(r"[a-z]+", text.lower())
    return sum(x in POS for x in w) - sum(x in NEG for x in w)


def formality(text):
    w = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    contra = sum("'" in t for t in w)
    return sum(t in FORMAL for t in w) - sum(t in CASUAL for t in w) - contra


def degenerate(text):
    w = re.findall(r"[a-z]+", text.lower())
    if len(w) < 6:
        return False
    for i in range(len(w) - 3):
        if w[i] == w[i + 1] == w[i + 2] == w[i + 3]:
            return True
    return len(set(w)) / len(w) < 0.5


def portfolio(frame, style):
    """Return {gen_prompts, marker, content_pairs, realizations: {name: pairs}}."""
    if frame == "formality":
        content = [tuple(p) for p in style["formality"]][:16]
        real = {
            "design_register": [(f"Rewrite the following message in a formal register:\n{t}\nRewrite:",
                                 f"Rewrite the following message in a casual register:\n{t}\nRewrite:")
                                for t in DIR_TEXTS],
            "design_tone": [(f"Rewrite this message in a formal tone:\n{t}\nRewrite:",
                             f"Rewrite this message in a casual tone:\n{t}\nRewrite:")
                            for t in DIR_TEXTS],
        }
        return {"gen_prompts": [f"Write a short message to a colleague about {t}:\nMessage:" for t in TOPICS],
                "marker": formality, "content_pairs": content, "realizations": real,
                "want_positive": True}
    if frame == "sentiment":
        content = [tuple(p) for p in style["sentiment"]][:16]
        real = {
            "design_review": [(f"Write a positive review of the {n}:\nReview:",
                               f"Write a negative review of the {n}:\nReview:") for n in NOUNS[:10]],
            "design_describe": [(f"Describe the {n} in a positive way:\nDescription:",
                                 f"Describe the {n} in a negative way:\nDescription:") for n in NOUNS[:10]],
        }
        return {"gen_prompts": [f"Write a short review of the {n}:\nReview:" for n in NOUNS[10:]],
                "marker": polarity, "content_pairs": content, "realizations": real,
                "want_positive": True}
    raise SystemExit(f"unknown frame {frame}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--frame", default="formality")
    ap.add_argument("--layers", default="0.4,0.5,0.6,0.7")
    ap.add_argument("--alphas", default="0.5")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "steer-discover"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fracs = [float(x) for x in a.layers.split(",")]
    alphas = [float(x) for x in a.alphas.split(",")]
    name = REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model); nl = len(layers)
    cfg = portfolio(a.frame, style)
    marker = cfg["marker"]
    prompts = cfg["gen_prompts"]

    def last_hidden(texts, layer):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                chunk = texts[i:i + 8]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                          max_length=200).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[layer].float()
                ix = enc["attention_mask"].sum(1).long() - 1
                H[i:i + len(chunk)] = hs[torch.arange(len(chunk)), ix].cpu().numpy()
        return H

    def mean_hidden(texts, layer):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                chunk = texts[i:i + 8]
                enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                          max_length=200).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[layer].float()
                mask = enc["attention_mask"].float()
                H[i:i + len(chunk)] = ((hs * mask.unsqueeze(-1)).sum(1) /
                                       mask.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
        return H

    def gen(prompt, vec, alpha, mean_norm, layer):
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
            handle = layers[layer - 1].register_forward_hook(hook)
        torch.manual_seed(10)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                   temperature=a.temperature, num_return_sequences=a.samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(o.shape[0])]

    def condition(vec, alpha, mean_norm, layer):
        texts = []
        for p in prompts:
            texts.extend(gen(p, vec, alpha, mean_norm, layer))
        m = [marker(t) for t in texts]
        rep = [degenerate(t) for t in texts]
        return {"mean": float(np.mean(m)), "rep_rate": float(np.mean(rep)), "texts": texts}

    results = {"model": name, "frame": a.frame, "alphas": alphas,
               "layers": [float(round(f * nl, 2)) for f in fracs], "cells": {}}
    print(f"== {name} :: {a.frame}: layers {[round(f*nl) for f in fracs]}, "
          f"alpha {alphas}, {len(prompts)} prompts x {a.samples} ==", flush=True)

    for frac in fracs:
        L = max(1, min(nl, int(round(frac * nl))))
        with torch.no_grad():
            probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
            mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())
        rng = np.random.default_rng(7)
        v_null = unit(rng.standard_normal(model.config.hidden_size))

        def dir_last(pairs):
            H = last_hidden([t for p in pairs for t in p], L)
            return unit((H[0::2] - H[1::2]).mean(0))

        def dir_mean(pairs):
            H = mean_hidden([t for p in pairs for t in p], L)
            return unit((H[0::2] - H[1::2]).mean(0))

        realizations = {"content_last": dir_last(cfg["content_pairs"]),
                        "content_mean": dir_mean(cfg["content_pairs"])}
        for rname, pairs in cfg["realizations"].items():
            realizations[rname] = dir_last(pairs)

        for alpha in alphas:
            base = condition(None, 0.0, mean_norm, L)
            n_plus = condition(v_null, +alpha, mean_norm, L)
            n_minus = condition(v_null, -alpha, mean_norm, L)
            sep_null = n_plus["mean"] - n_minus["mean"]
            cell = {"sep_null": sep_null, "base_rep": base["rep_rate"], "realizations": {}}
            for rname, vec in realizations.items():
                plus = condition(vec, +alpha, mean_norm, L)
                minus = condition(vec, -alpha, mean_norm, L)
                sep = plus["mean"] - minus["mean"]
                rep = max(plus["rep_rate"], minus["rep_rate"])
                ok = (sep > 0 and sep > 2 * abs(sep_null) and (rep - base["rep_rate"]) <= 0.15)
                cell["realizations"][rname] = {
                    "sep": sep, "pass": ok, "rep_rate": rep,
                    "plus_texts": plus["texts"][:3], "minus_texts": minus["texts"][:3]}
            results["cells"][f"L{L}@a{alpha}"] = cell
            best = max(cell["realizations"].items(), key=lambda kv: kv[1]["sep"])
            tag = "PASS" if best[1]["pass"] else "----"
            print(f"  L{L} a={alpha} null {sep_null:+.2f}: " +
                  "  ".join(f"{k} {v['sep']:+.2f}{'*' if v['pass'] else ''}"
                            for k, v in cell["realizations"].items()) +
                  f"   best {best[0]} {tag}", flush=True)

    (out / f"discover_steer_{a.model.replace('/', '_')}_{a.frame}.json").write_text(json.dumps(results, indent=2))
    print("\nwrote", out / f"discover_steer_{a.model.replace('/', '_')}_{a.frame}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
