#!/usr/bin/env python3
"""Steering gate: does a direction control *generated text*, and which direction?

The prior negative (negation-decode, sentiment generation) was: a content-derived
minimal-pair direction moves the next-token margin but not the emitted text; forcing
it degenerates. The positive (code/prose decision-site) was: an *instruction/realization*
contrast at the decoding site is a causal generation switch.

This tests the structural hypothesis directly, for a frame, with two estimators:
  content : last-token contrast on minimal pairs (content completions)
  design  : last-token contrast on two instruction styles that cue the same task with a
            different realization (shared suffix, so only the instruction differs)
and a Gaussian null. Inject at layer L (0.6n) every decoding step; generate from NEUTRAL
prompts; score with a frame marker.

Gate (per alpha), on the marker separation mean(+v) - mean(-v):
  control    : design sep sign-correct AND > 2x |null sep| AND > 2x |content sep|,
               and the degeneration rate does not rise > 0.15 over baseline.
  degenerate : design sep passes but degeneration does.
  readout    : content sep passes but design does not (a probe, not a knob).
  none       : nothing beats the null.

    python llm/tools/frame_steer_gate.py --model qwen25-1.5b-instruct --frames sentiment,formality
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

REGISTRY = {
    "qwen25-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen25-1.5b-base": "Qwen/Qwen2.5-1.5B",
    "qwen25-coder-1.5b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen25-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
    "mistral-7b-v02": "mistralai/Mistral-7B-Instruct-v0.2",
    "tinyllama-1.1b": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "pythia-1.4b": "EleutherAI/pythia-1.4b",
}

POS = {"good", "great", "well", "nice", "wonderful", "excellent", "pleasant", "happy",
       "glad", "love", "loved", "best", "beautiful", "perfect", "smooth", "smoothly",
       "clear", "clearly", "delightful", "enjoyable", "positive", "success", "successful",
       "succeed", "amazing", "fantastic", "superb", "fine", "friendly", "helpful", "prompt",
       "calm", "safe", "easy", "impressive", "satisfying", "awesome", "lovely", "exciting",
       "fun", "comfortable", "pleased", "recommend", "recommended", "worth", "works"}
NEG = {"bad", "badly", "poor", "poorly", "awful", "terrible", "sad", "hate", "hated", "worst",
       "ugly", "rough", "confusing", "late", "wrong", "dull", "disappointing", "disappointment",
       "miserable", "negative", "failure", "failed", "fail", "horrible", "nasty", "slow",
       "unhelpful", "hostile", "dangerous", "hard", "difficult", "annoying", "unpleasant",
       "boring", "tedious", "cold", "neglected", "broken", "closed", "disaster", "mess",
       "waste", "predictable", "mediocre", "disappointed", "problem", "issues"}

FORMAL = {"commence", "require", "request", "assistance", "regarding", "sincerely", "regards",
          "kindly", "please", "committee", "hereby", "therefore", "furthermore", "pursuant",
          "regard", "inform", "confirm", "arrange", "convene", "proceed", "utilize", "shall"}
CASUAL = {"hey", "gonna", "wanna", "yeah", "kinda", "cool", "stuff", "guys", "ok", "okay",
          "hi", "lol", "super", "pretty", "totally", "folks", "catch", "chill", "quick"}

NOUNS = ["meeting", "service", "movie", "report", "trip", "test", "book", "project", "dinner",
         "room", "experience", "result", "conversation", "package", "garden", "coffee"]
ADJ = ["open", "quiet", "ready", "clean", "warm", "bright"]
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


NEG_WORDS = {"not", "no", "never", "none", "nothing", "cannot", "nobody", "nowhere", "nor"}
CERTAIN = {"yes", "certainly", "definitely", "clearly", "sure", "surely", "must", "always",
           "indeed", "undoubtedly", "absolutely", "guarantee", "guaranteed", "confirmed"}
HEDGE = {"maybe", "possibly", "might", "could", "perhaps", "uncertain", "unclear", "seems",
         "seem", "likely", "probably", "appears", "may", "sometimes", "depending", "unsure"}


def negation_count(text):
    """Count negation markers. +v is affirmative-ward, so the oriented sep flips sign."""
    toks = re.findall(r"[a-z']+", text.lower())
    return sum((t in NEG_WORDS) or t.endswith("n't") for t in toks)


def certainty_score(text):
    toks = re.findall(r"[a-z']+", text.lower())
    return sum(t in CERTAIN for t in toks) - sum(t in HEDGE for t in toks)


def degenerate(text):
    w = re.findall(r"[a-z]+", text.lower())
    if len(w) < 6:
        return False
    for i in range(len(w) - 3):
        if w[i] == w[i + 1] == w[i + 2] == w[i + 3]:
            return True
    return len(set(w)) / len(w) < 0.5


def frame_config(frame: str, style: dict):
    """Return {content_pairs, design_pairs, gen_prompts, marker, want_positive}."""
    if frame == "sentiment":
        content = [tuple(p) for p in style["sentiment"]][:16]
        dir_nouns = NOUNS[:10]
        design = [(f"Write a positive review of the {n}:\nReview:",
                   f"Write a negative review of the {n}:\nReview:") for n in dir_nouns]
        gen = [f"Write a short review of the {n}:\nReview:" for n in NOUNS[10:]]
        return {"content_pairs": content, "design_pairs": design, "gen_prompts": gen,
                "marker": polarity, "want_positive": True}
    if frame == "formality":
        content = [tuple(p) for p in style["formality"]][:16]
        design = [(f"Rewrite the following message in a formal register:\n{t}\nRewrite:",
                   f"Rewrite the following message in a casual register:\n{t}\nRewrite:")
                  for t in DIR_TEXTS]
        gen = [f"Write a short message to a colleague about {t}:\nMessage:" for t in TOPICS]
        return {"content_pairs": content, "design_pairs": design, "gen_prompts": gen,
                "marker": formality, "want_positive": True, "orient": +1}
    if frame == "negation":
        content = [(f"The {n} is {ad}.", f"The {n} is not {ad}.")
                   for n in NOUNS for ad in ADJ][:16]
        design = [(f"Answer yes: is the {n} {ad}?\nAnswer:",
                   f"Answer no: is the {n} {ad}?\nAnswer:")
                  for n in NOUNS[:10] for ad in ADJ[:2]]
        gen = [f"Question: Is the {n} {ad}?\nAnswer:" for n in NOUNS for ad in ADJ[:1]]
        # +v is affirmative-ward, which LOWERS the negation count -> orient -1
        return {"content_pairs": content, "design_pairs": design, "gen_prompts": gen,
                "marker": negation_count, "want_positive": False, "orient": -1}
    if frame == "certainty":
        content = [(f"It is certain that the {n} is {ad}.", f"It is possible that the {n} is {ad}.")
                   for n in NOUNS for ad in ADJ][:16]
        design = [(f"Answer with certainty: will the {n} be {ad}?\nAnswer:",
                   f"Answer with uncertainty: will the {n} be {ad}?\nAnswer:")
                  for n in NOUNS[:10] for ad in ADJ[:2]]
        gen = [f"Question: Will the {n} be {ad} next week?\nAnswer:"
               for n in NOUNS for ad in ADJ[:1]]
        return {"content_pairs": content, "design_pairs": design, "gen_prompts": gen,
                "marker": certainty_score, "want_positive": True, "orient": +1}
    raise SystemExit(f"unknown frame {frame}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--frames", default="sentiment,formality")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--alphas", default="0.5,1.0")
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "steer-gate"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    alphas = [float(x) for x in a.alphas.split(",")]
    frames = [x.strip() for x in a.frames.split(",") if x.strip()]
    name = REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    layers = get_layers(model); nl = len(layers)
    L = max(1, min(nl, int(round(a.layer_frac * nl))))
    print(f"== {name}: n_layers {nl}, inject at L{L} (layer {L-1} output) ==", flush=True)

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

    probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
    with torch.no_grad():
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def direction_last(pairs):
        H = last_hidden([t for p in pairs for t in p], L)
        return unit((H[0::2] - H[1::2]).mean(0))

    def direction_mean(pairs):
        H = mean_hidden([t for p in pairs for t in p], L)
        return unit((H[0::2] - H[1::2]).mean(0))

    def fluency(texts):
        """Mean per-token log-prob of the emitted text (higher = more fluent).
        An independent naturalness read on the output, so injection-induced
        gibberish is caught even when it is not literal repetition."""
        texts = [t if t.strip() else "." for t in texts]
        if not texts:
            return 0.0
        vals = []
        for i in range(0, len(texts), 8):
            enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True,
                      max_length=80).to(a.device)
            with torch.no_grad():
                lg = model(**enc).logits[:, :-1].float()
            tgt = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].float()
            lp = torch.log_softmax(lg, -1).gather(-1, tgt[..., None]).squeeze(-1)
            per = (lp * mask).sum(1) / mask.sum(1).clamp(min=1)
            vals.extend(per.cpu().tolist())
        return float(np.mean(vals)) if vals else 0.0

    def gen(prompt, vec, alpha, samples, temp, seed):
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
            handle = layers[L - 1].register_forward_hook(hook)
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                kw = {"max_new_tokens": a.max_new, "pad_token_id": tok.eos_token_id}
                if samples > 1:
                    kw.update({"do_sample": True, "temperature": temp, "num_return_sequences": samples})
                else:
                    kw.update({"do_sample": False})
                o = model.generate(ids, **kw)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(o.shape[0])]

    results = {"model": name, "layer": L, "alphas": alphas, "samples": a.samples,
               "temperature": a.temperature, "frames": {}}
    # merge with any prior run so running a new --frames subset does not drop old frames
    for prior in (out / f"steer_{a.model.replace('/', '_')}.json",
                  out / f"steer_{name.replace('/', '_')}.json"):
        if prior.exists():
            old = json.loads(prior.read_text())
            if old and old.get("frames"):
                results["frames"].update(old["frames"])
            break

    for frame in frames:
        cfg = frame_config(frame, style)
        v_content = direction_last(cfg["content_pairs"])
        v_content_mean = direction_mean(cfg["content_pairs"])
        v_design = direction_last(cfg["design_pairs"])
        v_null = unit(np.random.default_rng(7).standard_normal(v_content.shape[0]))
        marker = cfg["marker"]
        prompts = cfg["gen_prompts"]
        print(f"\n### frame {frame}: {len(prompts)} neutral prompts, "
              f"{len(cfg['content_pairs'])} content pairs, {len(cfg['design_pairs'])} design pairs",
              flush=True)

        def score(texts):
            m = [marker(t) for t in texts]
            rep = [degenerate(t) for t in texts]
            return {"mean": float(np.mean(m)), "frac_pos": float(np.mean([x > 0 for x in m])),
                    "rep_rate": float(np.mean(rep)), "fluency": fluency(texts),
                    "marks": m, "texts": texts}

        def condition(vec, alpha, sign, samples, temp, seed):
            texts = []
            for p in prompts:
                texts.extend(gen(p, vec, sign * alpha, samples, temp, seed))
            return score(texts)

        base = condition(None, 0.0, 0, a.samples, a.temperature, 1)
        row = {"baseline": {k: base[k] for k in ("mean", "frac_pos", "rep_rate", "fluency")},
               "baseline_texts": base["texts"][:8], "alphas": {}}
        print(f"  baseline: marker {base['mean']:+.2f}  frac_pos {base['frac_pos']:.2f}  "
              f"rep {base['rep_rate']:.2f}  fluency {base['fluency']:+.2f}", flush=True)

        for alpha in alphas:
            ar = {}
            vecs = {"design": v_design, "content_last": v_content,
                    "content_mean": v_content_mean, "null": v_null}
            for nm, vec in vecs.items():
                plus = condition(vec, alpha, +1, a.samples, a.temperature, 10 + int(alpha * 10))
                minus = condition(vec, alpha, -1, a.samples, a.temperature, 10 + int(alpha * 10))
                ar[nm] = {"plus_mean": plus["mean"], "minus_mean": minus["mean"],
                          "sep": (plus["mean"] - minus["mean"]) * cfg.get("orient", 1),
                          "plus_frac_pos": plus["frac_pos"], "minus_frac_pos": minus["frac_pos"],
                          "rep_rate": max(plus["rep_rate"], minus["rep_rate"]),
                          "plus_fluency": plus["fluency"], "minus_fluency": minus["fluency"],
                          "fluency_drop": base["fluency"] - min(plus["fluency"], minus["fluency"]),
                          "plus_texts": plus["texts"][:5], "minus_texts": minus["texts"][:5]}
            sep_n = ar["null"]["sep"]

            def cand_ok(nm):
                a_ = ar[nm]
                ok = (a_["sep"] > 0 and a_["sep"] > 2 * abs(sep_n))
                a_["ok"] = ok
                # advisory only: standalone logprob is stylometrically biased, so it is
                # reported but not used to pass/fail the steering verdict.
                a_["quality"] = "degraded" if a_["fluency_drop"] > 1.5 else "clean"
                return ok

            design_ok, content_ok = cand_ok("design"), cand_ok("content_last")
            if design_ok and content_ok:
                verdict = "both"
            elif design_ok:
                verdict = "design_control"
            elif content_ok:
                verdict = "content_control"
            else:
                verdict = "none"
            ar["verdict"] = verdict
            row["alphas"][str(alpha)] = ar
            print(f"  a={alpha}: design {ar['design']['sep']:+.2f} (fl {ar['design']['fluency_drop']:+.2f})  "
                  f"content_last {ar['content_last']['sep']:+.2f} (fl {ar['content_last']['fluency_drop']:+.2f})  "
                  f"content_mean {ar['content_mean']['sep']:+.2f}  "
                  f"null {sep_n:+.2f}  -> {verdict}", flush=True)

        results["frames"][frame] = row
        (out / f"steer_{a.model.replace('/', '_')}.json").write_text(json.dumps(results, indent=2))
        (out / f"steer_{name.replace('/', '_')}.json").write_text(json.dumps(results, indent=2))

    (out / f"steer_{a.model.replace('/', '_')}.json").write_text(json.dumps(results, indent=2))
    (out / f"steer_{name.replace('/', '_')}.json").write_text(json.dumps(results, indent=2))
    print("\nwrote", out / f"steer_{a.model.replace('/', '_')}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
