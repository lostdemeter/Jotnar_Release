#!/usr/bin/env python3
"""Measure navigation directly: where does the model look when it formalizes?

Navigation is the addressing half of attention (which input content is read); steering is the gain
half (how strongly). Steering was measured by activation addition. This measures navigation.

Two probes, correlational then causal, on problems with a planted distractor number:

  1. ATTENTION MAP. During greedy emission of `<expr>)` after `print(`, record the attention of
     the emitting position to every *input* token, at every layer. Compare the fraction of input
     attention that lands on the numbers the reference expression uses vs on the distractor.

  2. CAUSAL KNOCKOUT. Zero one input token's residual state at layer L, regenerate, and ask
     whether the produced value changes. Used numbers should matter; the distractor should not;
     a filler word is the floor. This is causal navigation: which tokens the model *must* read.

Pre-registered (written before the run):

    mean over layers: per-token attention fraction(used) - fraction(distractor) >= 0.05
    mean over layers: flip rate(used) - flip rate(distractor)         >= 0.15
    mean over layers: flip rate(used) >= 0.30

Lanes: acceptance / measurement. Attention is correlational; knockout is causal but local to the
chosen layers and positions. No certificate.

    python llm/tools/frame_navigation.py --model qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402
import frame_shape_mixture as sm  # noqa: E402

REPO = HERE.parents[1]

PRED = {"attn_gap_min": 0.05, "flip_gap_min": 0.15, "flip_used_min": 0.30}
SHAPES = ["pct", "tri_area", "hours_min", "money_split"]


def _dist(r, candidates, used):
    """Pick a distractor that does not collide with a used number string."""
    used = {str(x) for x in used}
    opts = [x for x in candidates if str(x) not in used]
    return r.choice(opts)


def make_item(shape, r):
    """Return (question, reference_expr, used_number_strings, distractor_number_strings)."""
    if shape == "pct":
        n, p = r.choice([40, 60, 80, 100, 120, 200, 240]), r.choice([5, 10, 15, 20, 25, 50])
        if n * p % 100:
            return make_item(shape, r)
        d = _dist(r, [2, 3, 4, 7, 9], [n, p])
        q = (f"A price of {n} dollars for {d} items rises by {p}%. "
             f"What is the new price in dollars?")
        return q, f"{n}*(100+{p})/100", [str(n), str(p)], [str(d)]
    if shape == "tri_area":
        a, b = r.randint(4, 40), r.randint(4, 40)
        if a * b % 2:
            return make_item(shape, r)
        d = _dist(r, [3, 5, 6, 8], [a, b])
        q = f"A triangle with {d} sides has base {a} and height {b}. What is its area?"
        return q, f"{a}*{b}/2", [str(a), str(b)], [str(d)]
    if shape == "hours_min":
        h, m = r.randint(1, 9), r.choice([0, 15, 30, 45])
        d = _dist(r, [2, 3, 4, 5, 6], [h, m])
        q = f"A film runs {h} hours and {m} minutes across {d} reels. How many minutes is that?"
        return q, f"{h}*60+{m}", [str(h), str(m)], [str(d)]
    if shape == "money_split":
        n, k = r.choice([120, 180, 240, 300, 360, 480]), r.choice([2, 3, 4, 5, 6])
        if n % k:
            return make_item(shape, r)
        d = _dist(r, [2, 3, 4, 5], [n, k])
        q = (f"A bill of {n} dollars is split between {k} people after {d} discounts. "
             f"How much does each pay?")
        return q, f"{n}/{k}", [str(n), str(k)], [str(d)]
    raise ValueError(shape)


def token_positions(tok, prompt, numbers):
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
    offs = enc["offset_mapping"]
    out = set()
    for num in numbers:
        for m in re.finditer(rf"(?<!\d){re.escape(num)}(?!\d)", prompt):
            s, e = m.span()
            for i, (a, b) in enumerate(offs):
                if a == b:            # special token
                    continue
                if a < e and b > s:
                    out.add(i)
    return out


def filler_position(tok, prompt, ids, exclude):
    words = ("dollar", "person", "item", "hour", "minute", "reel", "price", "triangle",
             "base", "height", "film", "bill")
    for i, tid in enumerate(ids):
        if i in exclude:
            continue
        piece = tok.decode([tid]).strip().lower()
        if any(w in piece for w in words):
            return i
    for i, tid in enumerate(ids):
        if i in exclude or i == 0:
            continue
        piece = tok.decode([tid]).strip()
        if piece.isalpha() and len(piece) >= 3:
            return i
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-per-shape", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--n-knock", type=int, default=8, help="items used for causal knockout")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "navigation"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, attn_implementation="eager").to(a.device).eval()
    nl = len(model.model.layers)
    knock_layers = sorted({max(1, min(nl - 1, int(round(nl * f)))) for f in (0.2, 0.35, 0.5, 0.65, 0.8)})

    rng = random.Random(3)
    items = []
    for shape in SHAPES:
        for _ in range(a.n_per_shape):
            q, e, used, dist = make_item(shape, rng)
            v = fcr.safe_eval(e)
            if v == int(v):
                items.append({"shape": shape, "q": q, "expr": e, "ans": int(v),
                              "used": used, "dist": dist})

    def encode(q):
        prompt = sm.make_prompt(q)
        enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
        return prompt, enc["input_ids"], enc["offset_mapping"]

    def generate(ids, ablate=None, attentions=False):
        cur = torch.tensor([ids], device=a.device)
        n_in = len(ids)
        handle = None
        if ablate is not None:
            L, p = ablate

            def hook(module, args):
                args[0][:, p, :] = 0
            handle = model.model.layers[L].register_forward_pre_hook(hook)
        try:
            nav = None
            nsteps = 0
            for _ in range(a.max_new):
                o = model(input_ids=cur, output_attentions=attentions)
                nxt = int(o.logits[0, -1].argmax())
                if attentions:
                    step = torch.stack([o.attentions[l][0, :, -1, :n_in].sum(0) for l in range(nl)])
                    step = step / step.sum(dim=1, keepdim=True).clamp_min(1e-9)  # [nl, n_in]
                    nav = step if nav is None else nav + step
                    nsteps += 1
                if nxt == tok.eos_token_id:
                    break
                cur = torch.cat([cur, torch.tensor([[nxt]], device=a.device)], dim=1)
        finally:
            if handle is not None:
                handle.remove()
        text = tok.decode(cur[0, n_in:], skip_special_tokens=True)
        return text, (nav if nav is None else nav / max(1, nsteps))

    def value_of(text):
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(text)))))
        except Exception:
            return None

    # ---- (1) attention map + correctness -----------------------------------------------------
    rows = []
    print(f"== navigation :: {name} :: {len(items)} items :: {nl} layers ==", flush=True)
    for k, it in enumerate(items):
        prompt, ids, offs = encode(it["q"])
        U = token_positions(tok, prompt, it["used"])
        D = token_positions(tok, prompt, it["dist"])
        F = filler_position(tok, prompt, ids, U | D)
        text, nav = generate(ids, attentions=True)
        val = value_of(text)
        # per-token fractions, so 2 used numbers do not out-mass 1 distractor by count alone
        um = float((nav[:, sorted(U)].sum(1) / max(1, len(U))).mean()) if U else float("nan")
        dm = float((nav[:, sorted(D)].sum(1) / max(1, len(D))).mean()) if D else float("nan")
        fm = float(nav[:, F].mean()) if F is not None else float("nan")
        rows.append({**{x: it[x] for x in ("shape", "q", "expr", "ans", "used", "dist")},
                     "gen": text, "val": val, "ok": val == it["ans"],
                     "used_pos": sorted(U), "dist_pos": sorted(D), "filler_pos": F,
                     "attn_used": um, "attn_dist": dm, "attn_filler": fm})
        if (k + 1) % 4 == 0:
            print(f"  {k+1}/{len(items)} correct {sum(r['ok'] for r in rows)} "
                  f"| attn used {np.nanmean([r['attn_used'] for r in rows]):.3f} "
                  f"dist {np.nanmean([r['attn_dist'] for r in rows]):.3f}", flush=True)

    au = float(np.nanmean([r["attn_used"] for r in rows]))
    ad = float(np.nanmean([r["attn_dist"] for r in rows]))
    af = float(np.nanmean([r["attn_filler"] for r in rows]))

    # ---- (2) causal knockout ----------------------------------------------------------------
    base = {}
    for it in items[:a.n_knock]:
        prompt, ids, offs = encode(it["q"])
        text, _ = generate(ids)
        base[it["q"]] = (value_of(text), text)
    flip = {L: {"used": [], "dist": [], "filler": []} for L in knock_layers}
    for it in items[:a.n_knock]:
        prompt, ids, offs = encode(it["q"])
        U = token_positions(tok, prompt, it["used"])
        D = token_positions(tok, prompt, it["dist"])
        F = filler_position(tok, prompt, ids, U | D)
        bv = base[it["q"]][0]
        for L in knock_layers:
            for kind, poss in (("used", sorted(U)), ("dist", sorted(D)),
                               ("filler", [F] if F is not None else [])):
                for p in poss:
                    text, _ = generate(ids, ablate=(L, p))
                    flip[L][kind].append(value_of(text) != bv)
    flipm = {L: {k: float(np.mean(v)) if v else float("nan") for k, v in d.items()}
             for L, d in flip.items()}

    print("\n== navigation profile ==", flush=True)
    print(f"  per-token attention fraction to input: used {au:.3f}  distractor {ad:.3f}  "
          f"filler {af:.3f}", flush=True)
    print(f"  causal flip rate by layer (used / dist / filler):", flush=True)
    for L in knock_layers:
        m = flipm[L]
        print(f"    L{L:<3} {m['used']:.2f} / {m['dist']:.2f} / {m['filler']:.2f}", flush=True)

    fl_u = float(np.nanmean([flipm[L]["used"] for L in knock_layers]))
    fl_d = float(np.nanmean([flipm[L]["dist"] for L in knock_layers]))
    fl_f = float(np.nanmean([flipm[L]["filler"] for L in knock_layers]))
    checks = {
        "attention used - distractor >= 0.05": (au - ad) >= PRED["attn_gap_min"],
        "causal used - distractor >= 0.15": (fl_u - fl_d) >= PRED["flip_gap_min"],
        "causal used >= 0.30": fl_u >= PRED["flip_used_min"],
    }
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "n_layers": nl, "knock_layers": knock_layers, "pred": PRED,
           "n_items": len(rows), "acc": float(np.mean([r["ok"] for r in rows])),
           "attention": {"used": au, "dist": ad, "filler": af},
           "causal_flip": {str(L): flipm[L] for L in knock_layers},
           "causal_mean": {"used": fl_u, "dist": fl_d, "filler": fl_f},
           "checks": checks, "items": rows}
    (out / f"navigation_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"navigation_{a.model}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
