#!/usr/bin/env python3
"""Resolve the navigation null: is attention flat everywhere, or only in the average?

`frame_navigation.py` found causal navigation (used-token knockout flips 0.55-0.77, distractor
0.00) but a tiny used-distractor attention gap (0.003). That aggregate averages over 28 layers,
12 heads and every generation step. This asks whether a *head* carries the address.

  1. per-head gap   used-minus-distractor per-token attention, for every (layer, head), every step
  2. head ablation  zero the top head's output at o_proj (all positions), regenerate, ask whether
                    the value changes. A random head is the control.

Pre-registered:
    max head gap (used - distractor, per token) >= 0.10
    top-head ablation flip rate >= 0.15
    random-head ablation flip rate <= 0.05

Lanes: acceptance / measurement; no certificate.

    python llm/tools/frame_navigation_heads.py --model qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402
import frame_shape_mixture as sm  # noqa: E402
import frame_navigation as fn  # noqa: E402

REPO = HERE.parents[1]
PRED = {"head_gap_min": 0.10, "head_flip_min": 0.15, "random_flip_max": 0.05}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-items", type=int, default=10)
    ap.add_argument("--max-new", type=int, default=20)
    ap.add_argument("--n-ablate", type=int, default=8)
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
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh

    rng = random.Random(3)
    items = []
    for _ in range(a.n_items):
        shape = rng.choice(fn.SHAPES)
        q, e, used, dist = fn.make_item(shape, rng)
        v = fcr.safe_eval(e)
        if v == int(v):
            items.append({"shape": shape, "q": q, "expr": e, "ans": int(v),
                          "used": used, "dist": dist})

    def encode(q):
        prompt = sm.make_prompt(q)
        enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
        return prompt, enc["input_ids"]

    def value_of(text):
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(text)))))
        except Exception:
            return None

    def generate(ids, attentions=False, ablate_head=None, max_new=None):
        cur = torch.tensor([ids], device=a.device)
        n_in = len(ids)
        handle = None
        if ablate_head is not None:
            L, h = ablate_head

            def hook(module, args):
                args[0][:, :, h * hd:(h + 1) * hd] = 0
            handle = model.model.layers[L].self_attn.o_proj.register_forward_pre_hook(hook)
        try:
            acc = None
            nstep = 0
            for _ in range(max_new or a.max_new):
                o = model(input_ids=cur, output_attentions=attentions)
                nxt = int(o.logits[0, -1].argmax())
                if attentions:
                    # [nl][1, nh, q, k] -> [nl, nh, n_in], normalized per head over input
                    st = torch.stack([o.attentions[l][0, :, -1, :n_in] for l in range(nl)])
                    st = st / st.sum(-1, keepdim=True).clamp_min(1e-9)
                    acc = st if acc is None else acc + st
                    nstep += 1
                if nxt == tok.eos_token_id:
                    break
                cur = torch.cat([cur, torch.tensor([[nxt]], device=a.device)], dim=1)
        finally:
            if handle is not None:
                handle.remove()
        text = tok.decode(cur[0, n_in:], skip_special_tokens=True)
        return text, (acc / max(1, nstep) if acc is not None else None)

    # ---- per-head attention gap -------------------------------------------------------------
    gaps = np.full((nl, nh), np.nan)
    used_m = np.full((nl, nh), np.nan)
    dist_m = np.full((nl, nh), np.nan)
    print(f"== navigation heads :: {name} :: {nl}x{nh} :: {len(items)} items ==", flush=True)
    for k, it in enumerate(items):
        prompt, ids = encode(it["q"])
        U = fn.token_positions(tok, prompt, it["used"])
        D = fn.token_positions(tok, prompt, it["dist"])
        if not U or not D:
            continue
        _, att = generate(ids, attentions=True)
        u = att[:, :, sorted(U)].mean(-1)   # [nl, nh] mean over used tokens
        d = att[:, :, sorted(D)].mean(-1)
        used_m = np.nanmean(np.stack([used_m, u.detach().float().cpu().numpy()]), axis=0)
        dist_m = np.nanmean(np.stack([dist_m, d.detach().float().cpu().numpy()]), axis=0)
        gaps = used_m - dist_m
        if (k + 1) % 5 == 0:
            print(f"  {k+1}/{len(items)}", flush=True)

    flat = [(float(gaps[l, h]), l, h, float(used_m[l, h]), float(dist_m[l, h]))
            for l in range(nl) for h in range(nh)]
    flat.sort(reverse=True)
    print("\n== top heads by used - distractor ==", flush=True)
    for g, l, h, u, d in flat[:10]:
        print(f"   L{l:<3} H{h:<2} gap {g:+.3f}  (used {u:.3f}  dist {d:.3f})", flush=True)
    top_gap, top_l, top_h, _, _ = flat[0]

    # ---- head ablation ----------------------------------------------------------------------
    base = {}
    for it in items[:a.n_ablate]:
        _, ids = encode(it["q"])
        text, _ = generate(ids)
        base[it["q"]] = value_of(text)
    rand_l, rand_h = rng.randrange(nl), rng.randrange(nh)
    res_ab = {"top": [], "random": []}
    for it in items[:a.n_ablate]:
        _, ids = encode(it["q"])
        bv = base[it["q"]]
        for kind, (L, h) in (("top", (top_l, top_h)), ("random", (rand_l, rand_h))):
            text, _ = generate(ids, ablate_head=(L, h))
            res_ab[kind].append(value_of(text) != bv)
    top_flip = float(np.mean(res_ab["top"]))
    rand_flip = float(np.mean(res_ab["random"]))
    print(f"\n== head ablation ==\n   top L{top_l}H{top_h}: {top_flip:.2f}   "
          f"random L{rand_l}H{rand_h}: {rand_flip:.2f}", flush=True)

    checks = {
        "max head gap >= 0.10": top_gap >= PRED["head_gap_min"],
        "top-head ablation flip >= 0.15": top_flip >= PRED["head_flip_min"],
        "random-head ablation flip <= 0.05": rand_flip <= PRED["random_flip_max"],
    }
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "n_layers": nl, "n_heads": nh, "pred": PRED,
           "top": {"gap": top_gap, "layer": top_l, "head": top_h,
                   "used": flat[0][3], "dist": flat[0][4]},
           "top10": [{"gap": g, "layer": l, "head": h, "used": u, "dist": d}
                     for g, l, h, u, d in flat[:10]],
           "ablation": {"top_flip": top_flip, "random_flip": rand_flip,
                        "top_head": [top_l, top_h], "random_head": [rand_l, rand_h]},
           "checks": checks}
    (out / f"navigation_heads_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"navigation_heads_{a.model}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
