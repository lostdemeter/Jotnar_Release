#!/usr/bin/env python3
"""Is the *reading* navigated or steered? Address swap vs gain, on one ambiguous item.

"Three consecutive integers sum to S. What is the {smallest|middle|largest}?" has a correct answer
that differs only by which referent is read: S/3-1, S/3, S/3+1. The frame says the reading is a
selection (navigation: *which* content is read), not a computation, so steering (gain) cannot move
it. This tests that directly, at one pre-registered site.

Interventions on the referent-word residual at layer L* = round(0.5*nl) (the navigation peak from
`navigation-v1`; chosen before this run, not from a sweep):

  NAVIGATION  content swap   replace the referent residual at L* with the same-position residual
                             from a prompt whose referent is w'. Prediction: offset follows w'.
  STEERING    gain scale     multiply the referent residual by gamma in {0.5, 1.5, 2.0}.
                             Prediction: offset unchanged (discrete content, not gain).
  STEERING    random add     add eps*u at matched norm, u random unit. Prediction: unchanged.
  STEERING    direction add  add +/- alpha*d where d = mean(resid_largest - resid_smallest).
                             Prediction: does NOT cleanly produce the target reading.

Pre-registered (written before the run):

    BASE  a non-default referent is read correctly (offset = -1 or +1) in >= 0.5 of items
    NAV   primary content swap moves offset to base(w') in >= 0.5 of valid items
    STEER gain scale and random add leave offset at base in >= 0.8 (move rate <= 0.2)
    DISSOC nav move rate - max(steer move rate) >= 0.4
    DIR   direction add moves to the target reading in < 0.5 of valid items

If BASE fails, the model collapses every referent to the mean: there is no reading to intervene on,
the conceptual test is null, and no navigation claim is made.

Primary pair (fixed rule): (smallest, middle) if both read; else the two read referents with the most
distinct offsets; if fewer than two are read, the pair is (smallest, largest) and BASE fails.

Lanes: acceptance / measurement. One model, one intervention type per family, local to L*. No certificate.

    python llm/tools/frame_navigation_reading.py --model qwen25-1.5b-instruct
"""
from __future__ import annotations

import argparse
import json
import math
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
EXPECT = {"smallest": -1, "middle": 0, "largest": +1}
PRED = {"base_read_min": 0.5, "nav_move_min": 0.5, "steer_move_max": 0.2,
        "dissoc_min": 0.4, "dir_move_max": 0.5}


def ref_positions(tok, prompt, word):
    enc = tok(prompt, return_offsets_mapping=True, add_special_tokens=True)
    offs = enc["offset_mapping"]
    s = prompt.index(word)
    lo, hi = s, s + len(word)
    return enc["input_ids"], [i for i, (a, b) in enumerate(offs)
                              if a != b and a < hi and b > lo]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-sums", type=int, default=8)
    ap.add_argument("--n-intervene", type=int, default=4, help="sums used for interventions")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--layer-frac", type=float, default=0.5)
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
    L = max(1, min(nl - 2, int(round(a.layer_frac * nl))))

    sums = [3 * n for n in range(10, 10 + 4 * a.n_sums, 4)][:a.n_sums]
    words = ["smallest", "middle", "largest"]

    def prompt_for(S, w):
        q = f"Three consecutive integers sum to {S}. What is the {w}?"
        return sm.make_prompt(q)

    def reading(text, n):
        try:
            v = float(fcr.safe_eval(fcr.parse_expr(text)))
        except Exception:
            return None
        off = int(round(v - n))
        return off if -1 <= off <= 1 else None

    @torch.no_grad()
    def generate(ids, pos=None, patches=None, scale=None, add=None):
        cur = torch.tensor([ids], device=a.device)
        n_in = len(ids)
        handle = None
        if patches or scale or add:
            def hook(module, args):
                h = args[0]
                if patches:
                    for p, vec in patches:
                        h[:, p, :] = vec
                if scale:
                    for p, g in scale:
                        h[:, p, :] = h[:, p, :] * g
                if add:
                    for p, vec in add:
                        h[:, p, :] = h[:, p, :] + vec
            handle = model.model.layers[L].register_forward_pre_hook(hook)
        try:
            for _ in range(a.max_new):
                o = model(input_ids=cur)
                nxt = int(o.logits[0, -1].argmax())
                if nxt == tok.eos_token_id:
                    break
                cur = torch.cat([cur, torch.tensor([[nxt]], device=a.device)], dim=1)
        finally:
            if handle is not None:
                handle.remove()
        return tok.decode(cur[0, n_in:], skip_special_tokens=True)

    @torch.no_grad()
    def capture(ids):
        store = {}
        def hook(module, args):
            store["h"] = args[0][0].detach().clone()
        handle = model.model.layers[L].register_forward_pre_hook(hook)
        try:
            model(input_ids=torch.tensor([ids], device=a.device))
        finally:
            handle.remove()
        return store["h"]

    # ---- base readings ----------------------------------------------------------------------
    base, resid, posmap = {}, {}, {}
    print(f"== reading :: {name} :: L*={L}/{nl} :: {len(sums)} sums ==", flush=True)
    for S in sums:
        for w in words:
            prompt = prompt_for(S, w)
            ids, poss = ref_positions(tok, prompt, w)
            posmap[(S, w)] = poss
            text = generate(ids)
            off = reading(text, S // 3)
            base[(S, w)] = {"off": off, "text": text, "valid": off is not None}
            resid[(S, w)] = capture(ids)
    for w in words:
        offs = [base[(S, w)]["off"] for S in sums]
        hit = [o == EXPECT[w] for o in offs if o is not None]
        print(f"  {w:<8} offsets {offs}  read {np.mean(hit) if hit else 0:.2f}", flush=True)

    # ---- choose the primary pair by the fixed rule ------------------------------------------
    read = {w: np.mean([base[(S, w)]["off"] == EXPECT[w] for S in sums]) >= PRED["base_read_min"]
            for w in words}
    nondefault = [w for w in words if read[w] and EXPECT[w] != 0]
    base_ok = bool(nondefault)
    if read.get("smallest") and read.get("middle"):
        pair = ("smallest", "middle")
    elif len([w for w in words if read[w]]) >= 2:
        rs = [w for w in words if read[w]]
        pair = sorted(rs, key=lambda w: EXPECT[w])[0], sorted(rs, key=lambda w: EXPECT[w])[-1]
    else:
        pair = ("smallest", "largest")
    print(f"  read={read}  base_ok={base_ok}  primary pair={pair}", flush=True)

    # ---- interventions ----------------------------------------------------------------------
    inter_sums = sums[:a.n_intervene]
    pi, pj = pair

    def valid_off(S, w, text):
        return reading(text, S // 3)

    def swap_move_rate(src, tgt):
        moved = tot = 0
        for S in inter_sums:
            ps, pt = posmap[(S, src)], posmap[(S, tgt)]
            hs, ht = resid[(S, src)], resid[(S, tgt)]
            tgt_off = base[(S, tgt)]["off"]
            if not ps or not pt or tgt_off is None:
                continue
            patches = [(p, ht[p].unsqueeze(0)) for p in ps[:min(len(ps), len(pt))]]
            ids, _ = ref_positions(tok, prompt_for(S, src), src)
            off = valid_off(S, src, generate(ids, patches=patches))
            if off is None:
                continue
            tot += 1
            moved += int(off == tgt_off)
        return moved / tot if tot else float("nan"), tot

    def scale_move_rate(w, gammas=(0.5, 1.5, 2.0)):
        moved = tot = 0
        for S in inter_sums:
            for g in gammas:
                ids, ps = ref_positions(tok, prompt_for(S, w), w)
                off = valid_off(S, w, generate(ids, scale=[(p, g) for p in ps]))
                if off is None:
                    continue
                tot += 1
                moved += int(off != base[(S, w)]["off"])
        return moved / tot if tot else float("nan"), tot

    def random_move_rate(w, draws=4, frac=0.5):
        moved = tot = 0
        rr = random.Random(7)
        for S in inter_sums:
            ids, ps = ref_positions(tok, prompt_for(S, w), w)
            h = resid[(S, w)]
            for _ in range(draws):
                add = []
                for p in ps:
                    u = torch.tensor([rr.gauss(0, 1) for _ in range(h.shape[1])],
                                     device=a.device, dtype=h.dtype)
                    u = u / u.norm().clamp_min(1e-6)
                    add.append((p, (frac * h[p].norm() * u).unsqueeze(0)))
                off = valid_off(S, w, generate(ids, add=add))
                if off is None:
                    continue
                tot += 1
                moved += int(off != base[(S, w)]["off"])
        return moved / tot if tot else float("nan"), tot

    # direction d = mean(resid_largest - resid_smallest) at the shared referent position
    d = None
    ds = []
    for S in inter_sums:
        pl, ps_ = posmap[(S, "largest")], posmap[(S, "smallest")]
        if pl and ps_:
            ds.append(resid[(S, "largest")][pl[0]] - resid[(S, "smallest")][ps_[0]])
    if ds:
        d = torch.stack(ds).mean(0)
        d = d / d.norm().clamp_min(1e-6)

    def direction_move_rate(w, frac=0.5):
        """d = mean(resid_largest - resid_smallest) points toward +1, so +d should read +1 and
        -d should read -1. Does a linear direction carry the reading?"""
        moved = tot = 0
        if d is None:
            return float("nan"), 0
        for S in inter_sums:
            ids, ps = ref_positions(tok, prompt_for(S, w), w)
            h = resid[(S, w)]
            for sg in (+1.0, -1.0):
                add = [(p, (sg * frac * h[p].norm() * d).unsqueeze(0)) for p in ps]
                off = valid_off(S, w, generate(ids, add=add))
                if off is None:
                    continue
                tot += 1
                moved += int(off == int(sg))
        return moved / tot if tot else float("nan"), tot

    nav_rate, nav_n = swap_move_rate(pi, pj)
    nav_back, nav_back_n = swap_move_rate(pj, pi)
    scale_rate, scale_n = scale_move_rate(pi)
    rand_rate, rand_n = random_move_rate(pi)
    # direction on the *default* referent (middle) if available: push toward each pole
    dir_w = "middle" if read.get("middle") else pi
    dir_rate, dir_n = direction_move_rate(dir_w)

    steer_rate = float(np.nanmax([scale_rate, rand_rate]))
    checks = {
        "BASE a non-default referent is read >= 0.5": base_ok,
        "NAV content swap moves to base(w') >= 0.5": nav_rate >= PRED["nav_move_min"],
        "STEER gain/random add leaves reading (<= 0.2)": steer_rate <= PRED["steer_move_max"],
        "DISSOC nav - steer >= 0.4": (nav_rate - steer_rate) >= PRED["dissoc_min"],
        "DIR direction add moves < 0.5": (not np.isfinite(dir_rate)) or dir_rate < PRED["dir_move_max"],
    }

    print("\n== interventions (L*=%d, pair %s->%s) ==" % (L, pi, pj), flush=True)
    print(f"  nav swap {pi}->{pj}: {nav_rate:.2f} (n={nav_n})   back {pj}->{pi}: "
          f"{nav_back:.2f} (n={nav_back_n})", flush=True)
    print(f"  gain scale: {scale_rate:.2f} (n={scale_n})   random add: {rand_rate:.2f} "
          f"(n={rand_n})   direction add: {dir_rate:.2f} (n={dir_n})", flush=True)
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "n_layers": nl, "layer": L, "pred": PRED, "sums": sums,
           "base": {f"{S}|{w}": base[(S, w)] for S in sums for w in words},
           "read": read, "base_ok": base_ok, "pair": list(pair),
           "interventions": {
               "nav_swap": {"rate": nav_rate, "n": nav_n, "back_rate": nav_back,
                            "back_n": nav_back_n},
               "gain_scale": {"rate": scale_rate, "n": scale_n},
               "random_add": {"rate": rand_rate, "n": rand_n},
               "direction_add": {"rate": dir_rate, "n": dir_n}},
           "checks": checks}
    (out / f"navigation_reading_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"navigation_reading_{a.model}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
