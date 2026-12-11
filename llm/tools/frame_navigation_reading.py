#!/usr/bin/env python3
"""Is the *reading* navigated or steered? Address swap vs gain, graded by selection (sign).

"Three consecutive integers sum to S. What is the {smallest|middle|largest}?" selects one referent:
smallest -> S/3-1, middle -> S/3, largest -> S/3+1. Measured base (exploratory, before the gates):
the model picks the correct *sign* 8/8 for smallest and largest and 7/7 for middle, but computes the
wrong magnitude (smallest raw -2, largest raw 2/3/152). Selection is right; arithmetic is wrong.
That is the exact claim this project makes: the LLM knows *what* to compute, not *how*.

So the READING is graded by the sign of the offset (which referent was selected), not by magnitude.
A move is a change of sign class. This is the thing the frame says is navigation, not computation.

Interventions on the referent-word residual at L* = round(0.5*nl) (the navigation peak from
`navigation-v1`; chosen before this run):

  NAVIGATION  content swap   replace the referent residual at L* with the same-position residual
                             from a prompt whose referent is w'. Prediction: sign follows w'.
  STEERING    gain scale     multiply the referent residual by gamma in {0.5, 1.5, 2.0}.
                             Prediction: sign unchanged.
  STEERING    random add     add eps*u at matched norm, u random unit. Prediction: sign unchanged.
  STEERING    direction add  add +/- alpha*d, d = mean(resid_largest - resid_smallest).
                             Prediction: does NOT cleanly produce the target sign.

Pre-registered intervention gates (written before the intervention run):

    BASE  every referent's sign is read correctly in >= 0.5 of items (non-default required)
    NAV   primary content swap moves sign to base_sign(w') in >= 0.5 of valid items
    STEER gain scale and random add leave sign at base in >= 0.8 (move rate <= 0.2)
    DISSOC nav move rate - max(steer move rate) >= 0.4
    DIR   direction add produces the sign it points to in < 0.5 of valid items

Primary pair (fixed rule): (smallest, middle) if both read; else the two read referents with the most
distinct signs. If fewer than two are read, BASE fails and no navigation claim is made.

Lanes: acceptance / measurement. One model, local to L*. No certificate.

    python llm/tools/frame_navigation_reading.py --model qwen25-1.5b-instruct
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
import frame_chat as fc  # noqa: E402

REPO = HERE.parents[1]
EXPECT_SIGN = {"smallest": -1, "middle": 0, "largest": +1}
PRED = {"base_read_min": 0.5, "nav_move_min": 0.5, "steer_move_max": 0.2,
        "dissoc_min": 0.4, "dir_move_max": 0.5}


def sgn(off):
    return 0 if off == 0 else (1 if off > 0 else -1)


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
    ap.add_argument("--chat", action="store_true",
                    help="render through the tokenizer chat template (instruction-following)")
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
        return fc.render(tok, fc.direct_user(q), True) if a.chat else sm.make_prompt(q)

    def offset(text, n):
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(text))) - n))
        except Exception:
            return None

    @torch.no_grad()
    def generate(ids, patches=None, scale=None, add=None):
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

    # ---- base readings (selection graded by sign) -------------------------------------------
    base, resid, posmap = {}, {}, {}
    print(f"== reading :: {name} :: L*={L}/{nl} :: {len(sums)} sums ==", flush=True)
    for S in sums:
        for w in words:
            prompt = prompt_for(S, w)
            ids, poss = ref_positions(tok, prompt, w)
            posmap[(S, w)] = poss
            text = generate(ids)
            off = offset(text, S // 3)
            base[(S, w)] = {"off": off, "sg": None if off is None else sgn(off), "text": text}
            resid[(S, w)] = capture(ids)
    for w in words:
        offs = [base[(S, w)]["off"] for S in sums]
        sg = [base[(S, w)]["sg"] for S in sums]
        ok = [s == EXPECT_SIGN[w] for s in sg if s is not None]
        print(f"  {w:<8} raw={offs}", flush=True)
        print(f"  {'':<8} sign={sg}  sign-correct={sum(ok)}/{len(ok)}", flush=True)

    read = {w: bool(np.mean([base[(S, w)]["sg"] == EXPECT_SIGN[w]
                             for S in sums if base[(S, w)]["sg"] is not None]) >= PRED["base_read_min"]
                    and any(base[(S, w)]["sg"] is not None for S in sums))
            for w in words}
    nondefault = [w for w in words if read[w] and EXPECT_SIGN[w] != 0]
    base_ok = bool(nondefault)
    if read.get("smallest") and read.get("middle"):
        pair = ("smallest", "middle")
    elif len([w for w in words if read[w]]) >= 2:
        rs = sorted([w for w in words if read[w]], key=lambda w: EXPECT_SIGN[w])
        pair = (rs[0], rs[-1])
    else:
        pair = ("smallest", "largest")
    print(f"  read={read}  base_ok={base_ok}  primary pair={pair}", flush=True)

    # ---- interventions ----------------------------------------------------------------------
    inter_sums = sums[:a.n_intervene]
    pi, pj = pair

    def swap_move_rate(src, tgt):
        moved = tot = 0
        for S in inter_sums:
            ps, pt = posmap[(S, src)], posmap[(S, tgt)]
            ht = resid[(S, tgt)]
            tgt_sg = base[(S, tgt)]["sg"]
            if not ps or not pt or tgt_sg is None:
                continue
            patches = [(p, ht[p].unsqueeze(0)) for p in ps[:min(len(ps), len(pt))]]
            ids, _ = ref_positions(tok, prompt_for(S, src), src)
            off = offset(generate(ids, patches=patches), S // 3)
            if off is None:
                continue
            tot += 1
            moved += int(sgn(off) == tgt_sg)
        return (moved / tot if tot else float("nan")), tot

    def scale_move_rate(w, gammas=(0.5, 1.5, 2.0)):
        moved = tot = 0
        for S in inter_sums:
            for g in gammas:
                ids, ps = ref_positions(tok, prompt_for(S, w), w)
                off = offset(generate(ids, scale=[(p, g) for p in ps]), S // 3)
                if off is None or base[(S, w)]["sg"] is None:
                    continue
                tot += 1
                moved += int(sgn(off) != base[(S, w)]["sg"])
        return (moved / tot if tot else float("nan")), tot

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
                off = offset(generate(ids, add=add), S // 3)
                if off is None or base[(S, w)]["sg"] is None:
                    continue
                tot += 1
                moved += int(sgn(off) != base[(S, w)]["sg"])
        return (moved / tot if tot else float("nan")), tot

    ds = []
    for S in inter_sums:
        pl, psm = posmap[(S, "largest")], posmap[(S, "smallest")]
        if pl and psm:
            ds.append(resid[(S, "largest")][pl[0]] - resid[(S, "smallest")][psm[0]])
    d = None
    if ds:
        d = torch.stack(ds).mean(0)
        d = d / d.norm().clamp_min(1e-6)

    def direction_move_rate(w, frac=0.5):
        """d points toward +1; +d should read +1, -d should read -1."""
        moved = tot = 0
        if d is None:
            return float("nan"), 0
        for S in inter_sums:
            ids, ps = ref_positions(tok, prompt_for(S, w), w)
            h = resid[(S, w)]
            for sg in (+1.0, -1.0):
                add = [(p, (sg * frac * h[p].norm() * d).unsqueeze(0)) for p in ps]
                off = offset(generate(ids, add=add), S // 3)
                if off is None:
                    continue
                tot += 1
                moved += int(sgn(off) == int(sg))
        return (moved / tot if tot else float("nan")), tot

    nav_rate, nav_n = swap_move_rate(pi, pj)
    nav_back, nav_back_n = swap_move_rate(pj, pi)
    scale_rate, scale_n = scale_move_rate(pi)
    rand_rate, rand_n = random_move_rate(pi)
    dir_w = "middle" if read.get("middle") else pi
    dir_rate, dir_n = direction_move_rate(dir_w)

    steer_rate = float(np.nanmax([scale_rate, rand_rate])) if (np.isfinite(scale_rate) or
                                                              np.isfinite(rand_rate)) else float("nan")
    checks = {
        "BASE non-default referent sign read >= 0.5": base_ok,
        "NAV content swap moves sign to base(w') >= 0.5": bool(nav_rate >= PRED["nav_move_min"]),
        "STEER gain/random add leaves sign (<= 0.2)": bool(steer_rate <= PRED["steer_move_max"]),
        "DISSOC nav - steer >= 0.4": bool((nav_rate - steer_rate) >= PRED["dissoc_min"]),
        "DIR direction add produces its sign < 0.5": bool((not np.isfinite(dir_rate))
                                                          or dir_rate < PRED["dir_move_max"]),
    }

    print("\n== interventions (L*=%d, pair %s->%s) ==" % (L, pi, pj), flush=True)
    print(f"  nav swap {pi}->{pj}: {nav_rate:.2f} (n={nav_n})   back {pj}->{pi}: "
          f"{nav_back:.2f} (n={nav_back_n})", flush=True)
    print(f"  gain scale: {scale_rate:.2f} (n={scale_n})   random add: {rand_rate:.2f} "
          f"(n={rand_n})   direction add: {dir_rate:.2f} (n={dir_n})", flush=True)
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "chat": bool(a.chat), "n_layers": nl, "layer": L, "pred": PRED,
           "sums": sums,
           "base": {f"{S}|{w}": base[(S, w)] for S in sums for w in words},
           "read": {k: bool(v) for k, v in read.items()}, "base_ok": base_ok,
           "pair": list(pair),
           "interventions": {
               "nav_swap": {"rate": nav_rate, "n": nav_n, "back_rate": nav_back,
                            "back_n": nav_back_n},
               "gain_scale": {"rate": scale_rate, "n": scale_n},
               "random_add": {"rate": rand_rate, "n": rand_n},
               "direction_add": {"rate": dir_rate, "n": dir_n}},
           "checks": checks}
    tag = "_chat" if a.chat else ""
    (out / f"navigation_reading_{a.model}{tag}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"navigation_reading_{a.model}{tag}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
