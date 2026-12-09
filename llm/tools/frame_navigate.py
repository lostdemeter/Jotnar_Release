#!/usr/bin/env python3
"""Navigate: control what a model generates, by gated moves over (realization, site, α).

Not optimization. Given a prompt and a target (e.g. make it formal), the controller:
  1. predicts candidate moves from a portfolio, at sites (layer x token-position);
  2. gates each move on a probe set: separation = marker(+v) - marker(-v) must be
     sign-correct and > 2x a Gaussian null, without degeneration;
  3. ranks the passing moves and applies the best one to the real prompt;
  4. records the chosen move and the observed effect; REFUSES if nothing passes.

Site has two axes: layer, and token-position:
  last    : inject at the last prompt token (and each new decoding token) -- the decoding site
  all     : inject at every prompt token during prefill (a global push), last during decode
  content : inject at the content span (last alphabetic token before the final punctuation)

    python llm/tools/frame_navigate.py --model qwen25-1.5b-instruct --frame formality \
        --goal formal --prompt "Write a short message to a colleague about the budget:"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]


def want_of(goal: str) -> int:
    return 1 if goal in ("formal", "positive", "up", "more", "certain", "affirmative") else -1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--frame", default="formality")
    ap.add_argument("--goal", default="formal")   # formal/casual, positive/negative
    ap.add_argument("--prompt", default="Write a short message to a colleague about the budget:\nMessage:")
    ap.add_argument("--layers", default="0.4,0.5,0.6,0.7")
    ap.add_argument("--positions", default="last,all,content")
    ap.add_argument("--realizations", default="design_register,content_last")
    ap.add_argument("--alphas", default="0.5")
    ap.add_argument("--probes", type=int, default=4)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--compose", default="", help="frame:goal to compose, e.g. sentiment:negative")
    ap.add_argument("--compose-weight", type=float, default=1.0)
    ap.add_argument("--compose-samples", type=int, default=12)
    ap.add_argument("--compose-probes", type=int, default=4)
    ap.add_argument("--compose-layer2", type=int, default=0,
                    help="inject the composed axis at this layer instead of the primary layer")
    ap.add_argument("--method", default="activation", choices=["activation", "select"],
                    help="composition mechanism: activation steering or decoding-time best-of-N")
    ap.add_argument("--best-of", type=int, default=24)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "navigate"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fracs = [float(x) for x in a.layers.split(",")]
    positions = [x.strip() for x in a.positions.split(",") if x.strip()]
    realizations = [x.strip() for x in a.realizations.split(",") if x.strip()]
    alphas = [float(x) for x in a.alphas.split(",")]
    name = fsd.REGISTRY.get(a.model, a.model)
    tag = f"{a.model}_{a.frame}_{a.goal}_{hashlib.md5(a.prompt.encode()).hexdigest()[:6]}"

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg = fsd.portfolio(a.frame, style)
    # keep only realizations this frame defines (frames have different design names)
    realizations = [r for r in realizations if r.startswith("content") or r in cfg["realizations"]]
    if not realizations:
        raise SystemExit(f"no usable realizations for {a.frame}: {a.realizations}")
    marker = cfg["marker"]
    probe_prompts = cfg["gen_prompts"][:a.probes]
    want = want_of(a.goal)

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    layers = fsd.get_layers(model); nl = len(layers)

    def last_hidden(texts, layer):
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        with torch.no_grad():
            for i in range(0, len(texts), 8):
                enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True,
                          max_length=220).to(a.device)
                hs = model(**enc, output_hidden_states=True).hidden_states[layer].float()
                ix = enc["attention_mask"].sum(1).long() - 1
                H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
        return H

    def direction(pairs, layer):
        H = last_hidden([t for p in pairs for t in p], layer)
        return fsd.unit((H[0::2] - H[1::2]).mean(0))

    def gen(prompt, vec, alpha, mean_norm, layer, pos, samples, seed=10):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        prompt_ids = ids[0].tolist()

        def content_index():
            # last alphabetic token before the final punctuation = the content span
            for j in range(len(prompt_ids) - 1, 0, -1):
                s = tok.decode(prompt_ids[j:j + 1]).strip()
                if s and s.replace("'", "").isalpha():
                    return j
            return len(prompt_ids) - 1

        handle = None
        if vec is not None and alpha != 0.0:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
                    if h.ndim == 3:
                        if pos == "all" and h.shape[1] > 1:
                            h = h + d[None, None, :]
                        elif pos == "content" and h.shape[1] > 1:
                            j = content_index()
                            h[:, j, :] = h[:, j, :] + d[None, :]
                        else:
                            h[:, -1, :] = h[:, -1, :] + d[None, :]
                    else:
                        h[-1, :] = h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = layers[layer - 1].register_forward_hook(hook)
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                kw = dict(max_new_tokens=a.max_new, pad_token_id=tok.eos_token_id)
                if samples > 1:
                    kw.update(do_sample=True, temperature=a.temperature, num_return_sequences=samples)
                else:
                    kw.update(do_sample=False)
                o = model.generate(ids, **kw)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(o.shape[0])]

    def cond(vec, alpha, mean_norm, layer, pos, prompts, samples):
        texts = []
        for p in prompts:
            texts.extend(gen(p, vec, alpha, mean_norm, layer, pos, samples))
        m = [marker(t) for t in texts]
        rep = [fsd.degenerate(t) for t in texts]
        return {"mean": float(np.mean(m)), "rep": float(np.mean(rep)), "texts": texts}

    def mean_norm_at(layer):
        with torch.no_grad():
            probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
            return float(model(probe, output_hidden_states=True).hidden_states[layer].float()[0, -1].norm())

    def gen_ms(prompt, moves, samples, seed=10):
        """Generate with MULTIPLE (layer, vec, alpha) injections -- per-axis sites."""
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        prepared = []
        for layer, vec, al in moves:          # compute norms with NO hooks registered
            if vec is None or al == 0:
                continue
            prepared.append((layer, np.asarray(vec, dtype=np.float64), al, mean_norm_at(layer)))
        handles = []
        for layer, vec, al, mn in prepared:
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def make_hook(tv, al, mn):
                def hook(module, inp, output):
                    def add(h):
                        h = h.clone(); d = (al * mn) * tv
                        if h.ndim == 3:
                            h[:, -1, :] = h[:, -1, :] + d[None, :]
                        else:
                            h[-1, :] = h[-1, :] + d
                        return h
                    return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
                return hook
            handles.append(layers[layer - 1].register_forward_hook(make_hook(tv, al, mn)))
        torch.manual_seed(seed)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                   temperature=a.temperature, num_return_sequences=samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            for h in handles:
                h.remove()
        return [tok.decode(o[i, ids.shape[1]:], skip_special_tokens=True).strip() for i in range(o.shape[0])]

    def cond_ms(moves, prompts, samples, mk):
        texts = []
        for p in prompts:
            texts.extend(gen_ms(p, moves, samples))
        return float(np.mean([mk(t) for t in texts])), texts

    def axis_delta(base_texts, comp_texts, null_texts, mk, w):
        b = float(np.mean([mk(t) for t in base_texts]))
        c = float(np.mean([mk(t) for t in comp_texts]))
        n = float(np.mean([mk(t) for t in null_texts]))
        gm, nm = (c - b) * w, (n - b) * w
        return gm, nm, (gm > max(0.5, 2 * abs(nm)))

    print(f"== navigate {name} :: {a.frame}, goal={a.goal} (want {'+' if want>0 else '-'}), "
          f"prompt={a.prompt!r}", flush=True)
    base = cond(None, 0.0, 1.0, 1, "last", probe_prompts, a.samples)
    print(f"   probe baseline marker {base['mean']:+.2f}  rep {base['rep']:.2f}", flush=True)

    moves = []
    for frac in fracs:
        L = max(1, min(nl, int(round(frac * nl))))
        with torch.no_grad():
            probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
            mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())
        v_null = fsd.unit(np.random.default_rng(7).standard_normal(model.config.hidden_size))
        dirs = {r: direction(cfg["content_pairs"] if r.startswith("content") else cfg["realizations"][r], L)
                for r in realizations}
        for pos in positions:
            for alpha in alphas:
                np_ = cond(v_null, +alpha, mean_norm, L, pos, probe_prompts, a.samples)
                nm_ = cond(v_null, -alpha, mean_norm, L, pos, probe_prompts, a.samples)
                sep_null = np_["mean"] - nm_["mean"]
                for r in realizations:
                    p_ = cond(dirs[r], +alpha, mean_norm, L, pos, probe_prompts, a.samples)
                    m_ = cond(dirs[r], -alpha, mean_norm, L, pos, probe_prompts, a.samples)
                    sep = p_["mean"] - m_["mean"]
                    rep = max(p_["rep"], m_["rep"])
                    ok = (sep > 0 and sep > 2 * abs(sep_null) and (rep - base["rep"]) <= 0.15)
                    moves.append({"realization": r, "layer": L, "position": pos, "alpha": alpha,
                                  "sep": sep, "sep_null": sep_null, "pass": ok, "rep": rep})
                    print(f"   L{L:<3} {pos:<4} {r:<16} a={alpha}  sep {sep:+.2f}  "
                          f"null {sep_null:+.2f}  rep {rep:.2f}  {'PASS' if ok else '----'}", flush=True)

    passing = [m for m in moves if m["pass"]]
    result = {"model": name, "frame": a.frame, "goal": a.goal, "prompt": a.prompt,
              "probe_baseline": base["mean"], "moves": moves}
    if not passing:
        result["verdict"] = "refused"
        best = max(moves, key=lambda m: m["sep"]) if moves else None
        print(f"\n   REFUSED: no move beat 2x the null. best sep {best['sep'] if best else None}", flush=True)
        (out / f"navigate_{tag}.json").write_text(json.dumps(result, indent=2))
        return 2

    best = max(passing, key=lambda m: m["sep"])
    result["chosen"] = best
    result["verdict"] = "accepted"
    if a.method != "select":
        print(f"\n   CHOSEN move: {best['realization']} @ L{best['layer']} pos={best['position']} "
              f"a={best['alpha']} (sep {best['sep']:+.2f} vs null {best['sep_null']:+.2f})", flush=True)

    # apply the accepted move to the real prompt -- and GATE ON THE TARGET PROMPT,
    # not just the probes: a move valid on probes is not automatically valid here.
    L = best["layer"]
    with torch.no_grad():
        probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())
    v = direction(cfg["content_pairs"] if best["realization"].startswith("content")
                  else cfg["realizations"][best["realization"]], L)
    v_null = fsd.unit(np.random.default_rng(7).standard_normal(v.shape[0]))

    if a.compose:
        # Compose a SECOND axis with the chosen move, and re-gate BOTH markers with
        # better resolution: `--compose-samples` on the target prompt AND a held-out
        # probe set (the frame's own neutral prompts) per axis. Composition of certified
        # parts is not certified.
        f2, _, g2 = a.compose.partition(":")
        cfg2 = fsd.portfolio(f2, style)
        marker2 = cfg2["marker"]; want2 = want_of(g2)
        v2 = direction(cfg2["content_pairs"], L)
        cs = a.compose_samples

        def gen_texts(moves, prompts):
            texts = []
            for p in prompts:
                texts.extend(gen_ms(p, moves, cs))
            return texts

        if a.method == "select":
            # DECODING-TIME composition: sample best-of-N per prompt, keep the candidate that
            # maximizes the weaker of the two goal margins. No injection; selection only.
            def select_one(prompt, seed):
                cands = gen(prompt, None, 0.0, 1.0, 1, "last", a.best_of, seed=seed)
                return max(cands, key=lambda t: min(want * marker(t), want2 * marker2(t)))

            def plain(prompt, seed):
                return gen(prompt, None, 0.0, 1.0, 1, "last", a.samples, seed=seed)

            tb = plain(a.prompt, 10); tsel = select_one(a.prompt, 20)
            gm1t = (marker(tsel) - float(np.mean([marker(t) for t in tb]))) * want
            gm2t = (marker2(tsel) - float(np.mean([marker2(t) for t in tb]))) * want2
            ok1t, ok2t = gm1t > 0.5, gm2t > 0.5
            # joint evaluation: both markers on the SAME neutral probe set (message topics),
            # matching the standalone decode-compose test and avoiding the review-probe
            # sentiment ceiling.
            pc = cfg["gen_prompts"][:a.compose_probes]
            base_pc, sel_pc = [], []
            for i, p in enumerate(pc):
                base_pc += plain(p, 10 + i)
                sel_pc.append(select_one(p, 60 + i))
            gm1p = (float(np.mean([marker(t) for t in sel_pc]))
                    - float(np.mean([marker(t) for t in base_pc]))) * want
            gm2p = (float(np.mean([marker2(t) for t in sel_pc]))
                    - float(np.mean([marker2(t) for t in base_pc]))) * want2
            ok1p, ok2p = gm1p > 0.5, gm2p > 0.5
            verdict = ("composed" if (ok1p and ok2p)
                       else "one_sided" if (ok1p or ok2p) else "refused")
            result["compose"] = {
                "frame2": f2, "goal2": g2, "method": "select", "best_of": a.best_of,
                "axis1": {"target": {"gm": gm1t, "nm": 0.0, "ok": ok1t},
                          "probe": {"gm": gm1p, "nm": 0.0, "ok": ok1p}},
                "axis2": {"target": {"gm": gm2t, "nm": 0.0, "ok": ok2t},
                          "probe": {"gm": gm2p, "nm": 0.0, "ok": ok2p}},
                "verdict": verdict,
                "baseline_texts": tb, "composed_texts": [tsel], "null_texts": []}
            result["verdict"] = verdict
            print(f"\n   COMPOSE (select, best-of-{a.best_of}) {a.frame}:{a.goal} + {f2}:{g2}", flush=True)
            for t in tb[:2]:
                print(f"     baseline: {t!r}", flush=True)
            for t in [tsel]:
                print(f"     selected: {t!r}", flush=True)
            print(f"   {a.frame}: target {gm1t:+.2f} {'OK' if ok1t else 'no'}  "
                  f"probe {gm1p:+.2f} {'OK' if ok1p else 'no'}", flush=True)
            print(f"   {f2}: target {gm2t:+.2f} {'OK' if ok2t else 'no'}  "
                  f"probe {gm2p:+.2f} {'OK' if ok2p else 'no'}", flush=True)
            print(f"   COMPOSED VERDICT (probe): {verdict}", flush=True)
            (out / f"navigate_{tag}_{f2}_{g2}_select.json").write_text(json.dumps(result, indent=2))
            return 0

        if a.compose_layer2:
            # MULTI-SITE composition: each axis at its own layer (two hooks).
            L2 = int(a.compose_layer2)
            v2 = direction(cfg2["content_pairs"], L2)
            u1 = fsd.unit(np.random.default_rng(21).standard_normal(v.shape[0]))
            u2 = fsd.unit(np.random.default_rng(22).standard_normal(v.shape[0]))
            moves_real = [(L, want * v, best["alpha"]),
                          (L2, want2 * a.compose_weight * v2, best["alpha"])]
            moves_null = [(L, u1, best["alpha"]), (L2, u2, best["alpha"])]
            bt = gen_texts([], [a.prompt]); ct = gen_texts(moves_real, [a.prompt]); nt = gen_texts(moves_null, [a.prompt])
            gm1t, nm1t, ok1t = axis_delta(bt, ct, nt, marker, want)
            gm2t, nm2t, ok2t = axis_delta(bt, ct, nt, marker2, want2)
            p1 = cfg["gen_prompts"][:a.compose_probes]
            p2 = cfg2["gen_prompts"][:a.compose_probes]
            b1 = gen_texts([], p1); c1 = gen_texts(moves_real, p1); n1 = gen_texts(moves_null, p1)
            b2 = gen_texts([], p2); c2 = gen_texts(moves_real, p2); n2 = gen_texts(moves_null, p2)
            gm1p, nm1p, ok1p = axis_delta(b1, c1, n1, marker, want)
            gm2p, nm2p, ok2p = axis_delta(b2, c2, n2, marker2, want2)
            verdict = ("composed" if (ok1p and ok2p)
                       else "one_sided" if (ok1p or ok2p) else "refused")
            result["compose"] = {
                "frame2": f2, "goal2": g2, "weight": a.compose_weight,
                "multi_site": True, "layer1": L, "layer2": L2,
                "samples": cs, "probes": a.compose_probes,
                "axis1": {"target": {"gm": gm1t, "nm": nm1t, "ok": ok1t},
                          "probe": {"gm": gm1p, "nm": nm1p, "ok": ok1p}},
                "axis2": {"target": {"gm": gm2t, "nm": nm2t, "ok": ok2t},
                          "probe": {"gm": gm2p, "nm": nm2p, "ok": ok2p}},
                "verdict": verdict,
                "baseline_texts": bt, "composed_texts": ct, "null_texts": nt}
            result["verdict"] = verdict
            print(f"\n   COMPOSE (multi-site) {a.frame}:{a.goal}@L{L} + {f2}:{g2}@L{L2} "
                  f"({cs} samples, {a.compose_probes} probes)", flush=True)
            for t in bt[:2]:
                print(f"     baseline: {t!r}", flush=True)
            for t in ct[:4]:
                print(f"     composed: {t!r}", flush=True)
            print(f"   {a.frame}: target {gm1t:+.2f}/{nm1t:+.2f} {'OK' if ok1t else 'no'}  "
                  f"probe {gm1p:+.2f}/{nm1p:+.2f} {'OK' if ok1p else 'no'}", flush=True)
            print(f"   {f2}: target {gm2t:+.2f}/{nm2t:+.2f} {'OK' if ok2t else 'no'}  "
                  f"probe {gm2p:+.2f}/{nm2p:+.2f} {'OK' if ok2p else 'no'}", flush=True)
            print(f"   COMPOSED VERDICT (probe): {verdict}", flush=True)
            (out / f"navigate_{tag}_{f2}_{g2}_ms{L2}_w{a.compose_weight}.json").write_text(json.dumps(result, indent=2))
            return 0

        v_comp = want * v + a.compose_weight * want2 * v2
        rng = np.random.default_rng(11)
        v_null_c = fsd.unit(rng.standard_normal(v.shape[0])) * float(np.linalg.norm(v_comp))
        cs = a.compose_samples

        def axis_gate(alpha, prompts, mk):
            base = cond(None, 0.0, mean_norm, L, "last", prompts, cs)
            comp = cond(v_comp, alpha, mean_norm, L, best["position"], prompts, cs)
            null = cond(v_null_c, alpha, mean_norm, L, best["position"], prompts, cs)
            return (base, comp, null,
                    float(np.mean([mk(t) for t in base["texts"]])),
                    float(np.mean([mk(t) for t in comp["texts"]])),
                    float(np.mean([mk(t) for t in null["texts"]])))

        # target prompt (applied check)
        bt, ct, nt, b1t, c1t, n1t = axis_gate(best["alpha"], [a.prompt], marker)
        _, _, _, b2t, c2t, n2t = axis_gate(best["alpha"], [a.prompt], marker2)
        gm1t, nm1t = (c1t - b1t) * want, (n1t - b1t) * want
        gm2t, nm2t = (c2t - b2t) * want2, (n2t - b2t) * want2
        ok1t = gm1t > max(0.5, 2 * abs(nm1t))
        ok2t = gm2t > max(0.5, 2 * abs(nm2t))
        # held-out probe set per axis (stable measure)
        p1 = cfg["gen_prompts"][:a.compose_probes]
        p2 = cfg2["gen_prompts"][:a.compose_probes]
        _, _, _, b1p, cc1p, nn1p = axis_gate(best["alpha"], p1, marker)
        _, _, _, b2p, cc2p, nn2p = axis_gate(best["alpha"], p2, marker2)
        gm1p, nm1p = (cc1p - b1p) * want, (nn1p - b1p) * want
        gm2p, nm2p = (cc2p - b2p) * want2, (nn2p - b2p) * want2
        ok1p = gm1p > max(0.5, 2 * abs(nm1p))
        ok2p = gm2p > max(0.5, 2 * abs(nm2p))
        verdict = ("composed" if (ok1p and ok2p)
                   else "one_sided" if (ok1p or ok2p) else "refused")
        result["compose"] = {
            "frame2": f2, "goal2": g2, "weight": a.compose_weight, "samples": cs,
            "probes": a.compose_probes,
            "axis1": {"target": {"gm": gm1t, "nm": nm1t, "ok": ok1t},
                      "probe": {"gm": gm1p, "nm": nm1p, "ok": ok1p}},
            "axis2": {"target": {"gm": gm2t, "nm": nm2t, "ok": ok2t},
                      "probe": {"gm": gm2p, "nm": nm2p, "ok": ok2p}},
            "verdict": verdict,
            "baseline_texts": bt["texts"], "composed_texts": ct["texts"], "null_texts": nt["texts"]}
        result["verdict"] = verdict
        print(f"\n   COMPOSE {a.frame}:{a.goal} + {f2}:{g2} (w={a.compose_weight}, "
              f"{cs} samples, {a.compose_probes} probes) at {best['realization']} @ "
              f"L{L}/{best['position']}", flush=True)
        for t in bt["texts"][:2]:
            print(f"     baseline: {t!r}", flush=True)
        for t in ct["texts"][:4]:
            print(f"     composed: {t!r}", flush=True)
        print(f"   {a.frame}: target {gm1t:+.2f}/{nm1t:+.2f} {'OK' if ok1t else 'no'}  "
              f"probe {gm1p:+.2f}/{nm1p:+.2f} {'OK' if ok1p else 'no'}", flush=True)
        print(f"   {f2}: target {gm2t:+.2f}/{nm2t:+.2f} {'OK' if ok2t else 'no'}  "
              f"probe {gm2p:+.2f}/{nm2p:+.2f} {'OK' if ok2p else 'no'}", flush=True)
        print(f"   COMPOSED VERDICT (probe): {verdict}", flush=True)
        (out / f"navigate_{tag}_{f2}_{g2}_w{a.compose_weight}.json").write_text(json.dumps(result, indent=2))
        return 0

    tp = cond(v, +best["alpha"], mean_norm, L, best["position"], [a.prompt], a.samples)
    tm = cond(v, -best["alpha"], mean_norm, L, best["position"], [a.prompt], a.samples)
    tnp = cond(v_null, +best["alpha"], mean_norm, L, best["position"], [a.prompt], a.samples)
    tnm = cond(v_null, -best["alpha"], mean_norm, L, best["position"], [a.prompt], a.samples)
    sep_target = tp["mean"] - tm["mean"]
    sep_null_target = tnp["mean"] - tnm["mean"]
    discrim_ok = (sep_target > 0 and sep_target > 2 * abs(sep_null_target))
    baseline = cond(None, 0.0, mean_norm, L, "last", [a.prompt], a.samples)

    steered = tp if want > 0 else tm
    nulled = tnp if want > 0 else tnm
    # Direct control criterion: did the GOAL side move off the baseline, by more than a
    # random-direction side does on the same prompt? (sep-vs-null on one prompt is noisy.)
    goal_move = (steered["mean"] - baseline["mean"]) * want
    null_move = (nulled["mean"] - baseline["mean"]) * want
    moved_ok = goal_move > max(0.5, 2 * abs(null_move))
    if moved_ok:
        verdict = "accepted"
    elif discrim_ok and goal_move <= 0.5:
        verdict = "no_headroom"   # discrimination exists, but the prompt is at the ceiling
    else:
        verdict = "probe_only"    # gate held on probes but not on this prompt
    result["control"] = {"baseline_texts": baseline["texts"], "steered_texts": steered["texts"],
                         "null_texts": nulled["texts"],
                         "steered_marker": steered["mean"], "baseline_marker": baseline["mean"],
                         "null_marker": nulled["mean"], "sep_target": sep_target,
                         "sep_null_target": sep_null_target, "discrim_ok": discrim_ok,
                         "goal_move": goal_move, "null_move": null_move, "moved_ok": moved_ok}
    result["verdict"] = verdict
    print(f"\n   APPLIED to prompt (want {a.goal}):", flush=True)
    for t in baseline["texts"][:3]:
        print(f"     baseline: {t!r}", flush=True)
    for t in steered["texts"][:3]:
        print(f"     steered : {t!r}", flush=True)
    for t in nulled["texts"][:2]:
        print(f"     null    : {t!r}", flush=True)
    print(f"   target: baseline marker {baseline['mean']:+.2f} -> steered {steered['mean']:+.2f} "
          f"(null {nulled['mean']:+.2f}); goal_move {goal_move:+.2f} vs null_move {null_move:+.2f} "
          f"-> {verdict}", flush=True)

    (out / f"navigate_{tag}.json").write_text(json.dumps(result, indent=2))
    print("\nwrote", out / f"navigate_{tag}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
