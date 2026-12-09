#!/usr/bin/env python3
"""Context-estimated direction: does estimating the second axis under the first axis's
perturbation rescue composition?

The diagnosis (`compose-diag`) was competition: the formality direction consumes the
model's capacity, so an *unperturbed* sentiment direction does not express. The principled
fix is to estimate the sentiment direction on hidden states that already carry the formality
perturbation, then compose at the two sites.

For a fixed (L1, L2):
  v_f   = formality direction at L1 (design_register)
  v_s   = sentiment direction at L2 estimated on CLEAN states
  v_s^c = sentiment direction at L2 estimated with the formality hook active at L1
Then gate two compositions on the target prompt and a per-axis probe set (resolution gate):
  compose_clean   = want_f * v_f @ L1  +  w * want_s * v_s   @ L2
  compose_context = want_f * v_f @ L1  +  w * want_s * v_s^c @ L2
against a two-site random null. Reports cos(v_s, v_s^c) and the per-axis verdicts.

    python llm/tools/frame_context_direction.py --model mistral-7b-v02 \
        --layer1 16 --layer2 22 --goal1 formal --goal2 positive
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]


def want_of(goal):
    return 1 if goal in ("formal", "positive", "up", "more", "certain") else -1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--layer1", type=int, default=16)
    ap.add_argument("--layer2", type=int, default=22)
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--prompt", default="Write a quick note to a friend about the budget:")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--probes", type=int, default=4)
    ap.add_argument("--sent-probe-mode", default="review", choices=["review", "neutral"])
    ap.add_argument("--skip-context", action="store_true")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "context-dir"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    w1 = want_of(a.goal1); w2 = want_of(a.goal2)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    cfg_s = fsd.portfolio("sentiment", style)
    m_f, m_s = cfg_f["marker"], cfg_s["marker"]
    P_f = cfg_f["gen_prompts"][:a.probes]
    if a.sent_probe_mode == "neutral":
        P_s = [f"Describe the {n}:\nDescription:" for n in fsd.NOUNS[:a.probes]]
    else:
        P_s = cfg_s["gen_prompts"][:a.probes]

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    layers = fsd.get_layers(model); nl = len(layers)

    def mean_norm_at(layer):
        with torch.no_grad():
            probe = torch.tensor([tok("Write a short message.")["input_ids"]], device=a.device)
            return float(model(probe, output_hidden_states=True).hidden_states[layer].float()[0, -1].norm())

    def last_hidden(texts, L, inject=None):
        """Last-token hidden at layer L. inject=(layer, vec, alpha, mean_norm) optional."""
        H = np.zeros((len(texts), model.config.hidden_size), dtype=np.float64)
        handle = None
        if inject is not None:
            Li, vec, al, mn = inject
            tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)

            def hook(module, inp, output):
                def add(h):
                    h = h.clone(); d = (al * mn) * tv
                    h[:, -1, :] = h[:, -1, :] + d[None, :]
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = layers[Li - 1].register_forward_hook(hook)
        try:
            with torch.no_grad():
                for i in range(0, len(texts), 8):
                    enc = tok(texts[i:i + 8], return_tensors="pt", padding=True, truncation=True,
                              max_length=220).to(a.device)
                    hs = model(**enc, output_hidden_states=True).hidden_states[L].float()
                    ix = enc["attention_mask"].sum(1).long() - 1
                    H[i:i + len(enc["input_ids"])] = hs[torch.arange(len(enc["input_ids"])), ix].cpu().numpy()
        finally:
            if handle is not None:
                handle.remove()
        return H

    def direction(pairs, L, inject=None):
        H = last_hidden([t for p in pairs for t in p], L, inject)
        return fsd.unit((H[0::2] - H[1::2]).mean(0))

    mn1 = mean_norm_at(a.layer1)
    mn2 = mean_norm_at(a.layer2)
    v_f = direction(cfg_f["realizations"]["design_register"], a.layer1)
    v_s = direction(cfg_s["content_pairs"], a.layer2)
    # context-estimated: formality perturbation active while estimating sentiment at L2
    v_sc = direction(cfg_s["content_pairs"], a.layer2, inject=(a.layer1, w1 * v_f, a.alpha, mn1))

    def gen_multi(prompt, moves, samples, seed=10):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        handles = []
        for layer, vec, al in moves:
            if vec is None or al == 0:
                continue
            tv = torch.tensor(np.asarray(vec, dtype=np.float64), dtype=torch.bfloat16, device=a.device)
            mn = mn2 if layer == a.layer2 else mn1

            def make(tv, al, mn):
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
            handles.append(layers[layer - 1].register_forward_hook(make(tv, al, mn)))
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

    def texts_for(moves, prompts):
        t = []
        for p in prompts:
            t.extend(gen_multi(p, moves, a.samples))
        return t

    def gated(base_t, comp_t, null_t, mk, w):
        b = float(np.mean([mk(t) for t in base_t]))
        c = float(np.mean([mk(t) for t in comp_t]))
        n = float(np.mean([mk(t) for t in null_t]))
        gm, nm = (c - b) * w, (n - b) * w
        return gm, nm, (gm > max(0.5, 2 * abs(nm)))

    u1 = fsd.unit(np.random.default_rng(31).standard_normal(v_f.shape[0]))
    u2 = fsd.unit(np.random.default_rng(32).standard_normal(v_s.shape[0]))
    moves_clean = [(a.layer1, w1 * v_f, a.alpha), (a.layer2, a.weight * w2 * v_s, a.alpha)]
    moves_ctx = [(a.layer1, w1 * v_f, a.alpha), (a.layer2, a.weight * w2 * v_sc, a.alpha)]
    moves_null = [(a.layer1, u1, a.alpha), (a.layer2, u2, a.alpha)]

    def evaluate(moves, label):
        bt = texts_for([], [a.prompt]); ct = texts_for(moves, [a.prompt]); nt = texts_for(moves_null, [a.prompt])
        gm1t, nm1t, ok1t = gated(bt, ct, nt, m_f, w1)
        gm2t, nm2t, ok2t = gated(bt, ct, nt, m_s, w2)
        b1 = texts_for([], P_f); c1 = texts_for(moves, P_f); n1 = texts_for(moves_null, P_f)
        b2 = texts_for([], P_s); c2 = texts_for(moves, P_s); n2 = texts_for(moves_null, P_s)
        print(f"      probe baselines: formality {float(np.mean([m_f(t) for t in b1])):+.2f}  "
              f"sentiment {float(np.mean([m_s(t) for t in b2])):+.2f}", flush=True)
        gm1p, nm1p, ok1p = gated(b1, c1, n1, m_f, w1)
        gm2p, nm2p, ok2p = gated(b2, c2, n2, m_s, w2)
        verdict = ("composed" if (ok1p and ok2p) else "one_sided" if (ok1p or ok2p) else "refused")
        print(f"\n   [{label}] {a.goal1}@L{a.layer1} + {a.goal2}@L{a.layer2} (w={a.weight})", flush=True)
        for t in ct[:3]:
            print(f"      composed: {t!r}", flush=True)
        print(f"      {a.goal1}: target {gm1t:+.2f}/{nm1t:+.2f} {'OK' if ok1t else 'no'}  "
              f"probe {gm1p:+.2f}/{nm1p:+.2f} {'OK' if ok1p else 'no'}", flush=True)
        print(f"      {a.goal2}: target {gm2t:+.2f}/{nm2t:+.2f} {'OK' if ok2t else 'no'}  "
              f"probe {gm2p:+.2f}/{nm2p:+.2f} {'OK' if ok2p else 'no'}", flush=True)
        print(f"      VERDICT (probe): {verdict}", flush=True)
        return {"label": label, "verdict": verdict,
                "axis1": {"target": {"gm": gm1t, "nm": nm1t, "ok": ok1t},
                          "probe": {"gm": gm1p, "nm": nm1p, "ok": ok1p}},
                "axis2": {"target": {"gm": gm2t, "nm": nm2t, "ok": ok2t},
                          "probe": {"gm": gm2p, "nm": nm2p, "ok": ok2p}},
                "composed_texts": ct}

    print(f"== context-direction {name}: cos(v_s, v_s^c) = {float(v_s @ v_sc):+.3f}", flush=True)
    res = {"model": name, "layer1": a.layer1, "layer2": a.layer2, "alpha": a.alpha,
           "weight": a.weight, "samples": a.samples, "probes": a.probes,
           "cos_clean_context": float(v_s @ v_sc)}
    res["clean"] = evaluate(moves_clean, "clean sentiment direction")
    if not a.skip_context:
        res["context"] = evaluate(moves_ctx, "context-estimated sentiment direction")
    (out / f"ctxdir_{a.model}_L{a.layer1}_{a.layer2}_{a.sent_probe_mode}_w{a.weight}.json").write_text(json.dumps(res, indent=2))
    print("\nwrote", out / f"ctxdir_{a.model}_L{a.layer1}_{a.layer2}_{a.sent_probe_mode}_w{a.weight}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
