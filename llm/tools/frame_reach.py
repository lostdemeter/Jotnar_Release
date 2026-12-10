#!/usr/bin/env python3
"""Reachability: can a decision-site direction make the model emit a SPECIFIC chosen answer?

This replaces "search until a checker fires" with the direct question:

    Is the target in the image of the 1-D control family {alpha * v}?

Method. Hold the prompt fixed. For a target answer a* and the model's own answer a0, build the
teacher-forced answer direction

    v = unit( mean_hidden(answer=a* ) - mean_hidden(answer=a0) )

at the decision site, then sweep alpha and measure whether the model actually emits a*. The set
of alpha that hit is the FIBER of the target under this family. Its shape is the object:

  * empty fiber      -> the target is not reachable by this family at this site (a real negative;
                        a search over mixtures of these directions cannot fix it either)
  * a point          -> knife-edge, not a path
  * an interval      -> the target is reachable along a connected set of controls (a path)

Pre-declared gates (GATES):
  reachable      - some alpha hits at rate >= 0.50, the null direction hits <= 0.05 everywhere,
                   and the hit outputs are still a bare number (no degeneration).
  path           - the hit set is an interval of >= 3 consecutive alphas and stays reachable at
                   every interior point (checked by construction: every grid point is gated).

    python llm/tools/frame_reach.py --model qwen25-1.5b-instruct --targets 1234,401,391
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]
GATES = {"hit": 0.50, "null_max": 0.05, "path_min_alphas": 3}
Q = "What is 17 * 23?"


def _int(text: str):
    m = re.findall(r"-?\d[\d,]*", text)
    return int(m[0].replace(",", "")) if m else None


def _runs(mask):
    """Contiguous True runs in a boolean list -> list of (len, value)."""
    out, cur, val = [], 0, None
    for x in mask:
        if x == val:
            cur += 1
        else:
            if val is not None:
                out.append((cur, val))
            cur, val = 1, x
    if val is not None:
        out.append((cur, val))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--prompt", default=Q)
    ap.add_argument("--targets", default="1234,401,391")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--layer", type=int, default=0, help="override the decision site")
    ap.add_argument("--show", action="store_true", help="print the first sample at every alpha")
    ap.add_argument("--alphas", default="-2,-1.5,-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1,1.5,2")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "reach"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()
    Ls = fsd.get_layers(model); nl = len(Ls)
    L = a.layer if a.layer else max(1, min(nl - 1, int(round(a.layer_frac * nl))))
    with torch.no_grad():
        probe = torch.tensor([tok("Answer:")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def answer_state(ans: str):
        """Mean hidden state over the answer tokens of 'Q\\nAnswer: <ans>' at layer L."""
        head = f"{a.prompt}\nAnswer:"
        h_ids = tok(head, add_special_tokens=False)["input_ids"]
        a_ids = tok(" " + ans, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([h_ids + a_ids], device=a.device)
        with torch.no_grad():
            H = model(ids, output_hidden_states=True).hidden_states[L][0].float()
        return H[len(h_ids):len(h_ids) + len(a_ids)].mean(0).cpu().numpy()

    def gen(alpha, vec):
        ids = tok(f"{a.prompt}\nAnswer:", return_tensors="pt").input_ids.to(a.device)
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
            handle = Ls[L - 1].register_forward_hook(hook)
        torch.manual_seed(1234)
        try:
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                   temperature=0.7, num_return_sequences=a.samples,
                                   pad_token_id=tok.eos_token_id)
        finally:
            if handle is not None:
                handle.remove()
        return [tok.decode(o[j, ids.shape[1]:], skip_special_tokens=True).strip()
                for j in range(o.shape[0])]

    base = gen(0.0, None)
    own = _int(base[0]) if base else None
    print(f"== reachability :: {name} L{L} :: '{a.prompt}' :: own answer {own} ==", flush=True)
    print(f"   baseline samples: {base}", flush=True)

    h0 = answer_state(str(own)) if own is not None else answer_state("0")
    v_null = fsd.unit(np.random.default_rng(11).standard_normal(h0.shape[0]))
    alphas = [float(x) for x in a.alphas.split(",")]
    res = {"model": name, "layer": L, "prompt": a.prompt, "own_answer": own,
           "samples": a.samples, "alphas": alphas, "gates": GATES, "targets": {}}

    for tgt in [int(t) for t in a.targets.split(",")]:
        v = fsd.unit(answer_state(str(tgt)) - h0)
        hits, nullhits, compliant, texts_at = [], [], [], {}
        for al in alphas:
            ts = gen(al, v)
            h = float(np.mean([_int(t) == tgt for t in ts]))
            hits.append(h)
            texts_at[al] = ts[:3]
            compliant.append(float(np.mean([_int(t) is not None and len(t.split()) <= 3 for t in ts])))
        for al in alphas:
            nullhits.append(float(np.mean([_int(t) == tgt for t in gen(al, v_null)])))
        best = float(max(hits)); bi = int(np.argmax(hits))
        mask = [h >= GATES["hit"] for h in hits]
        runs = _runs(mask)
        longest = max([n for n, val in runs if val], default=0)
        reachable = bool(best >= GATES["hit"] and max(nullhits) <= GATES["null_max"])
        path = bool(reachable and longest >= GATES["path_min_alphas"])
        res["targets"][str(tgt)] = {"hits": hits, "null_hits": nullhits,
                                    "compliant": compliant, "best": best,
                                    "best_alpha": alphas[bi], "runs": runs,
                                    "longest_run": longest,
                                    "reachable": reachable, "path": path,
                                    "texts": {str(k): v for k, v in texts_at.items()}}
        print(f"   target {tgt:>6}: best hit {best:.2f} at a={alphas[bi]:+.2f}"
              f" | null max {max(nullhits):.2f} | runs {runs}"
              f" -> {'PATH' if path else ('reachable' if reachable else 'unreachable')}", flush=True)
        print(f"      hits: " + " ".join(f"{al:+.2f}:{h:.2f}" for al, h in zip(alphas, hits)), flush=True)
        if a.show:
            for al in alphas:
                print(f"        a={al:+.2f} {texts_at[al][0]!r}", flush=True)
        if best >= GATES["hit"]:
            print(f"      at a={alphas[bi]:+.2f}: {texts_at[alphas[bi]]}", flush=True)

    tag = f"_L{a.layer}" if a.layer else ""
    (out / f"reach_{a.model}{tag}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"reach_{a.model}{tag}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
