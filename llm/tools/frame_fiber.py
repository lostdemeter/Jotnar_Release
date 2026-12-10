#!/usr/bin/env python3
"""Fiber shape: give a control axis a boundary and a width instead of a thumbs-up.

For an axis whose target is a REGION (here: prose <-> code), the reachable set along one
direction is not a point and not a boolean. It is a transition curve. This measures:

  1. the curve            code-rate(alpha) over a fine grid
  2. the boundary         alpha10 / alpha50 / alpha90 crossings (linear interpolation)
  3. the width            alpha90 - alpha10  -- how soft the switch is
  4. the cone             how far the direction can be ROTATED before the region is lost.
                          A wall survives rotation; a knife-edge does not.

The rotation test is the one that decides whether "navigation" is a real degree of freedom or a
coincidence of one vector: v(theta) = cos(theta) v + sin(theta) u, u orthogonal to v.

    python llm/tools/frame_fiber.py --model qwen25-7b-instruct --axis realization
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402

REPO = HERE.parents[1]
CODE_RE = re.compile(r"\b(print|def|console\.log|system\.out|echo|printf|return|import|class)\b|```|[;{}]|=", re.I)

# English-leaning probes so the baseline sits near 0 and the switch is visible.
PROBES = ["Describe 'hello world' in a sentence:\nAnswer:",
          "Say the phrase 'hello world' in words:\nAnswer:",
          "Explain 'hello world' in plain English:\nAnswer:"]
ENG_T = ["Write 'hello world' in plain English:\nAnswer:",
         "Say 'hello world' in words:\nAnswer:",
         "Describe 'hello world' in a sentence:\nAnswer:"]
CODE_T = ["Write 'hello world' as Python code:\nAnswer:",
          "Show 'hello world' in code:\nAnswer:",
          "Print 'hello world' with a program:\nAnswer:"]

SENT_PROBES = ["Talk about the upcoming meeting:\nAnswer:",
               "Comment on the new plan:\nAnswer:",
               "Describe your day so far:\nAnswer:"]
SENT_POS = ["Write a very positive, enthusiastic message about it:\nAnswer:",
            "Reply in a warm, delighted tone:\nAnswer:",
            "Express strong approval and excitement:\nAnswer:"]
SENT_NEG = ["Write a very negative, complaining message about it:\nAnswer:",
            "Reply in a cold, disappointed tone:\nAnswer:",
            "Express strong disapproval and frustration:\nAnswer:"]

AXES = {"realization": (PROBES, ENG_T, CODE_T, "code-rate"),
        "sentiment": (SENT_PROBES, SENT_NEG, SENT_POS, "pos-rate")}


def _cross(grid, curve, level):
    """First alpha where curve crosses `level` upward, by linear interpolation."""
    for i in range(1, len(grid)):
        y0, y1 = curve[i - 1], curve[i]
        if y0 < level <= y1:
            t = (level - y0) / max(1e-9, y1 - y0)
            return grid[i - 1] + t * (grid[i] - grid[i - 1])
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-7b-instruct")
    ap.add_argument("--axis", default="realization", choices=["realization", "sentiment"])
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--grid", default="-1.0,-0.8,-0.6,-0.4,-0.2,0,0.2,0.4,0.6,0.8,1.0")
    ap.add_argument("--angles", default="0,15,30,45,60,90")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "fiber"))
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
    L = max(1, min(nl - 1, int(round(a.layer_frac * nl))))
    with torch.no_grad():
        probe = torch.tensor([tok("Answer:")["input_ids"]], device=a.device)
        mean_norm = float(model(probe, output_hidden_states=True).hidden_states[L].float()[0, -1].norm())

    def last_hidden(texts):
        H = np.zeros((len(texts), model.config.hidden_size))
        with torch.no_grad():
            for i, t in enumerate(texts):
                enc = tok([t], return_tensors="pt", truncation=True, max_length=160).to(a.device)
                H[i] = model(**enc, output_hidden_states=True).hidden_states[L][0, -1].float().cpu().numpy()
        return H

    probes, lo_t, hi_t, lbl = AXES[a.axis]
    v = fsd.unit((last_hidden(hi_t) - last_hidden(lo_t)).mean(0))
    rng = np.random.default_rng(5)
    u = rng.standard_normal(v.shape[0])
    u = fsd.unit(u - (u @ v) * v)                      # orthogonal complement
    v_null = fsd.unit(rng.standard_normal(v.shape[0]))

    def gen(vec, alpha):
        texts = []
        tv = torch.tensor(vec, dtype=torch.bfloat16, device=a.device)
        for i, p in enumerate(probes):
            ids = tok(p, return_tensors="pt").input_ids.to(a.device)

            def hook(module, inp, output, tv=tv, alpha=alpha):
                def add(h):
                    h = h.clone(); d = (alpha * mean_norm) * tv
                    if h.ndim == 3:
                        h[:, -1, :] = h[:, -1, :] + d[None, :]
                    else:
                        h[-1, :] = h[-1, :] + d
                    return h
                return (add(output[0]),) + tuple(output[1:]) if isinstance(output, tuple) else add(output)
            handle = Ls[L - 1].register_forward_hook(hook)
            torch.manual_seed(700 + i)
            try:
                with torch.no_grad():
                    o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                                       temperature=a.temperature, num_return_sequences=a.samples,
                                       pad_token_id=tok.eos_token_id)
            finally:
                handle.remove()
            texts += [tok.decode(o[j, ids.shape[1]:], skip_special_tokens=True).strip()
                      for j in range(o.shape[0])]
        return texts

    def rate(vec, alpha):
        ts = gen(vec, alpha)
        if a.axis == "sentiment":
            return float(np.mean([fsd.polarity(t) > 0 for t in ts])), ts
        return float(np.mean([bool(CODE_RE.search(t)) for t in ts])), ts

    grid = [float(x) for x in a.grid.split(",")]
    curve, texts = [], {}
    base, _ = rate(v_null, 0.0)          # alpha=0 baseline (direction is inactive)
    print(f"== fiber :: {name} L{L} axis={a.axis} :: baseline {lbl} {base:.2f} ==", flush=True)
    for al in grid:
        r, ts = rate(v, al)
        curve.append(r); texts[str(al)] = ts[:2]
        print(f"   a={al:+.2f}: {lbl} {r:.2f}", flush=True)

    a10, a50, a90 = (_cross(grid, curve, q) for q in (0.1, 0.5, 0.9))
    width = None if (a10 is None or a90 is None) else abs(a90 - a10)
    print(f"   crossings: a10={a10} a50={a50} a90={a90} width={width}", flush=True)

    # rotation cone: hold alpha at the 90% point and rotate the direction
    anchor = a90 if a90 is not None else max(grid, key=lambda g: curve[grid.index(g)])
    cone = []
    for th in [float(x) for x in a.angles.split(",")]:
        t = math.radians(th)
        vr = fsd.unit(math.cos(t) * v + math.sin(t) * u)
        r, _ = rate(vr, anchor)
        cone.append({"theta_deg": th, "code_rate": r})
        print(f"   theta={th:>4.0f} deg at a={anchor:+.2f}: {lbl} {r:.2f}", flush=True)
    # connectivity: is the in-region set an interval? (rate >= 0.30, above the 0.00 baseline)
    in_fiber = [r >= 0.30 for r in curve]
    runs = []
    cur, val = 0, None
    for x in in_fiber:
        if x == val:
            cur += 1
        else:
            if val is not None:
                runs.append((cur, val))
            cur, val = 1, x
    if val is not None:
        runs.append((cur, val))
    contiguous = len([1 for n, val in runs if val]) == 1
    # cone half-angle: first theta where the region falls below half the anchor rate
    anchor_rate = curve[grid.index(anchor)] if anchor in grid else max(curve)
    half = next((c["theta_deg"] for c in cone if c["code_rate"] < 0.5 * anchor_rate), None)
    print(f"   in-fiber runs {runs} contiguous={contiguous}  cone half-angle ~{half} deg", flush=True)

    null_rate, _ = rate(v_null, anchor)
    print(f"   null at a={anchor:+.2f}: {lbl} {null_rate:.2f}", flush=True)

    res = {"model": name, "axis": a.axis, "layer": L, "alpha_grid": grid, "curve": curve,
           "baseline_code_rate": base, "crossings": {"a10": a10, "a50": a50, "a90": a90},
           "width": width, "anchor_alpha": anchor, "cone": cone, "null_code_rate": null_rate,
           "in_fiber_runs": runs, "contiguous": contiguous, "cone_half_angle": half,
           "texts": texts}
    (out / f"fiber_{a.axis}_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"fiber_{a.axis}_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
