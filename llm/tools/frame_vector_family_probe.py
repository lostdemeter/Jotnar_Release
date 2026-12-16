#!/usr/bin/env python3
"""Difficulty probe for vector/field families, toward L2 and L4.

L2's second half (a type-aware metric beats a scalar) is untestable on the current actuator because
selection saturates at lr 1e-6: there is no contract that costs real learning, so there is no
task-progress tradeoff to measure. L4 needs families with per-cell power. Both want the same thing: a
set of *exact* integer kernels, expressible in one line of Python, that the base model does not
already solve and cannot be pushed to the floor either.

The candidates are the primitives a 2D field theory is written in, so the foundation and a later
Maxwell-style test share machinery instead of being two piles:

    dot2     u . v                       a*c + b*d
    det2     z-component of u x v        a*d - b*c
    div2     div F at the origin         a + d          F = (a*x+b*y, c*x+d*y)
    curl2z   z-component of curl F       c - b          same field
    grad2d   directional derivative      a*c + b*d      f = a*x + b*y, direction (c, d)

`grad2d` deliberately has the **same kernel and the same expression as `dot2`**; it differs only in
surface (a physics word problem instead of a vector statement). Its value is a surface-sensitivity
control at fixed kernel: if the physics dressing is free, the two accuracies coincide.

Two bracketing controls validate the harness rather than the candidates:

    ceil_ctrl   hours+minutes -> minutes     h*60 + m     (expect ~1.0; validates multi-step + code)
    det3         determinant of a 3x3                     (expect low; validates that a hard family can
                                                           reach the floor without a parse failure)

PRE-REGISTERED IN SOURCE BEFORE THE RUN.

  draws   `--draw probe` uses seeds 7000+, `--draw reserve` uses 9000+. Seeds depend on the draw only,
          so both models see the identical items within a draw and cross-model differences are
          paired. The reserve draw is NOT inspected in this probe and must not be looked at before a
          training arm is pre-registered. The probe draw is for *selection only*; it is not a
          held-out estimate of anything.
  n       20 items per (family, wording); 3 wordings per family -> 60 per family per model.
  grading the battery's own path: `sm.make_prompt` (one line of Python), `fcr.parse_expr`,
          `fcr.safe_eval`, integer equality. A parse failure is counted separately from a wrong value.

  P55  Band. On Mistral-7B base, at least one of {dot2, det2, div2, curl2z} lands in 0.10-0.90.
       Falsification: all >= 0.95 (ceiling) or all <= 0.05 (floor) -> no usable contract in this set;
       the inventory fails and the probe is reported as a failure, not reinterpreted.
  P56  Ordering. dot2 > curl2z and dot2 > div2 on both models (contraction is more familiar than a
       differential operator).
       Falsification: curl2z >= dot2 or div2 >= dot2 on either model.
  P57  Surface. |grad2d - dot2| >= 0.10 on at least one model, despite an identical kernel and
       expression. Falsification: < 0.10 on both -> the surface does not matter at this scale, which
       is itself a result about where the capability lives.
  P58  Controls. ceil_ctrl >= 0.95 and det3 <= 0.50 on both models. If either fails the harness or
       the prompt is mis-specified and the probe is reported INVALID rather than interpreted.

  Parsing: if parse-failure rate exceeds 0.10 for any family, that family's accuracy is not
  interpreted (an unparseable output is not evidence about the kernel).

Lanes: selection is acceptance; the kernels are exact. No certificate.

    python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw probe --run-tag vec-probe
    python llm/tools/frame_vector_family_probe.py --model qwen25-7b-instruct --draw probe --run-tag vec-probe
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402
import frame_shape_mixture as sm  # noqa: E402

REPO = HERE.parents[1]


def _uv(r):
    return r.randint(1, 9), r.randint(1, 9), r.randint(1, 9), r.randint(1, 9)


def _dot2(r, w):
    a, b, c, d = _uv(r)
    return w.format(a=a, b=b, c=c, d=d), f"{a}*{c}+{b}*{d}"


def _det2(r, w):
    a, b, c, d = _uv(r)
    return w.format(a=a, b=b, c=c, d=d), f"{a}*{d}-{b}*{c}"


def _field(r):
    return tuple(r.randint(1, 9) for _ in range(4))


def _div2(r, w):
    a, b, c, d = _field(r)
    return w.format(a=a, b=b, c=c, d=d), f"{a}+{d}"


def _curl2z(r, w):
    a, b, c, d = _field(r)
    return w.format(a=a, b=b, c=c, d=d), f"{c}-{b}"


def _grad2d(r, w):
    a, b, c, d = _uv(r)
    return w.format(a=a, b=b, c=c, d=d), f"{a}*{c}+{b}*{d}"


def _ceil_ctrl(r, w):
    h, m = r.randint(1, 9), r.choice([0, 15, 30, 45])
    return w.format(h=h, m=m), f"{h}*60+{m}"


def _det3(r, w):
    e = [r.randint(1, 9) for _ in range(9)]
    (a, b, c), (d, f, g), (h, i, j) = e[0:3], e[3:6], e[6:9]
    return (w.format(a=a, b=b, c=c, d=d, f=f, g=g, h=h, i=i, j=j),
            f"{a}*({f}*{j}-{g}*{i})-{b}*({d}*{j}-{g}*{h})+{c}*({d}*{i}-{f}*{h})")


FAMILIES = {
    "dot2": (_dot2, [
        "Vectors u = ({a}, {b}) and v = ({c}, {d}). What is u dot v?",
        "What is the dot product of ({a}, {b}) and ({c}, {d})?",
        "Compute the inner product of the 2-vectors ({a}, {b}) and ({c}, {d})."]),
    "det2": (_det2, [
        "Vectors u = ({a}, {b}) and v = ({c}, {d}). What is the z-component of u cross v?",
        "What is the 2D cross product u x v for u = ({a}, {b}) and v = ({c}, {d})?",
        "Compute u_x*v_y - u_y*v_x for u = ({a}, {b}) and v = ({c}, {d})."]),
    "div2": (_div2, [
        "A field is F(x, y) = ({a}*x + {b}*y, {c}*x + {d}*y). What is its divergence?",
        "Find div F for F(x, y) = ({a}*x + {b}*y, {c}*x + {d}*y).",
        "The vector field F = ({a}x+{b}y, {c}x+{d}y). What is the sum of the diagonal derivatives?"]),
    "curl2z": (_curl2z, [
        "A field is F(x, y) = ({a}*x + {b}*y, {c}*x + {d}*y). What is the z-component of its curl?",
        "Find the curl z-component for F(x, y) = ({a}*x + {b}*y, {c}*x + {d}*y).",
        "The vector field F = ({a}x+{b}y, {c}x+{d}y). What is dF_y/dx - dF_x/dy?"]),
    "grad2d": (_grad2d, [
        "A potential is V(x, y) = {a}*x + {b}*y. What is the directional derivative of V along ({c}, {d})?",
        "The field E = -grad V with V = {a}x + {b}y. What is E dot ({c}, {d})?",
        "A linear potential {a}x + {b}y has gradient g. What is g dot ({c}, {d})?"]),
    "ceil_ctrl": (_ceil_ctrl, [
        "A film runs {h} hours and {m} minutes. How many minutes is that?",
        "A journey takes {h} hours and {m} minutes. How many minutes in total?",
        "A meeting lasts {h} hours and {m} minutes. What is the duration in minutes?"]),
    "det3": (_det3, [
        "What is the determinant of [[{a}, {b}, {c}], [{d}, {f}, {g}], [{h}, {i}, {j}]]?",
        "Compute the determinant of the 3x3 matrix with rows ({a}, {b}, {c}), ({d}, {f}, {g}), ({h}, {i}, {j}).",
        "Find det A for A = [[{a}, {b}, {c}], [{d}, {f}, {g}], [{h}, {i}, {j}]]."]),
}
CANDIDATES = ["dot2", "det2", "div2", "curl2z", "grad2d"]
CONTROLS = ["ceil_ctrl", "det3"]
BAND = (0.10, 0.90)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--draw", choices=["probe", "reserve"], default="probe")
    ap.add_argument("--n-per-wording", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "vector-probe"))
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--dump-raw", type=int, default=0,
                    help="store this many raw completions per family (diagnostic; does not affect"
                         " grading or any prediction)")
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    # Seeds depend on the draw only, not the model, so both models see the identical items within a
    # draw and cross-model differences are paired rather than confounded by different item sets.
    base_seed = 7000 if a.draw == "probe" else 9000

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

    def predict(q):
        ids = tok(sm.make_prompt(q), return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True)
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(txt))))), txt
        except Exception:
            return None, txt

    print(f"== vector family probe :: {name} :: draw {a.draw} :: seed base {base_seed} ==", flush=True)
    table = {}
    prints = {}
    for fam, (fn, wordings) in FAMILIES.items():
        rows = []
        for wi, w in enumerate(wordings):
            r = random.Random(base_seed + 31 * list(FAMILIES).index(fam) + wi)
            items = []
            for _ in range(a.n_per_wording):
                q, e = fn(r, w)
                items.append((q, int(fcr.safe_eval(e))))
            got = [predict(q) for q, _ in items]
            ok = sum(1 for (g, _), (_, v) in zip(got, items) if g == v)
            parse_fail = sum(1 for (g, _) in got if g is None)
            raw = [txt for _, txt in got][:a.dump_raw]
            if raw:
                prints[fam] = prints.get(fam, []) + raw
            rows.append({"wording": wi, "n": len(items), "ok": ok,
                         "acc": ok / len(items), "parse_fail": parse_fail, "prompt": w,
                         "raw": raw})
            print(f"   {fam:>9s} w{wi}: {ok}/{len(items)} = {ok/len(items):.2f}"
                  f"  parse_fail {parse_fail}", flush=True)
        n = sum(r["n"] for r in rows)
        ok = sum(r["ok"] for r in rows)
        pf = sum(r["parse_fail"] for r in rows)
        table[fam] = {"rows": rows, "n": n, "ok": ok, "acc": ok / n,
                      "parse_fail": pf, "parse_rate": pf / n}

    if a.dump_raw:
        print("\n== raw completions (diagnostic) ==", flush=True)
        for fam, samples in prints.items():
            for t in samples[:2]:
                one = t.replace("\n", "\\n")
                print(f"   {fam:>9s}: {one[:180]}", flush=True)

    acc = {f: table[f]["acc"] for f in FAMILIES}
    pfr = {f: table[f]["parse_rate"] for f in FAMILIES}
    trust = [f for f in FAMILIES if pfr[f] <= 0.10]

    checks = {}
    banded = [f for f in CANDIDATES if f in trust and BAND[0] <= acc[f] <= BAND[1]]
    checks[f"P55 some candidate in band {BAND[0]:.2f}-{BAND[1]:.2f}"] = len(banded) > 0
    checks["P56 dot2 > curl2z and dot2 > div2"] = (
        acc["dot2"] > acc["curl2z"] and acc["dot2"] > acc["div2"])
    checks["P57 |grad2d - dot2| >= 0.10"] = abs(acc["grad2d"] - acc["dot2"]) >= 0.10
    checks["P58 ceil_ctrl >= 0.95"] = acc["ceil_ctrl"] >= 0.95
    checks["P58 det3 <= 0.50"] = acc["det3"] <= 0.50
    checks["parsing: all families parse_rate <= 0.10"] = len(trust) == len(FAMILIES)

    print("\n== per-family (aggregate; per-wording rows above) ==", flush=True)
    for f in FAMILIES:
        print(f"   {f:>9s}: acc {acc[f]:.3f}  parse_fail {table[f]['parse_fail']}/{table[f]['n']}"
              f"  {'TRUST' if f in trust else 'UNTRUSTED'}", flush=True)

    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    valid = checks["P58 ceil_ctrl >= 0.95"] and checks["P58 det3 <= 0.50"]
    print(f"\n   probe {'VALID' if valid else 'INVALID'} (P58 controls)", flush=True)
    print(f"   banded candidates: {banded}", flush=True)
    if not valid:
        print("   -> controls failed; the harness or prompt is mis-specified and the probe is not"
              " interpreted.", flush=True)

    res = {"model": name, "draw": a.draw, "seed_base": base_seed,
           "n_per_wording": a.n_per_wording, "families": table,
           "acc": acc, "parse_rate": pfr, "trusted": trust,
           "banded": banded, "checks": checks, "valid": valid}
    stem = f"vecprobe_{a.model}_{a.draw}" + (f"_{a.run_tag}" if a.run_tag else "")
    path = out / f"{stem}.json"
    path.write_text(json.dumps(res, indent=2))
    print("\nwrote", path, flush=True)
    return 0 if valid and all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
