#!/usr/bin/env python3
"""Difficulty probe for vector/field families, toward L2 and L4. Versions 2 and 3.

WHY THIS EXISTS
L2's second half (a type-aware metric beats a scalar) is untestable on the current actuator because
selection saturates at lr 1e-6: there is no contract that costs real learning. L4 needs families with
per-cell power. Both want the same thing: *exact* integer kernels, expressible as one line of Python,
that the base model neither already solves nor cannot solve at all. The candidates are the primitives
a 2D field theory is written in, so the foundation and a later Maxwell-style test share machinery.

FAMILIES
    dot2     u . v                       a*c + b*d
    det2     determinant / z of u x v    a*d - b*c
    div2     div F                       a + d          F = (a*x+b*y, c*x+d*y)
    curl2z   z of curl F                 c - b          same field
    grad2d   gradient dotted with d      a*c + b*d      V = a*x + b*y
    ceil_ctrl  hours+minutes -> minutes  h*60 + m       (harness control, expect ~1.0)
    det3     determinant of a 3x3                       (floor control, expect low)

TWO CONTRACTS, because the project's central division of labour is testable here
    expr   the model writes one line of Python using only the given numbers; an exact evaluator runs
           it. This is the lane the project wants: the LLM formalises, it does not compute.
    int    the model writes the integer answer. Here it *is* the computer.
  `expr` and `int` are run on the *same items*. acc_int - acc_expr is the formalisation cost: what the
  expression requirement costs a model that could otherwise answer. That is the measurable form of
  "the LLM should be the part that knows what to compute, not the part that computes."

V1 IS INVALID AND IS NOT INTERPRETED
The first run (`--draw probe`, contract expr only) failed its own pre-registered P58 control:
`ceil_ctrl >= 0.95` was Mistral 0.60 / Qwen 0.883, and Mistral had 60/60 parse failures on div2,
grad2d and det3. Raw-completion capture showed why, and both causes were mine:
  - Mistral writes symbolic code (`u[0]*v[0]+u[1]*v[1]`, `divergence(F)`, `determinant(...)`), which
    the evaluator cannot run. The prompt did not forbid variables or function calls.
  - `grad2d` asked for "the directional derivative along (c,d)", which conventionally means along a
    *unit* vector. The kernel uses the unnormalised dot. The question was ambiguous, and Qwen tried
    to normalise. `det2` w2 likewise invited "a 2D cross product has no z-component".
V1's candidate accuracies are therefore not reported as results.

V2 PRE-REGISTERED IN SOURCE BEFORE THE RUN (thresholds identical to v1)

  draws   v1 used seeds 7000. V2 uses a FRESH draw, seeds 11000, never used by any run. `reserve`
          (9000) stays untouched for a later training arm. The v1 draw is retired.
  n       20 items per (family, wording), 3 wordings -> 60 per family per contract per model.
  harness expr = "{q}\\nWrite one line of Python using only the given numbers (no variable names, no
          function calls): print(" ; int = "{q}\\nReply with the integer answer only.\\nAnswer:".
  wording grad2d now asks for the gradient dotted with the vector (unambiguous, same kernel); det2 w2
          states the 3D embedding explicitly. No kernel changed.

  P55  Band. On Mistral-7B base, at least one of {dot2, det2, div2, curl2z} has acc_expr in
       0.10-0.90. Falsification: all >= 0.95 (ceiling) or all <= 0.05 (floor).
  P56  Ordering. dot2 > curl2z and dot2 > div2 under acc_expr on both models.
  P57  Surface. |grad2d - dot2| >= 0.10 under acc_expr on at least one model (identical kernel).
  P58  Controls. ceil_ctrl >= 0.95 under acc_expr and det3 <= 0.50 under acc_expr, on both models.
       If either fails the probe is INVALID and not interpreted. Unchanged from v1.
  P59  Formalisation cost. For every family with acc_int >= 0.50, acc_int - acc_expr <= 0.30.
       Falsification: any such family below 0.70 * acc_int -> the model can compute but cannot
       formalise, so that family is not usable in the exactness lane.
  Parsing: a family whose expr parse-failure rate exceeds 0.10 is not interpreted.

V2 RESULTS (draw v2, raw site) AND V3

  Qwen-7B VALID: P55 pass (banded det2 0.683, div2 0.150, curl2z 0.317), P56 pass, P58 pass,
  P57 FALSIFIED (grad2d 0.983 vs dot2 1.000; |diff| 0.017). The per-wording spread is the finding:
  the same exact kernel ranges from 0.05 to 1.00 by wording alone -- det2 [1.00, 1.00, 0.05],
  curl2z [0.25, 0.10, 0.60], div2 [0.40, 0.00, 0.05].
  Mistral-7B INVALID: ceil_ctrl expr 0.467; expr parse_rate 0.98 on div2, 0.67 on curl2z, 0.48 on
  det3, 0.35 on det2. At the raw site Mistral does not emit a bare expression for operator questions.

  P59 IS WITHDRAWN, for two reasons. Its guard (`acc_int >= 0.50`) excluded almost every family, so
  it passed vacuously; and its sign was wrong. Qwen writes the integer first and then explains, and
  the integer is often wrong: under v2's first-integer parser, dot2 was expr 1.000 against int 0.283
  while ceil_ctrl int was 0.933. The model formalises correctly and computes incorrectly, so the
  interesting quantity is the *computation penalty* acc_expr - acc_int, not a formalisation cost.
  Mistral inverts it (ceil_ctrl int 0.717 vs expr 0.467), which is a site effect rather than a
  capability ordering. v3 fixes the parser (strict) and so supersedes those int numbers.

V3 PRE-REGISTERED IN SOURCE BEFORE THE RUN
  - site: chat for both contracts, using the project's own fc.direct_user/fc.render seam for expr
    instead of a hand-rolled suffix. Same families, wordings, draw (v2), thresholds P55-P58.
  - int contract is strict: the whole completion must be the integer, so shown working counts as
    non-compliance rather than being silently scored on an operand. Compliance is reported.
    A SECOND, NON-GATING reading is also recorded (`acc_lead`): the first non-empty line, if it is a
    bare integer. Qwen writes the integer first and then explains, so the strict contract would
    otherwise discard the computation entirely. `acc_lead` is diagnostic only -- it is not used by
    any prediction, because its parser was chosen after inspecting the probe draw, so it is not a
    clean estimate. It exists so the reader can see the penalty the strict contract hides.
  - draw: v3 reuses the v2 draw (11000) on purpose. Site is the new factor, so pairing items across
    sites removes item difficulty from the comparison. The cost is that v3's accuracies are not
    independent of v2's and are not a fresh difficulty estimate; the reserve draw (9000) stays
    untouched.
  - P60 replaces P59:
    P60  Computation penalty. At least one family with acc_expr >= 0.90 and int compliance >= 0.90
         has acc_expr - acc_int >= 0.30.
         Falsification: no such family -> on this inventory the model computes as well as it
         formalises, and the exact kernel buys nothing here.
  Site hypothesis: Mistral's raw-site failure is a site effect. Falsifier: P58 still fails at the
  chat site -> the code contract is unreachable for Mistral at both sites tested, and the inventory
  is Qwen-only.

Lanes: selection is acceptance; the kernels are exact. No certificate.

    # v2, raw site
    python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw v2 --contracts expr,int
    python llm/tools/frame_vector_family_probe.py --model qwen25-7b-instruct --draw v2 --contracts expr,int
    # v3, chat site
    python llm/tools/frame_vector_family_probe.py --model mistral-7b-v02 --draw v2 \
        --contracts expr,int --site chat --run-tag vec-v3
    python llm/tools/frame_vector_family_probe.py --model qwen25-7b-instruct --draw v2 \
        --contracts expr,int --site chat --run-tag vec-v3
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402
import frame_chat as fc  # noqa: E402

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
        "The 2x2 matrix has rows ({a}, {b}) and ({c}, {d}). What is its determinant?",
        "What is the determinant of [[{a}, {b}], [{c}, {d}]]?",
        "For u = ({a}, {b}, 0) and v = ({c}, {d}, 0), what is the z-component of u cross v?"]),
    "div2": (_div2, [
        "A field is F(x, y) = ({a}*x + {b}*y, {c}*x + {d}*y). What is its divergence?",
        "Find div F for F(x, y) = ({a}*x + {b}*y, {c}*x + {d}*y).",
        "The vector field F = ({a}x+{b}y, {c}x+{d}y). What is dF_x/dx + dF_y/dy?"]),
    "curl2z": (_curl2z, [
        "A field is F(x, y) = ({a}*x + {b}*y, {c}*x + {d}*y). What is the z-component of its curl?",
        "Find the curl z-component for F(x, y) = ({a}*x + {b}*y, {c}*x + {d}*y).",
        "The vector field F = ({a}x+{b}y, {c}x+{d}y). What is dF_y/dx - dF_x/dy?"]),
    "grad2d": (_grad2d, [
        "The potential is V(x, y) = {a}*x + {b}*y. What is the dot product of grad V with ({c}, {d})?",
        "For V(x, y) = {a}x + {b}y, what is (grad V) dot ({c}, {d})?",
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
DRAWS = {"probe": 7000, "v2": 11000, "reserve": 9000}
BAND = (0.10, 0.90)

EXPR_SUFFIX = ("\nWrite one line of Python using only the given numbers "
               "(no variable names, no function calls): print(")
INT_SUFFIX = "\nReply with the integer answer only.\nAnswer:"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--draw", choices=list(DRAWS), default="v2")
    ap.add_argument("--contracts", default="expr,int")
    ap.add_argument("--n-per-wording", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--site", choices=["raw", "chat"], default="raw",
                    help="raw continuation, or the tokenizer's chat template. For chat, the expr "
                         "contract uses the project's own fc.direct_user/fc.render seam")
    ap.add_argument("--out", default=str(REPO / "target" / "vector-probe"))
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--dump-raw", type=int, default=0,
                    help="store this many raw completions per (family, contract); diagnostic only")
    ap.add_argument("--dry-run", action="store_true",
                    help="stub the model (no torch, no GPU) to exercise the full report path")
    a = ap.parse_args()

    contracts = [c.strip() for c in a.contracts.split(",") if c.strip()]
    bad = [c for c in contracts if c not in ("expr", "int")]
    if bad or not contracts:
        ap.error(f"--contracts: choose from expr,int (got {bad or 'nothing'})")
    if "expr" not in contracts:
        ap.error("the gate is defined on the expr contract; include expr in --contracts")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    # Seeds depend on the draw only, so both models see identical items and cross-model differences
    # are paired rather than confounded.
    base_seed = DRAWS[a.draw]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def build_prompt(q, contract):
        # Prompt construction is shared by both modes so that --dry-run exercises the real path,
        # including the chat template. A prior defect in this tool was only reachable after the
        # model had loaded, which is the expensive place to find out.
        if a.site == "chat":
            if not getattr(tok, "chat_template", None):
                raise SystemExit(f"{name} has no chat template; use --site raw")
            user = (fc.direct_user(q) if contract == "expr"
                    else q + "\nReply with the integer answer only, with no working.")
            return fc.render(tok, user, True)
        return q + (EXPR_SUFFIX if contract == "expr" else INT_SUFFIX)

    if a.dry_run:
        def predict(q, contract):
            # Build (and detokenise) the real prompt, then stop. Catches argument errors, a missing
            # chat template, and malformed suffix text without touching the GPU.
            tok(build_prompt(q, contract), return_tensors="pt").input_ids
            return 7, "7) stub"
    else:
        import torch
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

        def predict(q, contract):
            ids = tok(build_prompt(q, contract), return_tensors="pt").input_ids.to(a.device)
            with torch.no_grad():
                o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                                   pad_token_id=tok.eos_token_id)
            return grade(tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True), contract)

    def lead(txt):
        # secondary, non-gating: what the completion leads with, if that is a bare integer
        for line in txt.strip().splitlines():
            t = line.strip().rstrip(".")
            if not t:
                continue
            return int(t) if re.fullmatch(r"-?\d+", t) else None
        return None

    def grade(txt, contract):
        if contract == "int":
            # strict: the whole completion is the integer, so a model that shows working is
            # non-compliant rather than silently scored on an intermediate operand (v2's bug:
            # Qwen dot2 expr 1.000 vs int 0.283 came from grabbing the first integer).
            m = re.fullmatch(r"(-?\d+)\s*\.?", txt.strip())
            return (int(m.group(1)) if m else None), txt
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(txt))))), txt
        except Exception:
            return None, txt

    print(f"== vector family probe v2 :: {name} :: draw {a.draw} :: contracts {contracts} ==",
          flush=True)
    table = {}
    prints = {}
    for fam, (fn, wordings) in FAMILIES.items():
        rec = {"wordings": []}
        for wi, w in enumerate(wordings):
            r = random.Random(base_seed + 31 * list(FAMILIES).index(fam) + wi)
            items = []
            for _ in range(a.n_per_wording):
                q, e = fn(r, w)
                items.append((q, int(fcr.safe_eval(e))))
            row = {"wording": wi, "n": len(items), "prompt": w}
            for contract in contracts:
                got = [predict(q, contract) for q, _ in items]
                ok = sum(1 for (g, _), (_, v) in zip(got, items) if g == v)
                pf = sum(1 for (g, _) in got if g is None)
                cell = {"n": len(items), "ok": ok, "acc": ok / len(items), "parse_fail": pf}
                if contract == "int":
                    lead_ok = sum(1 for (_, txt), (_, v) in zip(got, items) if lead(txt) == v)
                    cell["lead_ok"] = lead_ok
                    cell["acc_lead"] = lead_ok / len(items)
                row[contract] = cell
                if a.dump_raw:
                    prints.setdefault((fam, contract), []).extend(
                        [txt for _, txt in got][:a.dump_raw])
            rec["wordings"].append(row)
            cells = "  ".join(f"{c} {row[c]['ok']:>2}/{row[c]['n']}" for c in contracts)
            print(f"   {fam:>9s} w{wi}: {cells}", flush=True)
        for contract in contracts:
            n = sum(x["n"] for x in rec["wordings"])
            ok = sum(x[contract]["ok"] for x in rec["wordings"])
            pf = sum(x[contract]["parse_fail"] for x in rec["wordings"])
            rec[contract] = {"n": n, "ok": ok, "acc": ok / n, "parse_fail": pf,
                             "parse_rate": pf / n}
            if contract == "int":
                rec[contract]["acc_lead"] = (sum(x[contract]["lead_ok"]
                                                 for x in rec["wordings"]) / n)
        table[fam] = rec

    if a.dump_raw:
        print("\n== raw completions (diagnostic) ==", flush=True)
        for (fam, contract), samples in prints.items():
            for t in samples[:6]:
                print(f"   {fam:>9s}/{contract}: {t.replace(chr(10), '/n')[:180]}", flush=True)

    acc = {c: {f: table[f][c]["acc"] for f in FAMILIES} for c in contracts}
    pfr = {c: {f: table[f][c]["parse_rate"] for f in FAMILIES} for c in contracts}
    trust = [f for f in FAMILIES if pfr["expr"][f] <= 0.10]

    checks = {}
    banded = [f for f in CANDIDATES if f in trust and BAND[0] <= acc["expr"][f] <= BAND[1]]
    checks[f"P55 some candidate acc_expr in band {BAND[0]:.2f}-{BAND[1]:.2f}"] = len(banded) > 0
    checks["P56 dot2 > curl2z and dot2 > div2 (expr)"] = (
        acc["expr"]["dot2"] > acc["expr"]["curl2z"] and acc["expr"]["dot2"] > acc["expr"]["div2"])
    checks["P57 |grad2d - dot2| >= 0.10 (expr)"] = (
        abs(acc["expr"]["grad2d"] - acc["expr"]["dot2"]) >= 0.10)
    checks["P58 ceil_ctrl >= 0.95 (expr)"] = acc["expr"]["ceil_ctrl"] >= 0.95
    checks["P58 det3 <= 0.50 (expr)"] = acc["expr"]["det3"] <= 0.50
    checks["parsing: expr parse_rate <= 0.10 for all families"] = len(trust) == len(FAMILIES)
    p60 = {"evaluable": False, "eligible": [], "penalty": {}}
    if "int" in contracts:
        compliance = {f: 1.0 - table[f]["int"]["parse_rate"] for f in FAMILIES}
        penalty = {f: acc["expr"][f] - acc["int"][f] for f in FAMILIES}
        eligible = [f for f in FAMILIES
                    if acc["expr"][f] >= 0.90 and compliance[f] >= 0.90]
        p60 = {"evaluable": bool(eligible), "eligible": eligible,
               "penalty": penalty, "compliance": compliance}
        if eligible:
            checks["P60 some family has acc_expr - acc_int >= 0.30"] = (
                max(penalty[f] for f in eligible) >= 0.30)

    print("\n== per-family ==", flush=True)
    head = "   " + "".join(f"{c:>16s}" for c in contracts)
    print(head, flush=True)
    for f in FAMILIES:
        cells = "".join(f"{acc[c][f]:>11.3f}      " for c in contracts)
        print(f"   {f:>9s}{cells}"
              f"  {'TRUST' if f in trust else 'UNTRUSTED'}", flush=True)

    if "int" in contracts:
        print("\n== diagnostic (not gated): int reading by first line ==", flush=True)
        for f in FAMILIES:
            c = table[f]["int"]
            print(f"   {f:>9s}: strict {c['acc']:.3f}  lead {c['acc_lead']:.3f}"
                  f"  penalty(strict) {acc['expr'][f] - c['acc']:+.2f}"
                  f"  penalty(lead) {acc['expr'][f] - c['acc_lead']:+.2f}", flush=True)

    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)
    if "int" in contracts:
        if p60["evaluable"]:
            print(f"   P60 eligible (acc_expr >= 0.90, int compliance >= 0.90): {p60['eligible']}",
                  flush=True)
            print("   computation penalty acc_expr - acc_int: "
                  + " ".join(f"{f}:{p60['penalty'][f]:+.2f}" for f in p60["eligible"]), flush=True)
        else:
            print("   P60 NOT EVALUATED: no family reaches acc_expr >= 0.90 with int compliance"
                  " >= 0.90, so the penalty cannot be measured", flush=True)

    valid = checks["P58 ceil_ctrl >= 0.95 (expr)"] and checks["P58 det3 <= 0.50 (expr)"]
    print(f"\n   probe {'VALID' if valid else 'INVALID'} (P58 controls)", flush=True)
    print(f"   banded candidates: {banded}", flush=True)

    res = {"model": name, "draw": a.draw, "seed_base": base_seed, "dry_run": a.dry_run,
           "site": a.site, "p60": p60,
           "contracts": contracts, "n_per_wording": a.n_per_wording,
           "families": table, "acc": acc, "parse_rate": pfr, "trusted": trust,
           "banded": banded, "checks": checks, "valid": valid}
    stem = (f"vecprobe2_{a.model}_{a.draw}_{a.site}{'_dry' if a.dry_run else ''}"
            + (f"_{a.run_tag}" if a.run_tag else ""))
    path = out / f"{stem}.json"
    path.write_text(json.dumps(res, indent=2))
    print("\nwrote", path, flush=True)
    return 0 if valid and all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
