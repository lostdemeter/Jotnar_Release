#!/usr/bin/env python3
"""Does the address have a *transient* readout in time, hidden by generation averaging?

`frame_navigation.py` averaged attention over every generation step and found a per-token
used-minus-distractor gap of only 0.003. `frame_navigation_heads.py` found one head with a large
*ratio* but a small absolute gap. Both averaged over TIME. This resolves the time axis.

Instead of free generation, teacher-force the reference expression (which copies the operands) and
measure, at the exact position where each digit is written, the attention from that position back
to the input operand vs the planted distractor. If a copy/induction circuit addresses the source,
it should spike precisely at the copying step even when the whole-generation average is flat.

  copy positions = expression tokens whose decoded text is a digit
  per-token fraction = attention to the used-number input positions, normalised over input, per head
  all-E gap   = mean over every expression position of (used - distractor)
  copy gap    = mean over digit-writing positions of (used - distractor)
  peak gap    = max over digit-writing positions of (used - distractor)

Pre-registered (written before the run):

    copy gap  >= 0.05                    (attention IS selective at the copy step)
    peak gap  >= 0.10                    (a transient spike exists)
    copy gap  >= 3 * all-E gap           (the effect is time-localised, not a level shift)
    falsification: if copy gap < 0.02 and peak gap < 0.05, the null holds in time too

Lanes: acceptance / measurement. Teacher forcing measures the copy circuit, not the model's own
free-generation choice; that is stated and not overclaimed. No certificate.

    python llm/tools/frame_navigation_step.py --model qwen25-1.5b-instruct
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
import frame_navigation as fn  # noqa: E402

REPO = HERE.parents[1]
PRED = {"copy_gap_min": 0.05, "peak_gap_min": 0.10, "localise_ratio": 3.0}
SHAPES = fn.SHAPES


def spans(text: str, needle: str):
    return [(m.start(), m.end())
            for m in re.finditer(rf"(?<!\d){re.escape(needle)}(?!\d)", text)]


def tokens_overlapping(offs, lo, hi):
    out = []
    for i, (a, b) in enumerate(offs):
        if a == b:                     # special
            continue
        if a < hi and b > lo:
            out.append(i)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-per-shape", type=int, default=4)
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

    rng = random.Random(3)
    items = []
    for shape in SHAPES:
        for _ in range(a.n_per_shape):
            q, e, used, dist = fn.make_item(shape, rng)
            v = fcr.safe_eval(e)
            if v == int(v):
                items.append({"shape": shape, "q": q, "expr": e, "ans": int(v),
                              "used": used, "dist": dist})

    def teacher_forced(prompt, expr):
        text = prompt + expr + ")"
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        nP = next((i for i, (s, _) in enumerate(offs) if s >= len(prompt)), len(offs))
        return text, ids, offs, nP

    rows = []
    print(f"== navigation step :: {name} :: {len(items)} items :: {nl} layers ==", flush=True)
    for k, it in enumerate(items):
        prompt = sm.make_prompt(it["q"])
        text, ids, offs, nP = teacher_forced(prompt, it["expr"])
        # used / distractor input-token positions (inside the prompt)
        U, D = [], []
        for n in it["used"]:
            for lo, hi in spans(prompt, n):
                U += tokens_overlapping(offs, lo, hi)
        for n in it["dist"]:
            for lo, hi in spans(prompt, n):
                D += tokens_overlapping(offs, lo, hi)
        U, D = sorted(set(U)), sorted(set(D))
        # copy positions: expression tokens that write a digit
        copy_pos = []
        for i in range(nP, len(ids)):
            piece = tok.decode([ids[i]]).strip()
            if piece and re.search(r"\d", piece) and re.fullmatch(r"[\d.]+", piece):
                copy_pos.append(i)
        if not U or not D or not copy_pos:
            continue
        with torch.no_grad():
            o = model(input_ids=torch.tensor([ids], device=a.device), output_attentions=True)
        # [nl, heads, q, nP] -> mean over heads, per query position, normalised over input
        att = torch.stack([o.attentions[l][0, :, :, :nP].mean(0) for l in range(nl)])  # [nl, q, nP]
        att = att / att.sum(-1, keepdim=True).clamp_min(1e-9)
        att = att.float().cpu().numpy()                                                # [nl, q, nP]

        def gap(pos):
            fu = att[:, pos, :][:, U].mean(-1)     # per-token mean over used positions [nl]
            fd = att[:, pos, :][:, D].mean(-1)
            return float(np.mean(fu - fd))

        all_pos = list(range(nP, len(ids)))
        all_gap = float(np.mean([gap(p) for p in all_pos]))
        copy_gaps = [gap(p) for p in copy_pos]
        copy_gap = float(np.mean(copy_gaps))
        j = int(np.argmax(copy_gaps))
        peak = float(copy_gaps[j])
        rows.append({**{x: it[x] for x in ("shape", "q", "expr", "ans", "used", "dist")},
                     "n_expr_tokens": len(ids) - nP, "copy_pos": copy_pos,
                     "all_gap": all_gap, "copy_gap": copy_gap, "peak_gap": peak,
                     "peak_pos": copy_pos[j]})
        if (k + 1) % 4 == 0:
            print(f"  {k+1}/{len(items)} | all {np.mean([r['all_gap'] for r in rows]):.4f} "
                  f"copy {np.mean([r['copy_gap'] for r in rows]):.4f} "
                  f"peak {np.max([r['peak_gap'] for r in rows]):.4f}", flush=True)

    ag = float(np.mean([r["all_gap"] for r in rows]))
    cg = float(np.mean([r["copy_gap"] for r in rows]))
    pg = float(np.mean([r["peak_gap"] for r in rows]))
    ratio = cg / max(1e-6, ag)
    checks = {
        "copy gap >= 0.05": cg >= PRED["copy_gap_min"],
        "peak gap >= 0.10": pg >= PRED["peak_gap_min"],
        "copy gap >= 3x all-E gap": ratio >= PRED["localise_ratio"],
    }
    falsified = cg < 0.02 and pg < 0.05
    print("\n== step profile ==", flush=True)
    print(f"  all-E gap {ag:.4f}  copy gap {cg:.4f}  peak gap {pg:.4f}  ratio {ratio:.1f}x",
          flush=True)
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)
    print(f"   {'FALSIFIED' if falsified else 'not falsified'}: null holds in time too", flush=True)

    res = {"model": name, "n_layers": nl, "pred": PRED, "n_items": len(rows),
           "all_gap": ag, "copy_gap": cg, "peak_gap": pg, "ratio": ratio,
           "checks": checks, "falsified_null_in_time": falsified, "items": rows}
    (out / f"navigation_step_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"navigation_step_{a.model}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
