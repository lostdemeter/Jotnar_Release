#!/usr/bin/env python3
"""Is multi-digit multiplication a decomposition failure or a working-memory failure?

Ask the model to use partial products, with the place values supplied:

    487*600 = <value>
    487*10  = <value>
    487*3   = <value>
    Total:  <value>

Then check each line separately. This separates three different mechanisms:

  * partials wrong        -> the model cannot do a 3-digit x 1-digit product
  * partials right,
    total wrong           -> each step is in reach, but the model cannot hold and add the
                             intermediates (working memory / carry), which is exactly where a
                             scratchpad or an external adder belongs
  * total right           -> decomposition fixes it, and the failure was combination

    python llm/tools/frame_arith_scratch.py --model qwen25-7b-instruct --n 120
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

REPO = HERE.parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-7b-instruct")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "arith-scratch"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    rng = random.Random(13)
    items = []
    while len(items) < a.n:
        x = rng.randrange(100, 1000)
        y = rng.randrange(100, 1000)
        if "0" in str(y) or "0" in str(x):     # avoid dictating a x0 line
            continue
        items.append((x, y))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

    def ask(prompt):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                               pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()

    rows = []
    for i, (x, y) in enumerate(items):
        s = str(y)
        places = [int(s[0]) * 100, int(s[1]) * 10, int(s[2])]
        # one worked example in the exact output format, then open the first line so the model
        # continues the pattern instead of writing a plan (the first attempt produced prose)
        prompt = ("Example:\n12*30 = 360\n12*4 = 48\nTotal: 408\n\n"
                  f"Compute {x} * {y} using partial products.\n"
                  f"{x}*{places[0]} =")
        txt = ask(prompt)
        pairs = [(int(p), int(v)) for p, v in
                 re.findall(rf"{x}\s*\*\s*(\d+)\s*=\s*(-?\d+)", txt)]
        got = {}
        for p, v in pairs:
            got[p] = v
        m0 = re.match(r"\s*(-?\d+)", txt)      # the prompt ended at '=', so line 1 is a bare value
        if m0:
            got.setdefault(places[0], int(m0.group(1)))
        partial_ok = [got.get(p) == x * p for p in places]
        total = re.findall(r"Total\s*:?\s*(-?\d+)", txt)
        total_pred = int(total[-1]) if total else None
        rows.append({"a": x, "b": y, "true": x * y, "places": places, "got": {str(k): v for k, v in got.items()},
                     "partial_ok": partial_ok, "all_partials": all(partial_ok),
                     "total": total_pred, "total_ok": total_pred == x * y, "text": txt})
        if (i + 1) % 40 == 0:
            print(f"  {i + 1}/{len(items)}", flush=True)

    allp = float(np.mean([r["all_partials"] for r in rows]))
    tot = float(np.mean([r["total_ok"] for r in rows]))
    cond = [r["total_ok"] for r in rows if r["all_partials"]]
    cond_rate = float(np.mean(cond)) if cond else 0.0
    # per-line accuracy, by magnitude of the partial
    per_line = {}
    for k in range(3):
        per_line[k] = float(np.mean([r["partial_ok"][k] for r in rows]))
    print(f"== partial-product scratchpad :: {name} :: n={len(rows)} ==", flush=True)
    print(f"   all partials correct {allp:.2f}  (line0 {per_line[0]:.2f} line1 {per_line[1]:.2f}"
          f" line2 {per_line[2]:.2f})", flush=True)
    print(f"   total correct {tot:.2f}   | given partials all correct: {cond_rate:.2f}"
          f" (n={len(cond)})", flush=True)
    for r in rows[:3]:
        print(f"     {r['a']}*{r['b']}={r['true']} got {r['got']} total {r['total']}", flush=True)

    res = {"model": name, "n": len(rows), "all_partials": allp, "total": tot,
           "total_given_partials": cond_rate, "per_line": per_line, "rows": rows}
    (out / f"scratch_{a.model}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"scratch_{a.model}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
