#!/usr/bin/env python3
"""What kind of arithmetic error is it? Exactness, off-by-one, or a carry slip?

"Is the model off by one?" is a hypothesis about the error distribution. This measures it
directly on a randomized multi-digit multiplication battery:

  * exact rate, by operand width
  * decimal Hamming distance between prediction and truth (how many digits differ)
  * whether |delta| == 1  (true off-by-one)
  * whether |delta| is a power of ten (a positional slip)
  * the position of the first differing digit counting from the right (units = 0)
  * exact rate as a function of the number of CARRIES in the schoolbook algorithm,
    stratified by width, so width and carries are not confounded

If accuracy collapses with carries at fixed width, the mechanism is serial carry propagation:
the model gets most digits and loses one carry. That is a different object from "the model is
approximately right", and it tells you what a small exact arithmetic module has to implement.

    python llm/tools/frame_arith_error.py --model qwen25-7b-instruct --n 300
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_capability_realization as fcr  # noqa: E402

REPO = HERE.parents[1]


def carry_count(a: int, b: int) -> int:
    """Non-zero carries in the schoolbook algorithm: a multiplied by each digit of b."""
    carries = 0
    for bd in map(int, reversed(str(b))):
        c = 0
        for ad in map(int, reversed(str(a))):
            c = (ad * bd + c) // 10
            carries += int(c != 0)
        carries += int(c != 0)
    return carries


def digits(x: int) -> str:
    return str(abs(x))


def hamming(pred: int, true: int) -> int:
    s, t = digits(pred), digits(true)
    n = max(len(s), len(t))
    return sum(1 for x, y in zip(s.zfill(n), t.zfill(n)) if x != y)


def first_diff_from_right(pred: int, true: int):
    s, t = digits(pred)[::-1], digits(true)[::-1]
    n = max(len(s), len(t))
    s, t = s.ljust(n, "0"), t.ljust(n, "0")
    for i in range(n):
        if s[i] != t[i]:
            return i
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-7b-instruct")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--widths", default="2,3")
    ap.add_argument("--layer-frac", type=float, default=0.6)
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32", "float16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "arith"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    ws = [int(x) for x in a.widths.split(",")]
    rng = random.Random(7)
    items = []
    for _ in range(a.n):
        da = rng.choice(ws); db = rng.choice(ws)
        x = rng.randrange(10 ** (da - 1), 10 ** da)
        y = rng.randrange(10 ** (db - 1), 10 ** db)
        items.append((x, y))

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dt = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}[a.dtype]
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dt).to(a.device).eval()

    class StopOn(StoppingCriteria):
        def __init__(self, plen, kind):
            self.plen, self.kind = plen, kind

        def __call__(self, ids, scores, **kw):
            return fcr._stop_rule(self.kind, tok.decode(ids[0, self.plen:], skip_special_tokens=True))

    def ask(q):
        ids = tok(q, return_tensors="pt").input_ids.to(a.device)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=False,
                               stopping_criteria=StoppingCriteriaList([StopOn(ids.shape[1], "line")]),
                               pad_token_id=tok.eos_token_id)
        txt = tok.decode(o[0, ids.shape[1]:], skip_special_tokens=True).strip()
        v, _ = fcr.extract(txt, "direct")
        return txt, v

    rows = []
    tmpl = fcr.REALIZATIONS["direct"][0]
    for i, (x, y) in enumerate(items):
        txt, pred = ask(tmpl.format(q=f"What is {x} * {y}?"))
        true = x * y
        ok = pred == true
        rows.append({"a": x, "b": y, "true": true, "pred": pred, "ok": ok, "text": txt,
                     "delta": (None if pred is None else pred - true),
                     "hamming": (None if pred is None else hamming(pred, true)),
                     "first_diff_right": (None if pred is None else first_diff_from_right(pred, true)),
                     "carries": carry_count(x, y), "width": f"{len(str(x))}x{len(str(y))}"})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)}", flush=True)

    ok_rows = [r for r in rows]
    exact = float(np.mean([r["ok"] for r in ok_rows]))
    wrong = [r for r in rows if not r["ok"] and r["pred"] is not None]
    print(f"== arithmetic error structure :: {name} :: n={len(rows)} ==", flush=True)
    print(f"   exact {exact:.3f}", flush=True)

    by_width = defaultdict(list)
    for r in rows:
        by_width[r["width"]].append(r["ok"])
    print("   by width: " + "  ".join(f"{k} {np.mean(v):.2f} (n={len(v)})"
                                      for k, v in sorted(by_width.items())), flush=True)

    # carries vs exact, stratified by width
    print("   by carries (stratified by width):", flush=True)
    strat = defaultdict(lambda: defaultdict(list))
    for r in rows:
        strat[r["width"]][min(r["carries"], 8)].append(r["ok"])
    for w in sorted(strat):
        print(f"     {w}: " + "  ".join(f"c{c}:{np.mean(v):.2f}(n={len(v)})"
                                        for c, v in sorted(strat[w].items())), flush=True)

    if wrong:
        deltas = [abs(r["delta"]) for r in wrong]
        print(f"   wrong {len(wrong)}: |delta| median {int(np.median(deltas))}"
              f"  |delta|==1 {np.mean([d == 1 for d in deltas]):.2f}"
              f"  |delta| is 10^k {np.mean([d in (10 ** k for k in range(9)) for d in deltas]):.2f}",
              flush=True)
        print("   decimal Hamming distance of the wrong answers: "
              + "  ".join(f"{k}:{v}" for k, v in sorted(Counter(r["hamming"] for r in wrong).items())),
              flush=True)
        print("   first differing digit from the right (0=units): "
              + "  ".join(f"{k}:{v}" for k, v in
                          sorted(Counter(r["first_diff_right"] for r in wrong).items())), flush=True)
        print("   most common deltas: "
              + "  ".join(f"{d}:{c}" for d, c in Counter(r["delta"] for r in wrong).most_common(5)),
              flush=True)
        for r in wrong[:3]:
            print(f"     {r['a']}*{r['b']}={r['true']} pred {r['pred']}"
                  f" d={r['delta']} ham={r['hamming']}", flush=True)

    res = {"model": name, "dtype": a.dtype, "n": len(rows), "exact": exact,
           "by_width": {k: float(np.mean(v)) for k, v in by_width.items()},
           "by_carries": {w: {str(c): float(np.mean(v)) for c, v in d.items()}
                          for w, d in strat.items()},
           "rows": rows}
    tag = "" if a.dtype == "bfloat16" else f"_{a.dtype}"
    (out / f"arith_{a.model}{tag}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"arith_{a.model}{tag}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
