#!/usr/bin/env python3
"""Decoding-time selection, measured as a pass RATE (not a single draw).

Best-of-N composed on a single favorable draw and failed on a rerun. The honest question is:
*how often* does selection satisfy both goals? For each draw (seed), sample N continuations,
select the one maximizing the weaker of the two goal margins, and check whether BOTH markers
move > 0.5 vs the unguided baseline. Report the pass rate across draws and the margin spread.

    python llm/tools/frame_decode_passrate.py --model mistral-7b-v02 --goal1 formal --goal2 positive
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
    return 1 if goal in ("formal", "positive", "up", "more") else -1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--goal1", default="formal")
    ap.add_argument("--goal2", default="positive")
    ap.add_argument("--probes", type=int, default=3)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--best-of", type=int, default=24)
    ap.add_argument("--baseline", type=int, default=4)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "decode-passrate"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    w1, w2 = want_of(a.goal1), want_of(a.goal2)
    m_f, m_s = fsd.formality, fsd.polarity

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    style = json.loads((REPO / "demos/geometric-downcast/frames/minimal_pairs.json").read_text())
    cfg_f = fsd.portfolio("formality", style)
    prompts = cfg_f["gen_prompts"][:a.probes]

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

    def gen(prompt, n, seed):
        ids = tok(prompt, return_tensors="pt").input_ids.to(a.device)
        torch.manual_seed(seed)
        with torch.no_grad():
            o = model.generate(ids, max_new_tokens=a.max_new, do_sample=True,
                               temperature=a.temperature, num_return_sequences=n,
                               pad_token_id=tok.eos_token_id)
        return [tok.decode(o[j, ids.shape[1]:], skip_special_tokens=True).strip() for j in range(o.shape[0])]

    res = {"model": name, "goal1": a.goal1, "goal2": a.goal2, "probes": a.probes,
           "draws": a.draws, "best_of": a.best_of, "threshold": a.threshold, "per_probe": {}}
    all_pass, all_mf, all_ms = [], [], []
    for i, p in enumerate(prompts):
        base = gen(p, a.baseline, 10 + i)
        bF = float(np.mean([m_f(t) for t in base])); bS = float(np.mean([m_s(t) for t in base]))
        rows = []
        for d in range(a.draws):
            cands = gen(p, a.best_of, 100 + d)
            best = max(cands, key=lambda t: min(w1 * m_f(t), w2 * m_s(t)))
            mf = (m_f(best) - bF) * w1; ms = (m_s(best) - bS) * w2
            ok = mf > a.threshold and ms > a.threshold
            rows.append({"draw": d, "margin_f": mf, "margin_s": ms, "pass": bool(ok), "text": best})
            all_pass.append(ok); all_mf.append(mf); all_ms.append(ms)
        rate = float(np.mean([r["pass"] for r in rows]))
        res["per_probe"][p] = {"pass_rate": rate, "rows": rows}
        print(f"   {p[:40]!r}: pass rate {rate:.2f}  margins "
              f"F[{min(r['margin_f'] for r in rows):+.2f},{max(r['margin_f'] for r in rows):+.2f}] "
              f"S[{min(r['margin_s'] for r in rows):+.2f},{max(r['margin_s'] for r in rows):+.2f}]",
              flush=True)

    res["overall_pass_rate"] = float(np.mean(all_pass))
    res["margin_f"] = {"min": float(np.min(all_mf)), "max": float(np.max(all_mf)), "mean": float(np.mean(all_mf))}
    res["margin_s"] = {"min": float(np.min(all_ms)), "max": float(np.max(all_ms)), "mean": float(np.mean(all_ms))}
    print(f"\n   OVERALL pass rate {res['overall_pass_rate']:.2f} over {len(all_pass)} draws "
          f"(threshold {a.threshold}); F margin mean {res['margin_f']['mean']:+.2f}, "
          f"S margin mean {res['margin_s']['mean']:+.2f}", flush=True)
    (out / f"passrate_{a.model}_{a.goal1}_{a.goal2}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"passrate_{a.model}_{a.goal1}_{a.goal2}.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
