#!/usr/bin/env python3
"""Fresh-sum diversity confirmation: does cross-realization agreement gate the chat flips?

The post-hoc observation on sums 30-63 was that Mistral raw and chat disagree on exactly the 7 chat
upper-referent failures, and requiring agreement refuses them (coverage 0.84, accepted wrong 1/37).
The one shared lexical miss (`highest`) survives. This confirms or falsifies that on sums the
observation never saw.

PRE-REGISTERED IN SOURCE BEFORE THE RUN. The post-hoc result is already known, so these are derived
expectations, not blind forecasts; say so rather than dressing them up.

  fresh sums   66, 69, ..., 99 (12 sums, disjoint from 30-63; the next deterministic block, not a
               cherry-pick). Same 44-item structure: 36 seen + 8 held-out synonyms.

  Mistral gate D1   coverage among agreed items >= 0.75
  Mistral gate D2   accepted wrong <= 2/44 (0.045)
  Mistral gate D3   flips are asymmetric: raw-correct/chat-wrong >= 2x the reverse
  Qwen control      coverage >= 0.95 and accepted wrong <= 1 (agreement should cost nothing)

  P1  chat upper-referent flips recur on fresh sums (>=1 raw-correct/chat-wrong).
  P2  agreement catches them: D1 and D2 pass.
  P3  shared lexical misses survive as accepted wrong (the `highest` family, both realizations
      agreeing on the wrong class).
  P4  Qwen agrees on essentially every item (coverage >= 0.95, wrong <= 1).

Lanes: selection is acceptance; the kernel is exact by construction. No certificate.

    python llm/tools/frame_pick_diversity.py --model mistral-7b-v02
    python llm/tools/frame_pick_diversity.py --model qwen25-1.5b-instruct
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
import frame_chat as fc  # noqa: E402
import frame_schema_offset as so  # noqa: E402

REPO = HERE.parents[1]
OFF = {"smallest": -1, "middle": 0, "largest": +1}
LABELS = ["smallest", "middle", "largest"]
SYN = {w: o for w, o in so.SYN.items() if w not in LABELS}
ANS_CUE = "The question asks for the "
SUMS = [66 + 3 * i for i in range(12)]
GATE = {"coverage_min": 0.75, "accepted_wrong_max": 2, "asymmetry_min": 2.0}
QGATE = {"coverage_min": 0.95, "accepted_wrong_max": 1}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "pick-diversity"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not getattr(tok, "chat_template", None):
        raise SystemExit("this tokenizer has no chat template; diversity gate needs both realizations")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

    def label_ids(label):
        ids = []
        for variant in (" " + label, label):
            t = tok(variant, add_special_tokens=False)["input_ids"]
            if t and t[0] not in ids:
                ids.append(t[0])
        return ids

    LIDS = {w: label_ids(w) for w in LABELS}

    def q_of(S, w):
        return f"Three consecutive integers sum to {S}. What is the {w}?"

    def raw_prompt(S, w):
        return (q_of(S, w) + "\nWhich of the three consecutive integers does the question ask "
                "for? Answer with exactly one of: smallest, middle, largest.\n" + ANS_CUE)

    def chat_prompt(S, w):
        return fc.render(tok, fc.pick_user(q_of(S, w)), True) + ANS_CUE

    @torch.no_grad()
    def forced(prompt):
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
        o = model(input_ids=torch.tensor([ids], device=a.device))
        logp = torch.log_softmax(o.logits[0, -1].float(), dim=-1)
        scores = {w: max(float(logp[i]) for i in LIDS[w]) for w in LABELS}
        ranked = sorted(scores.values(), reverse=True)
        lab = max(scores, key=scores.get)
        return {"lab": lab, "margin": ranked[0] - ranked[1],
                "scores": {k: round(v, 3) for k, v in scores.items()}}

    items = [{"S": S, "w": w, "syn": False, "off": OFF[w]} for S in SUMS for w in LABELS]
    for i, w in enumerate(SYN):
        items.append({"S": SUMS[i % len(SUMS)], "w": w, "syn": True, "off": SYN[w]})

    rows = []
    print(f"== diversity :: {name} :: fresh sums {SUMS[0]}..{SUMS[-1]} :: {len(items)} items ==",
          flush=True)
    for k, it in enumerate(items):
        S, w = it["S"], it["w"]
        truth = S // 3 + it["off"]
        r = forced(raw_prompt(S, w))
        c = forced(chat_prompt(S, w))
        r["val"] = S // 3 + OFF[r["lab"]]
        c["val"] = S // 3 + OFF[c["lab"]]
        r["ok"], c["ok"] = r["val"] == truth, c["val"] == truth
        agree = r["lab"] == c["lab"]
        accepted_ok = c["ok"] if agree else None
        rows.append({**it, "truth": truth,
                     "raw": {**r, "ok": bool(r["ok"])},
                     "chat": {**c, "ok": bool(c["ok"])},
                     "agree": agree, "accepted_ok": accepted_ok})
        if (k + 1) % 11 == 0:
            print(f"  {k+1}/{len(items)}", flush=True)

    agree = [r for r in rows if r["agree"]]
    wrong = [r for r in agree if not r["accepted_ok"]]
    raw_ok_chat_bad = sum(1 for r in rows if r["raw"]["ok"] and not r["chat"]["ok"])
    raw_bad_chat_ok = sum(1 for r in rows if not r["raw"]["ok"] and r["chat"]["ok"])
    both_bad = sum(1 for r in rows if not r["raw"]["ok"] and not r["chat"]["ok"])
    coverage = len(agree) / len(rows)
    qwen = name.startswith("Qwen")
    g = QGATE if qwen else GATE
    checks = {
        "coverage >= %.2f" % g["coverage_min"]: coverage >= g["coverage_min"],
        "accepted wrong <= %d" % g["accepted_wrong_max"]:
            len(wrong) <= g["accepted_wrong_max"],
    }
    if not qwen:
        checks["asymmetry raw-ok/chat-bad >= %.1fx reverse" % GATE["asymmetry_min"]] = (
            raw_ok_chat_bad >= GATE["asymmetry_min"] * max(1, raw_bad_chat_ok))

    print("\n== result ==", flush=True)
    print(f"  agree {len(agree)}/{len(rows)} (coverage {coverage:.2f}); "
          f"accepted wrong {len(wrong)}/{len(agree) if agree else 0} "
          f"({len(wrong)/len(agree) if agree else 0:.2f})", flush=True)
    print(f"  raw ok/chat bad {raw_ok_chat_bad} | raw bad/chat ok {raw_bad_chat_ok} | "
          f"both bad {both_bad}", flush=True)
    for r in wrong:
        print(f"    accepted wrong: S={r['S']} w={r['w']} raw={r['raw']['lab']} "
              f"chat={r['chat']['lab']} truth={r['truth']}", flush=True)
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "sums": SUMS, "gate": g, "checks": checks,
           "coverage": coverage, "accepted_wrong": len(wrong),
           "raw_ok_chat_bad": raw_ok_chat_bad, "raw_bad_chat_ok": raw_bad_chat_ok,
           "both_bad": both_bad, "rows": rows}
    path = out / f"diversity_{a.model}.json"
    path.write_text(json.dumps(res, indent=2))
    print("\nwrote", path, flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
