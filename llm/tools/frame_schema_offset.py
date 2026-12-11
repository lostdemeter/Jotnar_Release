#!/usr/bin/env python3
"""Schema test: put the offset in the kernel, not the LLM.

`navigation-reading-v1` showed the model selects the correct referent (sign 11-12/12) but bakes in
the wrong offset (smallest -> -2, largest -> +2; should be -1/+1). This compares three contracts on
the SAME items, all graded by executing the resulting expression:

  direct   ask for the full expression `print(S/3 +/- k)`, execute it               (current pipeline)
  pick     ask "which referent?"; the kernel applies a fixed offset table           (schema: LLM selects)
  adjust   ask "what integer do you add to the middle?"; kernel adds it             (does the offset
                                                                                    formalize alone?)

The kernel builds `S//3 + offset`, so pick/adjust accuracy is the model's selection/offset accuracy,
not its arithmetic. Held-out synonyms (least/greatest/median/... ) test whether selection generalises
beyond the three words.

Pre-registered (written before the run):

    G1  direct accuracy on extremes (smallest/largest) <= 0.30   (reproduce the failure)
    G2  pick accuracy on extremes >= 0.90                        (selection is reliable)
    G3  adjust accuracy on extremes >= 0.50                      (does the offset formalize alone?)
    G4  pick accuracy on held-out synonyms >= 0.50               (selection generalises)

If G2 passes, pick + kernel table is correct on the extremes even if G3 fails. If G3 fails, the
offset habit (+/-2) persists when isolated and must be a hard table in the kernel, not the LLM.

Lanes: acceptance / measurement. One model, greedy, deterministic. No certificate.

    python llm/tools/frame_schema_offset.py --model qwen25-1.5b-instruct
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
import frame_capability_realization as fcr  # noqa: E402
import frame_shape_mixture as sm  # noqa: E402
import frame_chat as fc  # noqa: E402

REPO = HERE.parents[1]
OFF = {"smallest": -1, "middle": 0, "largest": +1}
SYN = {"least": -1, "lowest": -1, "minimum": -1, "smallest": -1,
       "median": 0, "middle": 0,
       "greatest": +1, "biggest": +1, "maximum": +1, "highest": +1, "largest": +1}
SEEN = ["smallest", "middle", "largest"]
PRED = {"direct_extreme_max": 0.30, "pick_extreme_min": 0.90,
        "adjust_extreme_min": 0.50, "pick_syn_min": 0.50}


def class_of(text):
    t = text.lower()
    hits = [(m.start(), w) for w in SYN for m in re.finditer(rf"\b{w}\b", t)]
    if not hits:
        return None
    hits.sort()
    return SYN[hits[0][1]]


def int_of(text):
    t = text.replace("\u2212", "-").replace("\u2013", "-").lower()
    m = re.search(r"[-+]?\d+", t)
    if not m:
        return None
    v = int(m.group())
    if m.group()[0] in "+-":
        return v
    pre = t[:m.start()]
    if re.search(r"\b(subtract|minus|decrease|lower|less|remove)\b", pre):
        return -abs(v)
    if re.search(r"\b(add|plus|increase|higher|more)\b", pre):
        return abs(v)
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-sums", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chat", action="store_true",
                    help="render through the tokenizer chat template (instruction-following)")
    ap.add_argument("--out", default=str(REPO / "target" / "navigation"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

    sums = [3 * n for n in range(10, 10 + a.n_sums)]
    items = []
    for S in sums:
        for w in SEEN:
            items.append({"S": S, "w": w, "off": OFF[w], "syn": False})
    syns = [w for w in SYN if w not in SEEN]
    for i, w in enumerate(syns):
        S = sums[i % len(sums)]
        items.append({"S": S, "w": w, "off": SYN[w], "syn": True})

    @torch.no_grad()
    def gen(prompt, max_new):
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
        cur = torch.tensor([ids], device=a.device)
        for _ in range(max_new):
            o = model(input_ids=cur)
            nxt = int(o.logits[0, -1].argmax())
            if nxt == tok.eos_token_id:
                break
            cur = torch.cat([cur, torch.tensor([[nxt]], device=a.device)], dim=1)
        return tok.decode(cur[0, len(ids):], skip_special_tokens=True)

    def q(S, w):
        return f"Three consecutive integers sum to {S}. What is the {w}?"

    def run_direct(S, w):
        p = (fc.render(tok, fc.direct_user(q(S, w)), True) if a.chat
             else sm.make_prompt(q(S, w)))
        text = gen(p, a.max_new)
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(text))))), text
        except Exception:
            return None, text

    def run_pick(S, w):
        p = (fc.render(tok, fc.pick_user(q(S, w)), True) if a.chat
             else (q(S, w) + "\nWhich of the three consecutive integers does the question ask for? "
                   "Answer with exactly one of: smallest, middle, largest.\nAnswer:"))
        text = gen(p, 8)
        return class_of(text), text

    def run_adjust(S, w):
        p = (fc.render(tok, fc.adjust_user(q(S, w), w), True) if a.chat
             else (q(S, w) + "\nThe middle of the three consecutive integers is the sum divided by 3. "
                   f"To get the {w} from the middle, what integer do you add? "
                   "Answer with one integer (for example -1, 0, or 1).\nAnswer:"))
        text = gen(p, 8)
        return int_of(text), text

    print(f"== schema :: {name} :: {len(items)} items ({len(sums)} sums) ==", flush=True)
    rows = []
    for k, it in enumerate(items):
        S, w = it["S"], it["w"]
        true_off = it["off"]
        truth = S // 3 + true_off
        d_ans, d_txt = run_direct(S, w)
        p_off, p_txt = run_pick(S, w)
        a_off, a_txt = run_adjust(S, w)
        rows.append({**it, "truth": truth,
                     "direct": {"ok": d_ans == truth, "ans": d_ans, "txt": d_txt},
                     "pick": {"ok": p_off == true_off, "off": p_off, "txt": p_txt},
                     "adjust": {"ok": a_off == true_off, "off": a_off, "txt": a_txt}})
        if (k + 1) % 8 == 0:
            print(f"  {k+1}/{len(items)}", flush=True)

    def acc(real, pred):
        sel = [r for r in rows if pred(r)]
        return (float(np.mean([r[real]["ok"] for r in sel])) if sel else float("nan")), len(sel)

    is_ext = lambda r: r["off"] != 0 and not r["syn"]
    is_syn = lambda r: r["syn"]
    accs = {
        "direct_extreme": acc("direct", is_ext),
        "pick_extreme": acc("pick", is_ext),
        "adjust_extreme": acc("adjust", is_ext),
        "pick_synonym": acc("pick", is_syn),
        "direct_all": acc("direct", lambda r: True),
        "pick_all": acc("pick", lambda r: True),
        "adjust_all": acc("adjust", lambda r: True),
    }
    for k, (v, n) in accs.items():
        print(f"  {k:<18} {v:.2f} (n={n})", flush=True)

    checks = {
        "G1 direct extreme <= 0.30": accs["direct_extreme"][0] <= PRED["direct_extreme_max"],
        "G2 pick extreme >= 0.90": accs["pick_extreme"][0] >= PRED["pick_extreme_min"],
        "G3 adjust extreme >= 0.50": accs["adjust_extreme"][0] >= PRED["adjust_extreme_min"],
        "G4 pick synonym >= 0.50": accs["pick_synonym"][0] >= PRED["pick_syn_min"],
    }
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "chat": bool(a.chat), "pred": PRED, "n_items": len(rows),
           "acc": {k: {"value": v, "n": n} for k, (v, n) in accs.items()},
           "checks": checks, "items": rows}
    tag = "_chat" if a.chat else ""
    (out / f"schema_offset_{a.model}{tag}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"schema_offset_{a.model}{tag}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
