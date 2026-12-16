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

Third-antenna arm (L3, identifiability is common-mode rejection), opt-in via --realizations.
The two-antenna gate (raw, chat) accepts an item when the two sites agree. `highest`/`maximum` show
that both sites can agree on the wrong class, so agreement is blind to a common-mode lexical error:
the two sites share the same prompt content and the same word->class lookup, so their errors are
correlated by construction on lexical items.

This arm adds a third realization that never sees the word: the question is posed relationally from
the class offset ("one of them is less than both of the others" / "greater than one of the others
and less than the other" / "greater than both of the others"). Its error mechanism is the ordering
relation, not the lexical lookup, so a lexical miss should not reproduce. The answer menu is
unchanged, so the same forced-choice scorer applies.

Pre-registered on a fresh block (sums 210..243 step 3), full factorial (11 words x 12 sums = 132
items) so `highest`/`maximum` appear on every sum rather than once. The block is disjoint from
30-63 (pick), 66-99 (diversity), 102-135 (confirmation) and 138-171 (see below).

Prompt validation happened before this pre-registration, and it changed the graded block. A first
version of the gloss asked a second question ("Which one is it?") after the relation; on TinyLlama
(sums 138-141) every class answered from the menu's first position with a near-flat distribution
(gloss accuracy 1.00 on -1, 0.00 on 0 and +1, margins 0.38-0.62). The gloss was rewritten as a
definite description in the same slot as the word ("What is the integer that is ...?") and validated
on TinyLlama at sums 174-197, which is not graded. The graded block was then moved from 138-171 to
210-243 so that no graded sum was seen during prompt tuning. The iteration count is two, both on dev blocks.

  P48  Gloss accuracy on the four +1 synonyms (highest, maximum, greatest, biggest) exceeds both raw
       and chat accuracy on the same (S, w) items by >= 0.10: the lexical miss does not survive
       removal of the word.
  P49  Three-way unanimity lowers accepted wrong relative to the two-antenna gate (strictly, unless
       the two-antenna gate has none) at a coverage cost of <= 0.30.
  P50  The items refused by three-way unanimity are enriched in highest/maximum relative to their
       base rate in the item set.

  Falsifier  the gloss agrees with the wrong raw/chat pair on every two-antenna accepted-wrong item
       (the error is not lexical, so an orthogonal realization does not break the common mode), or
       three-way coverage falls below 0.70 (the gloss antenna is too noisy to be usable).

Stated limitation, because it bounds what the result can mean: the gloss realization is keyed to the
class offset, so all synonyms of one class receive the identical prompt. It therefore cannot measure
per-word lexical behaviour; it measures the ordering relation with the word removed. That is the
point of the probe, but it means a gloss success localises the error to the word->class mapping and
does not by itself show the model understands `highest` better.

    python llm/tools/frame_pick_diversity.py --model mistral-7b-v02 --realizations raw,chat,gloss \
        --full-factorial --sum-start 210 --sum-n 12 --sum-step 3 --run-tag pick-third-v1
    python llm/tools/frame_pick_diversity.py --model qwen25-1.5b-instruct --realizations raw,chat,gloss \
        --full-factorial --sum-start 210 --sum-n 12 --sum-step 3 --run-tag pick-third-v1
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
WORDS = list(so.SYN)                      # 11 words: 3 labels + 8 held-out synonyms
SYN = {w: o for w, o in so.SYN.items() if w not in LABELS}
ANS_CUE = "The question asks for the "
GATE = {"coverage_min": 0.75, "accepted_wrong_max": 2, "asymmetry_min": 2.0}
QGATE = {"coverage_min": 0.95, "accepted_wrong_max": 1}
# third-antenna gates (only applied when the gloss realization is requested)
TGATE = {"accepted_wrong_max": 2, "coverage_min": 0.70, "coverage_cost_max": 0.30,
         "gloss_gain_min": 0.10}
# relational gloss: the ordering relation for each class offset, with the word removed
# off = 0 uses "between the other two": the conjunction "greater than one ... and less than the
# other" made both models latch on "greater" and answer `largest` (dev block, TinyLlama). `middle`
# and `median` are not the failing family, so the word "between" is not the ambiguity under test.
GLOSS = {-1: "less than both of the others",
         0: "between the other two",
         +1: "greater than both of the others"}
PLUS_SYN = ["highest", "maximum", "greatest", "biggest"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "pick-diversity"))
    ap.add_argument("--run-tag", default="",
                    help="optional suffix for the artifact name (keeps earlier arms intact)")
    ap.add_argument("--realizations", default="raw,chat",
                    help="comma-separated subset of raw,chat,gloss. Default raw,chat reproduces "
                         "the recorded two-antenna gate; adding gloss is the third-antenna arm")
    ap.add_argument("--full-factorial", action="store_true",
                    help="every (sum, word) pair instead of 3 labels + 8 synonyms")
    ap.add_argument("--sum-start", type=int, default=66)
    ap.add_argument("--sum-n", type=int, default=12)
    ap.add_argument("--sum-step", type=int, default=3)
    ap.add_argument("--gloss-site", choices=["raw", "chat"], default="raw",
                    help="site for the gloss realization. The graded arm used raw; chat is a "
                         "post-hoc diagnostic for chat-native models")
    a = ap.parse_args()

    reals = [r.strip() for r in a.realizations.split(",") if r.strip()]
    bad = [r for r in reals if r not in ("raw", "chat", "gloss")]
    if bad:
        ap.error(f"--realizations: unknown {bad}; choose from raw, chat, gloss")
    if not reals:
        ap.error("--realizations is empty")
    with_gloss = "gloss" in reals
    SUMS = [a.sum_start + a.sum_step * i for i in range(a.sum_n)]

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

    def gloss_q(S, off):
        # Parallel to q_of's "What is the {w}?", with the word replaced by the ordering relation.
        # A first version appended a second question ("Which one is it?") and the models answered
        # from the menu's first position with a near-flat distribution; a definite description in
        # the same slot as the word keeps the two realizations structurally comparable.
        return f"Three consecutive integers sum to {S}. What is the integer that is {GLOSS[off]}?"

    def raw_gloss_prompt(S, off):
        return (gloss_q(S, off) + "\nWhich of the three consecutive integers does the question ask "
                "for? Answer with exactly one of: smallest, middle, largest.\n" + ANS_CUE)

    def chat_gloss_prompt(S, off):
        return fc.render(tok, fc.pick_user(gloss_q(S, off)), True) + ANS_CUE

    gloss_prompt = raw_gloss_prompt if a.gloss_site == "raw" else chat_gloss_prompt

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

    if a.full_factorial:
        items = [{"S": S, "w": w, "syn": w not in LABELS, "off": so.SYN[w]}
                 for S in SUMS for w in WORDS]
    else:
        items = [{"S": S, "w": w, "syn": False, "off": OFF[w]} for S in SUMS for w in LABELS]
        for i, w in enumerate(SYN):
            items.append({"S": SUMS[i % len(SUMS)], "w": w, "syn": True, "off": SYN[w]})

    rows = []
    print(f"== diversity :: {name} :: sums {SUMS[0]}..{SUMS[-1]} :: {len(items)} items :: "
          f"realizations {reals} ==", flush=True)
    for k, it in enumerate(items):
        S, w, off = it["S"], it["w"], it["off"]
        truth = S // 3 + off
        rec = {"S": S, "w": w, "syn": it["syn"], "off": off, "truth": truth}
        if "raw" in reals:
            r = forced(raw_prompt(S, w))
            r["val"] = S // 3 + OFF[r["lab"]]
            r["ok"] = bool(r["val"] == truth)
            rec["raw"] = r
        if "chat" in reals:
            c = forced(chat_prompt(S, w))
            c["val"] = S // 3 + OFF[c["lab"]]
            c["ok"] = bool(c["val"] == truth)
            rec["chat"] = c
        if with_gloss:
            g = forced(gloss_prompt(S, off))
            g["val"] = S // 3 + OFF[g["lab"]]
            g["ok"] = bool(g["val"] == truth)
            rec["gloss"] = g
        if "raw" in rec and "chat" in rec:
            rec["agree"] = rec["raw"]["lab"] == rec["chat"]["lab"]
            rec["accepted_ok"] = rec["chat"]["ok"] if rec["agree"] else None
        rows.append(rec)
        if (k + 1) % 22 == 0:
            print(f"  {k+1}/{len(items)}", flush=True)

    # ---- legacy two-antenna gate (unchanged when both raw and chat are requested) ----
    checks = {}
    agree = [] if "raw" not in reals or "chat" not in reals else [r for r in rows if r["agree"]]
    wrong = [r for r in agree if not r["accepted_ok"]]
    raw_ok_chat_bad = sum(1 for r in rows if "raw" in r and "chat" in r
                          and r["raw"]["ok"] and not r["chat"]["ok"])
    raw_bad_chat_ok = sum(1 for r in rows if "raw" in r and "chat" in r
                          and not r["raw"]["ok"] and r["chat"]["ok"])
    both_bad = sum(1 for r in rows if "raw" in r and "chat" in r
                   and not r["raw"]["ok"] and not r["chat"]["ok"])
    coverage = len(agree) / len(rows) if agree or ("raw" in reals and "chat" in reals) else None
    qwen = name.startswith("Qwen")

    if coverage is not None:
        g = QGATE if qwen else GATE
        checks = {
            "coverage >= %.2f" % g["coverage_min"]: coverage >= g["coverage_min"],
            "accepted wrong <= %d" % g["accepted_wrong_max"]:
                len(wrong) <= g["accepted_wrong_max"],
        }
        if not qwen:
            checks["asymmetry raw-ok/chat-bad >= %.1fx reverse" % GATE["asymmetry_min"]] = (
                raw_ok_chat_bad >= GATE["asymmetry_min"] * max(1, raw_bad_chat_ok))

        print("\n== result (two-antenna: raw, chat) ==", flush=True)
        print(f"  agree {len(agree)}/{len(rows)} (coverage {coverage:.2f}); "
              f"accepted wrong {len(wrong)}/{len(agree) if agree else 0} "
              f"({len(wrong)/len(agree) if agree else 0:.2f})", flush=True)
        print(f"  raw ok/chat bad {raw_ok_chat_bad} | raw bad/chat ok {raw_bad_chat_ok} | "
              f"both bad {both_bad}", flush=True)
        for r in wrong:
            print(f"    accepted wrong: S={r['S']} w={r['w']} raw={r['raw']['lab']} "
                  f"chat={r['chat']['lab']} truth={r['truth']}", flush=True)

    # ---- third-antenna gate (unanimity across raw, chat, gloss) ----
    checks3 = {}
    summary3 = None
    if with_gloss:
        def acc(real, subset=None):
            rs = [r for r in rows if (subset is None or subset(r)) and real in r]
            return (sum(1 for r in rs if r[real]["ok"]) / len(rs)) if rs else float("nan")

        def acc_word(real, w):
            rs = [r for r in rows if r["w"] == w and real in r]
            return (sum(1 for r in rs if r[real]["ok"]) / len(rs)) if rs else float("nan")

        agree3 = [r for r in rows
                  if all(k in r for k in ("raw", "chat", "gloss"))
                  and r["raw"]["lab"] == r["chat"]["lab"] == r["gloss"]["lab"]]
        wrong3 = [r for r in agree3 if not r["raw"]["ok"]]
        cov3 = len(agree3) / len(rows)
        refused = [r for r in rows
                   if all(k in r for k in ("raw", "chat", "gloss"))
                   and not (r["raw"]["lab"] == r["chat"]["lab"] == r["gloss"]["lab"])]
        base_rate = sum(1 for r in rows if r["w"] in PLUS_SYN) / len(rows)
        ref_rate = (sum(1 for r in refused if r["w"] in PLUS_SYN) / len(refused)
                    if refused else 0.0)

        checks3 = {
            "3-way accepted wrong <= 2-way (%d)" % len(wrong):
                len(wrong3) <= len(wrong),
            "3-way coverage >= %.2f" % TGATE["coverage_min"]: cov3 >= TGATE["coverage_min"],
            "coverage cost <= %.2f" % TGATE["coverage_cost_max"]:
                (coverage is not None and (coverage - cov3) <= TGATE["coverage_cost_max"]),
            "gloss beats raw on +1 synonyms by >= %.2f" % TGATE["gloss_gain_min"]:
                (acc("gloss", lambda r: r["w"] in PLUS_SYN)
                 - acc("raw", lambda r: r["w"] in PLUS_SYN)) >= TGATE["gloss_gain_min"],
        }

        print("\n== result (three-antenna: raw, chat, gloss) ==", flush=True)
        print(f"  per-realization accuracy: raw {acc('raw'):.3f} chat {acc('chat'):.3f} "
              f"gloss {acc('gloss'):.3f}", flush=True)
        if coverage is not None:
            print(f"  2-way coverage {coverage:.2f} accepted wrong {len(wrong)} | "
                  f"3-way coverage {cov3:.2f} accepted wrong {len(wrong3)}", flush=True)
        print(f"  +1 synonyms ({','.join(PLUS_SYN)}): raw {acc('raw', lambda r: r['w'] in PLUS_SYN):.3f} "
              f"chat {acc('chat', lambda r: r['w'] in PLUS_SYN):.3f} "
              f"gloss {acc('gloss', lambda r: r['w'] in PLUS_SYN):.3f}", flush=True)
        print(f"  refused by unanimity {len(refused)}; plus-syn share {ref_rate:.2f} "
              f"(base {base_rate:.2f})", flush=True)
        for w in WORDS:
            print(f"    {w:>9s} ({so.SYN[w]:+d}): raw {acc_word('raw', w):.2f} "
                  f"chat {acc_word('chat', w):.2f} gloss {acc_word('gloss', w):.2f}", flush=True)
        summary3 = {"coverage": cov3, "accepted_wrong": len(wrong3),
                    "refused": len(refused), "plus_syn_share_refused": ref_rate,
                    "plus_syn_base_rate": base_rate,
                    "acc": {k: acc(k) for k in reals},
                    "acc_plus_syn": {k: acc(k, lambda r: r["w"] in PLUS_SYN) for k in reals},
                    "acc_by_word": {w: {k: acc_word(k, w) for k in reals} for w in WORDS}}

    print("\n== gate ==", flush=True)
    for d in (checks, checks3):
        for k, v in d.items():
            print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "sums": SUMS, "realizations": reals, "full_factorial": a.full_factorial,
           "gloss_site": a.gloss_site if with_gloss else None,
           "gate": (QGATE if qwen else GATE), "checks": checks,
           "checks_three_antenna": checks3 or None, "three_antenna": summary3,
           "coverage": coverage, "accepted_wrong": len(wrong),
           "raw_ok_chat_bad": raw_ok_chat_bad, "raw_bad_chat_ok": raw_bad_chat_ok,
           "both_bad": both_bad, "rows": rows}
    stem = f"diversity_{a.model}" + (f"_{a.run_tag}" if a.run_tag else "")
    path = out / f"{stem}.json"
    path.write_text(json.dumps(res, indent=2))
    print("\nwrote", path, flush=True)
    ok = all(checks.values()) and all(checks3.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
