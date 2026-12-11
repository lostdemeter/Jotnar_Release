#!/usr/bin/env python3
"""Abstention sweep: is the top-2 margin a squelch, or just a volume meter?

Radio framing. The margin is the signal-strength meter; tau is squelch. Sweep tau and trace
risk-coverage instead of asserting a threshold. The four-tuple says which slots are knobs: the
contract is fixed (it defines the activity), realization is discrete, and the gate is continuous.
This sweeps the gate only.

Pre-registered in source before the sweep is computed:

  TUNING RULE   choose tau that maximizes coverage on the tuning split subject to at most
                TUNE_MAX_WRONG wrong answers. Tie-break: smallest tau (raise the squelch only as
                far as the error budget requires). For an all-correct tuning split this is tau=0:
                no evidence supports rejecting anything.

  Correction (kept on the record). The first pass used "largest tau" as the tie-break. That pins
  tau at the tuning set's minimum margin, so an all-correct tuning split still squelches correct
  confirm items (Qwen cells: tau*=3.5-6.7, coverage 0.81-0.92 with zero errors). It is boundary
  fitting, not conservatism. The pre-registered run is saved as
  `abstain_prereg_tiebreak_largest.txt`; the corrected run is the primary one. Both are reported.
  GATE A        combined confirm wrong rate <= 0.10 and coverage >= 0.50
  GATE B        (reported, not gated, n=8) synonym-slice wrong count and Wilson 95% CI
  GATE C        abstention active: tau* > 0 (the squelch actually engaged)

Splits, both requested:

  by sum    2-fold over the 12 sums. Tune on one half of the *seen* items (18), confirm on the
            other half of seen (18) + all 8 synonyms (26). Both folds reported; a threshold that
            works in one fold only is not evidence.
  by word   tune on the 3 seen classes (36 items), confirm on the 8 synonyms.

Also reported: AUC of margin as a correct/wrong classifier (Mann-Whitney, ties 0.5), globally and
within the upper-referent family (largest/greatest/biggest/maximum/highest). AUC 1.0 means the
meter separates; 0.5 means it carries no information; <0.5 means wrong answers are *louder*. And an
oracle threshold on the confirm split: the best achievable by any tau, not deployable, to show
whether a gate exists at all.

Predictions. Not blind: the per-word margin table was already visible when this was written, so P2
is a derived expectation, not an independent forecast.

  P1  Qwen cells: no errors; tau*=0; abstention unnecessary.
  P2  Mistral chat: upper-family AUC <= 0.5 (wrong upper referents are at least as confident as
      correct ones), so margin is a lock indicator, not a correctness indicator.
  P3  A tau tuned on seen sums does not protect the synonym slice in Mistral chat.

    python llm/tools/frame_pick_abstain.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONTENT = REPO / "demos" / "geometric-downcast" / "content" / "pick-pipeline"

CELLS = ["qwen25-1.5b-instruct", "qwen25-1.5b-instruct_chat",
         "qwen25-7b-instruct", "qwen25-7b-instruct_chat",
         "mistral-7b-v02", "mistral-7b-v02_chat"]
UPPER = {"largest", "greatest", "biggest", "maximum", "highest"}

TUNE_MAX_WRONG = 1
CONFIRM_MAX_WRONG = 0.10
CONFIRM_MIN_COVERAGE = 0.50


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt((p * (1 - p) / n + z * z / (4 * n * n))) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(cell: str) -> list[dict]:
    d = json.loads((CONTENT / f"pick_pipeline_{cell}.json").read_text())
    items = []
    for r in d["items"]:
        items.append({"S": r["S"], "w": r["w"], "syn": bool(r["syn"]),
                      "margin": float(r["pick_forced"]["margin"]),
                      "ok": bool(r["pick_forced"]["ok"])})
    return items


def sweep(items: list[dict]) -> list[dict]:
    taus = sorted({it["margin"] for it in items}, reverse=True)
    grid = [float("inf")] + taus + [0.0]
    rows = []
    for tau in grid:
        acc = [it for it in items if it["margin"] >= tau]
        wrong = sum(1 for it in acc if not it["ok"])
        rows.append({"tau": tau, "n": len(acc),
                     "coverage": len(acc) / len(items) if items else 0.0,
                     "wrong": wrong,
                     "wrong_rate": wrong / len(acc) if acc else 0.0})
    return rows


def choose(rows: list[dict], max_wrong: int, tie_break: str) -> dict | None:
    ok = [r for r in rows if r["wrong"] <= max_wrong]
    if not ok:
        return None
    if tie_break == "largest":
        return max(ok, key=lambda r: (r["coverage"], r["tau"]))
    return min(ok, key=lambda r: r["tau"])


def at(items: list[dict], tau: float) -> dict:
    acc = [it for it in items if it["margin"] >= tau]
    wrong = sum(1 for it in acc if not it["ok"])
    lo, hi = wilson(wrong, len(acc))
    return {"n": len(acc), "total": len(items),
            "coverage": len(acc) / len(items) if items else 0.0,
            "wrong": wrong, "wrong_rate": wrong / len(acc) if acc else 0.0,
            "wrong_ci": [round(float(lo), 3), round(float(hi), 3)]}


def auc(items: list[dict]) -> float | None:
    pos = [it["margin"] for it in items if it["ok"]]
    neg = [it["margin"] for it in items if not it["ok"]]
    if not pos or not neg:
        return None
    wins = 0.0
    for a in pos:
        for b in neg:
            wins += 1.0 if a > b else 0.5 if a == b else 0.0
    return wins / (len(pos) * len(neg))


def fmt_tau(tau: float) -> str:
    return "inf" if np.isinf(tau) else f"{tau:.3f}"


def margin_stats(items: list[dict]) -> dict:
    ok = [it["margin"] for it in items if it["ok"]]
    bad = [it["margin"] for it in items if not it["ok"]]

    def q(v: list[float]) -> dict | None:
        if not v:
            return None
        return {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)}

    return {"correct": q(ok), "wrong": q(bad)}


def run_cell(cell: str, tie_break: str) -> dict:
    items = load(cell)
    seen = [it for it in items if not it["syn"]]
    syn = [it for it in items if it["syn"]]
    upper = [it for it in items if it["w"] in UPPER]
    sums = sorted({it["S"] for it in seen})
    folds = {0: sums[0::2], 1: sums[1::2]}

    out = {"cell": cell,
           "auc_all": auc(items),
           "auc_upper": auc(upper),
           "upper_margins": margin_stats(upper),
           "splits": []}

    for k, tune_sums in folds.items():
        tune = [it for it in seen if it["S"] in tune_sums]
        conf_seen = [it for it in seen if it["S"] not in tune_sums]
        conf = conf_seen + syn
        rows = sweep(tune)
        best = choose(rows, TUNE_MAX_WRONG, tie_break)
        tau = best["tau"] if best else float("inf")
        entry = {"split": f"by-sum fold {k}",
                 "tune_sums": tune_sums,
                 "tune": at(tune, tau),
                 "tau": tau,
                 "confirm_seen": at(conf_seen, tau),
                 "confirm_syn": at(syn, tau),
                 "confirm_combined": at(conf, tau),
                 "abstention_active": bool(tau > 0),
                 "oracle_confirm": _oracle(conf),
                 "curve_tune": _compact(rows)}
        entry["gateA"] = (entry["confirm_combined"]["wrong_rate"] <= CONFIRM_MAX_WRONG
                          and entry["confirm_combined"]["coverage"] >= CONFIRM_MIN_COVERAGE)
        out["splits"].append(entry)

    # by word: tune on the three seen classes, confirm on synonyms
    rows = sweep(seen)
    best = choose(rows, TUNE_MAX_WRONG, tie_break)
    tau = best["tau"] if best else float("inf")
    entry = {"split": "by-word (seen -> synonyms)",
             "tau": tau,
             "tune": at(seen, tau),
             "confirm_syn": at(syn, tau),
             "confirm_combined": at(syn, tau),
             "abstention_active": bool(tau > 0),
             "oracle_confirm": _oracle(syn),
             "curve_tune": _compact(rows)}
    entry["gateA"] = (entry["confirm_syn"]["wrong_rate"] <= CONFIRM_MAX_WRONG
                      and entry["confirm_syn"]["coverage"] >= CONFIRM_MIN_COVERAGE)
    out["splits"].append(entry)
    return out


def _oracle(items: list[dict]) -> dict:
    """Best any tau can do on this set at coverage >= 0.50 (not deployable)."""
    best = None
    for r in sweep(items):
        if r["coverage"] >= CONFIRM_MIN_COVERAGE and r["n"]:
            if best is None or (r["wrong_rate"], -r["coverage"]) < (best["wrong_rate"],
                                                                  -best["coverage"]):
                best = r
    return {"tau": best["tau"], "n": best["n"], "coverage": best["coverage"],
            "wrong": best["wrong"], "wrong_rate": best["wrong_rate"]} if best else {}


def _compact(rows: list[dict], keep: int = 5) -> list[dict]:
    """Curve points at coverage deciles, for a readable trace (full curve lives in the JSON)."""
    picked = []
    for target in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        cand = [r for r in rows if abs(r["coverage"] - target) < 1e-9]
        if cand:
            r = cand[0]
            picked.append({"tau": r["tau"], "coverage": round(r["coverage"], 3),
                           "wrong_rate": round(r["wrong_rate"], 3), "n": r["n"]})
    return picked[:keep]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tie-break", choices=["smallest", "largest"], default="smallest",
                    help="smallest = raise the squelch only as far as the budget requires "
                         "(primary); largest = the first-pass boundary-fitting rule (kept for "
                         "the record)")
    ap.add_argument("--out", default=str(REPO / "target" / "pick-abstain"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    results = [run_cell(c, a.tie_break) for c in CELLS]
    fname = ("abstain_summary.json" if a.tie_break == "smallest"
             else "abstain_summary_prereg_largest.json")
    (out / fname).write_text(json.dumps(results, indent=2))

    print(f"== abstention sweep :: margin as squelch :: tie-break={a.tie_break} ==", flush=True)
    print("rule: max coverage s.t. <=%d wrong on tuning; gate A combined wrong<=%.2f "
          "and coverage>=%.2f\n" % (TUNE_MAX_WRONG, CONFIRM_MAX_WRONG, CONFIRM_MIN_COVERAGE),
          flush=True)
    for r in results:
        au = "n/a" if r["auc_all"] is None else f"{r['auc_all']:.2f}"
        up = "n/a" if r["auc_upper"] is None else f"{r['auc_upper']:.2f}"
        print(f"[{r['cell']}]  AUC all={au}  upper-family={up}", flush=True)
        um = r["upper_margins"]
        if um["wrong"]:
            c, w = um["correct"], um["wrong"]
            cs = f"{c['min']:.2f}/{c['median']:.2f}/{c['max']:.2f}" if c else "n/a"
            ws = f"{w['min']:.2f}/{w['median']:.2f}/{w['max']:.2f}"
            print(f"  upper margins min/med/max: correct {cs}  wrong {ws}", flush=True)
        for s in r["splits"]:
            c = s["confirm_combined"]; y = s["confirm_syn"]
            orc = s["oracle_confirm"]
            print(f"  {s['split']:<28} tau*={fmt_tau(s['tau']):>7} "
                  f"active={'yes' if s['abstention_active'] else 'no ':<3} "
                  f"| confirm {c['n']}/{c['total']} wrong={c['wrong']} "
                  f"({c['wrong_rate']:.2f}) | syn {y['n']}/{y['total']} "
                  f"wrong={y['wrong']} ({y['wrong_rate']:.2f}, CI {y['wrong_ci']}) "
                  f"| gateA={'PASS' if s['gateA'] else 'FAIL'} "
                  f"| oracle wrong={orc.get('wrong_rate', float('nan')):.2f}", flush=True)
        print(flush=True)
    print("wrote", out / fname, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
