#!/usr/bin/env python3
"""Is the third antenna's negative-relation failure repairable by wording?

`pick-third-v1` found that the gloss realization (`pick-third-v1`) is a clean class reader on
Mistral-7B and TinyLlama-1.1B but misreads the *negative* relation on Qwen-1.5B at both sites
(-1 -> `middle`, 44/48 raw, 48/48 chat) while 0 and +1 are perfect. That asymmetry can mean two very
different things, and they have different consequences for L3:

  (i)  the relation is outside the model's competence at this wording -> a capability limit; the
       antenna cannot be deployed on this model and the gate must fall back to two antennas;
  (ii) the wording is parseable but ambiguous -> the antenna is repairable, and "which wording" is a
       design variable rather than a model property.

This sweeps negative-relation wordings on one model, at both sites, plus the positive relation as a
control. It does not re-run the gate; it measures the antenna only.

PRE-REGISTERED IN SOURCE BEFORE THE RUN.

  block   sums 210..243 step 3 (12 sums, same block as pick-third-v1; this measures the antenna, not
          a fresh estimate of the gate, so reusing the block is intended)
  labels  forced choice over smallest / middle / largest, same scorer and menu as the gate
  control +1 wording "greater than both of the others" (known 1.000 on Qwen-1.5B)

  negative wordings
    n1  less than both of the others                      (baseline; Qwen-1.5B fails)
    n2  less than each of the other two
    n3  smaller than the other two
    n4  the least of the three                            (lexical; tests whether the class is
                                                           reachable when the relation is dropped)
    n5  not greater than either of the other two

  P51  On Qwen-1.5B at the raw site, at least one *relational* paraphrase (n2, n3 or n5; n4 is the
       lexical control and is excluded) reaches >= 0.90. The failure is a wording ambiguity, not an
       absent concept.
       Falsification: every negative wording < 0.50 -> the negative relation is not in this model's
       competence at this size; the antenna is unusable there.
  P52  On TinyLlama-1.1B, n1 (baseline) is >= 0.90 at the raw site, consistent with the dev block
       (174-197), so the failure is not a small-model limit.
       Falsification: < 0.50 -> the dev-block success did not survive the graded block.
  P53  On Qwen-7B, n1 is >= 0.90 at the raw site, so the 1.5B failure is a within-family scale
       effect.
       Falsification: < 0.50 -> it is a Qwen-family property rather than a scale effect.
  P54  n4 ("the least of the three") >= 0.90 on every model: the class label is reachable without the
       relation, so a failure on n1 is about the relation, not about the class.
       Falsification: any model < 0.50 on n4.

  The positive control is expected 1.000 on all three models; if it is not, the sweep is invalid and
  is reported as such rather than interpreted.

  POST-HOC NOTE (added after the `pick-third-v1` gate run on block 210-243, before any run of this
  tool). That run showed every gloss misread to be a sub-nat top1-top2 tie over {smallest, middle}
  with `largest` last. The statistic is per cell, not per item: the minimum margin over a cell's 12
  items was 0.000 in each broken cell against >= 0.81 in every healthy one, and inside a broken cell
  the margin does not separate its own right from wrong items. So this tool records the margin per
  item and summarises per cell. The margin is NOT used in any prediction:
  P51-P54 and their thresholds are unchanged from commit a77423c. A margin-based verdict would be a
  separate pre-registration on a separate block, and is not made here.

Lanes: selection is acceptance; the kernel is exact. No certificate.

    python llm/tools/frame_pick_gloss_neg.py --model qwen25-1.5b-instruct --run-tag neg-sweep
    python llm/tools/frame_pick_gloss_neg.py --model tinyllama-1.1b --run-tag neg-sweep
    python llm/tools/frame_pick_gloss_neg.py --model qwen25-7b-instruct --run-tag neg-sweep
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_chat as fc  # noqa: E402

REPO = HERE.parents[1]
OFF = {"smallest": -1, "middle": 0, "largest": +1}
LABELS = ["smallest", "middle", "largest"]
ANS_CUE = "The question asks for the "
NEG = {
    "n1": "less than both of the others",
    "n2": "less than each of the other two",
    "n3": "smaller than the other two",
    "n4": "the least of the three",
    "n5": "not greater than either of the other two",
}
POS = "greater than both of the others"
EXPECT = {"neg": "smallest", "pos": "largest"}
PRED = {"P51_qwen15_at_least_one_neg": 0.90, "P52_tinyllama_n1": 0.90,
        "P53_qwen7_n1": 0.90, "P54_n4_all": 0.90, "control_min": 0.90}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(REPO / "target" / "pick-diversity"))
    ap.add_argument("--run-tag", default="")
    ap.add_argument("--sum-start", type=int, default=210)
    ap.add_argument("--sum-n", type=int, default=12)
    ap.add_argument("--sum-step", type=int, default=3)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = fsd.REGISTRY.get(a.model, a.model)
    SUMS = [a.sum_start + a.sum_step * i for i in range(a.sum_n)]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if not getattr(tok, "chat_template", None):
        raise SystemExit("no chat template; the two-site sweep needs both realizations")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(a.device).eval()

    def label_ids(label):
        ids = []
        for variant in (" " + label, label):
            t = tok(variant, add_special_tokens=False)["input_ids"]
            if t and t[0] not in ids:
                ids.append(t[0])
        return ids

    LIDS = {w: label_ids(w) for w in LABELS}

    def q_of(S, wording):
        return f"Three consecutive integers sum to {S}. What is the integer that is {wording}?"

    def raw_prompt(S, wording):
        return (q_of(S, wording) + "\nWhich of the three consecutive integers does the question ask "
                "for? Answer with exactly one of: smallest, middle, largest.\n" + ANS_CUE)

    def chat_prompt(S, wording):
        return fc.render(tok, fc.pick_user(q_of(S, wording)), True) + ANS_CUE

    @torch.no_grad()
    def forced(prompt):
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
        o = model(input_ids=torch.tensor([ids], device=a.device))
        logp = torch.log_softmax(o.logits[0, -1].float(), dim=-1)
        scores = {w: max(float(logp[i]) for i in LIDS[w]) for w in LABELS}
        order = sorted(scores, key=scores.get, reverse=True)
        # margin = top1 - top2. `pick-third-v1` (block 210-243) found every gloss misread to be a
        # sub-nat tie while every correct cell sat >= 0.8 nats above it, so the margin, not the
        # label, is the regime indicator. Recorded here as a diagnostic; no prediction uses it.
        return order[0], scores[order[0]] - scores[order[1]], order

    cases = [(f"{k}", v, "neg") for k, v in NEG.items()] + [("pos", POS, "pos")]
    rows = []
    print(f"== gloss negativity sweep :: {name} :: sums {SUMS[0]}..{SUMS[-1]} ==", flush=True)
    for cid, wording, kind in cases:
        exp = EXPECT[kind]
        rec = {"case": cid, "kind": kind, "wording": wording, "expect": exp, "sites": {}}
        for site, fn in (("raw", raw_prompt), ("chat", chat_prompt)):
            outs = [forced(fn(S, wording)) for S in SUMS]
            labs = [lab for lab, _, _ in outs]
            margins = [m for _, m, _ in outs]
            ok = sum(1 for lab in labs if lab == exp)
            rec["sites"][site] = {
                "acc": ok / len(SUMS), "ok": ok, "n": len(SUMS),
                "emitted": dict(collections.Counter(labs)),
                "margin_min": min(margins),
                "margin_median": sorted(margins)[len(margins) // 2],
                "n_flat": sum(1 for m in margins if m < 0.5),
                # in every `pick-third-v1` flat cell the top-2 were {smallest, middle} and
                # `largest` was last; count that shape so probe 2 can confirm or break it.
                "largest_last": sum(1 for _, _, order in outs if order[-1] == "largest"),
            }
        rows.append(rec)
        print(f"  {cid:>3s} {kind} '{wording}': raw {rec['sites']['raw']['acc']:.3f} "
              f"chat {rec['sites']['chat']['acc']:.3f} "
              f"| raw margin min {rec['sites']['raw']['margin_min']:.2f} "
              f"flat {rec['sites']['raw']['n_flat']}/{len(SUMS)} "
              f"emits {rec['sites']['raw']['emitted']}", flush=True)

    by = {r["case"]: r for r in rows}
    raw = {k: v["sites"]["raw"]["acc"] for k, v in by.items()}
    chat = {k: v["sites"]["chat"]["acc"] for k, v in by.items()}
    fam = name.split("-")[0].lower()

    checks = {}
    if "qwen" in fam:
        if "1.5b" in name.lower():
            checks["P51 some relational neg (n2,n3,n5) raw >= 0.90"] = max(
                raw[k] for k in ("n2", "n3", "n5")) >= 0.90
        if "7b" in name.lower():
            checks["P53 n1 raw >= 0.90"] = raw["n1"] >= 0.90
    if "tinyllama" in fam:
        checks["P52 n1 raw >= 0.90"] = raw["n1"] >= 0.90
    checks["P54 n4 raw >= 0.90"] = raw["n4"] >= 0.90
    checks["control pos raw >= 0.90"] = raw["pos"] >= 0.90
    checks["control pos chat >= 0.90"] = chat["pos"] >= 0.90

    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    print("\n== diagnostic (not gated): flat raw cells ==", flush=True)
    for r in rows:
        s = r["sites"]["raw"]
        flag = "FLAT" if s["n_flat"] >= len(SUMS) // 2 else "    "
        print(f"   {flag} {r['case']:>3s} '{r['wording']}': margin min {s['margin_min']:.2f} "
              f"med {s['margin_median']:.2f} flat {s['n_flat']}/{len(SUMS)} "
              f"largest-last {s['largest_last']}/{len(SUMS)} emits {s['emitted']}", flush=True)

    res = {"model": name, "sums": SUMS, "neg": NEG, "pos": POS, "pred": PRED,
           "checks": checks, "rows": rows}
    stem = f"gloss_neg_{a.model}" + (f"_{a.run_tag}" if a.run_tag else "")
    path = out / f"{stem}.json"
    path.write_text(json.dumps(res, indent=2))
    print("\nwrote", path, flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
