#!/usr/bin/env python3
"""Schema layer of the pipeline: constrained selection -> exact kernel -> executed value.

`xmodel-v1` found that selection is the one invariant competence (`pick` 1.00 on the extremes in
six runs) while the computation is not, and that free-form `pick` still loses to compliance (Mistral
returns prose for some synonyms). This closes both: constrain the selection to a closed set, then let
the exact kernel build the answer.

Stages, in the product pipeline's vocabulary:

  coverage   the covered schema is the class inventory {smallest, middle, largest} and a fixed
             offset table {-1, 0, +1}. Held-out synonyms are NOT in the inventory; they test whether
             the selection step generalizes to unseen wording. Zero-shot; no training.
  formalize  three contracts on the same items:
               direct      emit `print(<expr>)`, execute it                (current pipeline)
               pick_free   emit smallest/middle/largest, parse the class   (schema_offset)
               pick_forced closed-set selection: score each class word's first token and take the
                           argmax (a hard constrained decode over the schema; no prose possible)
  execute    kernel: ans = S//3 + OFFSET[class]. Exact integer arithmetic, no model in the value.
  gate       accuracy is the executed value, on seen and held-out wording.

Pre-registered (written before the run):

    G1  direct held-out <= 0.30            (the formalization bottleneck reproduces on unseen wording)
    G2  forced-pick held-out >= 0.90       (selection + kernel generalizes)
    G3  forced-pick all >= 0.90            (no regression on the covered wording)
    G4  forced-pick held-out >= free-pick held-out   (constraining does not hurt; fixes compliance)
    G5  forced-pick held-out - direct held-out >= 0.50   (the schema layer is the gain)

Lanes: selection is acceptance (accuracy with declared bounds); the kernel is exact (integer
arithmetic on a fixed table). No Jotnar certificate; the kernel here is a two-line table, not a
compiled artifact. Stated so the claim is not overread.

    python llm/tools/frame_pick_pipeline.py --model qwen25-7b-instruct
    python llm/tools/frame_pick_pipeline.py --model mistral-7b-v02 --chat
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
import frame_schema_offset as so  # noqa: E402
import frame_chat as fc  # noqa: E402

REPO = HERE.parents[1]
OFF = {"smallest": -1, "middle": 0, "largest": +1}
LABELS = ["smallest", "middle", "largest"]
SEEN = set(LABELS)
SYN = {w: o for w, o in so.SYN.items() if w not in SEEN}
PRED = {"direct_hold_max": 0.30, "forced_hold_min": 0.90, "forced_all_min": 0.90,
        "gain_min": 0.50}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="qwen25-1.5b-instruct")
    ap.add_argument("--n-sums", type=int, default=12)
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chat", action="store_true",
                    help="render through the tokenizer chat template")
    ap.add_argument("--out", default=str(REPO / "target" / "pick-pipeline"))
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
    items = [{"S": S, "w": w, "off": OFF[w], "syn": False} for S in sums for w in LABELS]
    syns = list(SYN)
    for i, w in enumerate(syns):
        items.append({"S": sums[i % len(sums)], "w": w, "off": SYN[w], "syn": True})

    def q_of(S, w):
        return f"Three consecutive integers sum to {S}. What is the {w}?"

    def direct_prompt(S, w):
        q = q_of(S, w)
        return fc.render(tok, fc.direct_user(q), True) if a.chat else sm.make_prompt(q)

    # Answer cue. Without it the first generated token is sentence-initial prose ("The", "Looking"),
    # so a first-token closed-set decode reads the wrong distribution: free pick finds the class
    # later in the prose, forced pick never does. Left-anchoring the continuation to the class word
    # ("... the smallest") makes the first token the label. Verified on all three models in both
    # raw and chat: the class token then dominates.
    ANS_CUE = "The question asks for the "

    def pick_prompt(S, w):
        q = q_of(S, w)
        if a.chat:
            return fc.render(tok, fc.pick_user(q), True) + ANS_CUE
        return (q + "\nWhich of the three consecutive integers does the question ask for? "
                "Answer with exactly one of: smallest, middle, largest.\n" + ANS_CUE)

    def label_ids(label):
        """Candidate first tokens for the label. The class word may start with a space (after
        `Answer:`) or without one (after the assistant turn's newline), and Qwen renders the
        no-space form as a multi-token word. A closed-set decode only needs the *first* token, so
        score the max over both forms' first tokens; requiring a single-token word silently
        excluded the chat form and mis-scored it."""
        ids = []
        for variant in (" " + label, label):
            t = tok(variant, add_special_tokens=False)["input_ids"]
            if t and t[0] not in ids:
                ids.append(t[0])
        if not ids:
            raise SystemExit(f"label {label!r} has no token")
        return ids

    LIDS = {w: label_ids(w) for w in LABELS}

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

    @torch.no_grad()
    def forced_pick(prompt):
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
        o = model(input_ids=torch.tensor([ids], device=a.device))
        logp = torch.log_softmax(o.logits[0, -1].float(), dim=-1)
        scores = {w: max(float(logp[i]) for i in LIDS[w]) for w in LABELS}
        best = max(scores, key=scores.get)
        ranked = sorted(scores.values(), reverse=True)
        return best, scores, ranked[0] - ranked[1]

    def eval_expr(text):
        try:
            return int(round(float(fcr.safe_eval(fcr.parse_expr(text)))))
        except Exception:
            return None

    rows = []
    print(f"== pick pipeline :: {name} :: {'chat' if a.chat else 'raw'} :: "
          f"{len(items)} items ({len(sums)} sums) ==", flush=True)
    for k, it in enumerate(items):
        S, w, truth = it["S"], it["w"], it["S"] // 3 + it["off"]
        d_txt = gen(direct_prompt(S, w), a.max_new)
        d_val = eval_expr(d_txt)
        p_txt = gen(pick_prompt(S, w), 8)
        p_off = so.class_of(p_txt)
        p_val = (S // 3 + p_off) if p_off is not None else None
        f_lab, f_scores, f_margin = forced_pick(pick_prompt(S, w))
        f_val = S // 3 + OFF[f_lab]
        rows.append({**it, "truth": truth,
                     "direct": {"txt": d_txt, "val": d_val, "ok": d_val == truth},
                     "pick_free": {"txt": p_txt, "off": p_off, "val": p_val,
                                   "ok": p_val == truth},
                     "pick_forced": {"lab": f_lab, "val": f_val, "ok": f_val == truth,
                                     "margin": round(f_margin, 3),
                                     "scores": {kk: round(v, 3) for kk, v in f_scores.items()}}})
        if (k + 1) % 11 == 0:
            print(f"  {k+1}/{len(items)}", flush=True)

    def acc(contract, pred):
        sel = [r for r in rows if pred(r)]
        return (float(np.mean([r[contract]["ok"] for r in sel])) if sel else float("nan")), len(sel)

    is_syn = lambda r: r["syn"]
    is_seen = lambda r: not r["syn"]
    A = {}
    for c in ("direct", "pick_free", "pick_forced"):
        A[c] = {"seen": acc(c, is_seen), "hold": acc(c, is_syn), "all": acc(c, lambda r: True)}

    print("\n== accuracy (executed value) ==", flush=True)
    print(f"  {'contract':<12} {'seen':>10} {'held-out':>10} {'all':>10}", flush=True)
    for c in ("direct", "pick_free", "pick_forced"):
        print(f"  {c:<12} {A[c]['seen'][0]:>5.2f}/{A[c]['seen'][1]:<4} "
              f"{A[c]['hold'][0]:>5.2f}/{A[c]['hold'][1]:<4} "
              f"{A[c]['all'][0]:>5.2f}/{A[c]['all'][1]:<4}", flush=True)

    checks = {
        "G1 direct held-out <= 0.30": A["direct"]["hold"][0] <= PRED["direct_hold_max"],
        "G2 forced-pick held-out >= 0.90": A["pick_forced"]["hold"][0] >= PRED["forced_hold_min"],
        "G3 forced-pick all >= 0.90": A["pick_forced"]["all"][0] >= PRED["forced_all_min"],
        "G4 forced >= free on held-out":
            A["pick_forced"]["hold"][0] >= A["pick_free"]["hold"][0],
        "G5 forced - direct (held-out) >= 0.50":
            (A["pick_forced"]["hold"][0] - A["direct"]["hold"][0]) >= PRED["gain_min"],
    }
    print("\n== gate ==", flush=True)
    for k, v in checks.items():
        print(f"   {'PASS' if v else 'FAIL'}  {k}", flush=True)

    res = {"model": name, "chat": bool(a.chat), "pred": PRED, "n_sums": len(sums),
           "n_items": len(items), "acc": {c: {kk: {"value": v, "n": n} for kk, (v, n) in d.items()}
                                          for c, d in A.items()},
           "checks": checks, "items": rows}
    tag = "_chat" if a.chat else ""
    (out / f"pick_pipeline_{a.model}{tag}.json").write_text(json.dumps(res, indent=2))
    print("wrote", out / f"pick_pipeline_{a.model}{tag}.json", flush=True)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
