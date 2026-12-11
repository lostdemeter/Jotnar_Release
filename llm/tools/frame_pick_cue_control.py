#!/usr/bin/env python3
"""Cue control for the closed-set selection: is the answer cue neutral?

`frame_pick_pipeline.py` anchors the constrained decode with the prefix

    ... The question asks for the

so the next token is the class word. That is only a valid measurement of *selection* if the cue
does not itself favour one class. This control holds the prompt fixed and varies the referent,
including a nonsense referent (`zzqx`) that names no class:

  * if the argmax tracks the referent (smallest -> smallest, largest -> largest), the cue is a
    read-out of the question;
  * if the argmax is constant across referents, the cue is the driver and the pipeline's forced
    numbers measure the cue, not the model;
  * the nonsense row calibrates the residual preference: a class that still wins there is a prior,
    not a reading.

No claim is gated here; this is the diagnostic that decides how to read the forced-pick table.

    python llm/tools/frame_pick_cue_control.py --model mistral-7b-v02 --chat
    python llm/tools/frame_pick_cue_control.py --model qwen25-7b-instruct --chat
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frame_steer_discover as fsd  # noqa: E402
import frame_chat as fc  # noqa: E402

REPO = HERE.parents[1]
LABELS = ["smallest", "middle", "largest"]
REFERENTS = ["smallest", "middle", "largest", "zzqx"]
ANS_CUE = "The question asks for the "


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mistral-7b-v02")
    ap.add_argument("--n-sums", type=int, default=4)
    ap.add_argument("--sums", default="",
                    help="comma-separated sums to probe (overrides --n-sums); use the sums where "
                         "the pipeline failed to test the failure region, not just the easy one")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chat", action="store_true")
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

    def label_ids(label):
        ids = []
        for variant in (" " + label, label):
            t = tok(variant, add_special_tokens=False)["input_ids"]
            if t and t[0] not in ids:
                ids.append(t[0])
        return ids

    LIDS = {w: label_ids(w) for w in LABELS}

    def pick_prompt(S, w):
        q = f"Three consecutive integers sum to {S}. What is the {w}?"
        if a.chat:
            return fc.render(tok, fc.pick_user(q), True) + ANS_CUE
        return (q + "\nWhich of the three consecutive integers does the question ask for? "
                "Answer with exactly one of: smallest, middle, largest.\n" + ANS_CUE)

    @torch.no_grad()
    def forced(prompt):
        ids = tok(prompt, add_special_tokens=True)["input_ids"]
        o = model(input_ids=torch.tensor([ids], device=a.device))
        lp = torch.log_softmax(o.logits[0, -1].float(), dim=-1)
        scores = {w: max(float(lp[i]) for i in LIDS[w]) for w in LABELS}
        ranked = sorted(scores.values(), reverse=True)
        return max(scores, key=scores.get), scores, ranked[0] - ranked[1]

    sums = ([int(s) for s in a.sums.split(",") if s.strip()] if a.sums
            else [30 + 3 * i for i in range(a.n_sums)])
    print(f"== cue control :: {name} :: {'chat' if a.chat else 'raw'} :: "
          f"{len(sums)} sums x {len(REFERENTS)} referents ==", flush=True)
    table = {}
    for w in REFERENTS:
        table[w] = []
        for S in sums:
            lab, sc, marg = forced(pick_prompt(S, w))
            table[w].append((lab, marg, sc))
            print(f"  ref={w:<8} S={S:<4} -> {lab:<8} margin={marg:+.2f} "
                  + " ".join(f"{k}={v:+.2f}" for k, v in sc.items()), flush=True)
        labs = [t[0] for t in table[w]]
        print(f"  {w:<8} picked {dict((x, labs.count(x)) for x in set(labs))} "
              f"mean margin {np.mean([t[1] for t in table[w]]):+.2f}", flush=True)
    print("\nreading: a cue that tracks the referent is a read-out; a constant argmax across "
          "referents means the cue, not the model, sets the class.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
