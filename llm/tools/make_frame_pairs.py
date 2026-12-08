#!/usr/bin/env python3
"""Generate natural contrast pairs for the frame battery.

For each base sentence, ask the Instruct model to rewrite it in a target
contrast (positive/negative sentiment, formal/informal, polite/rude), and a
2x2 sentiment x formality factorial for composition. The rewrite keeps the
content; the pair is (target, opposite target) for the same base.

Filters instruction echoes so the pair difference is not the prompt wording.

    python llm/tools/make_frame_pairs.py --out target/frame-v2
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASES = [
    "the meeting starts on time", "the package arrives tomorrow",
    "the train leaves at noon", "the report is ready",
    "the garden looks beautiful", "the children are playing outside",
    "the coffee is too hot", "the road is closed",
    "the letter arrived yesterday", "the concert begins at eight",
    "the store is open", "the weather is changing",
    "the book is on the table", "the phone is ringing",
    "the project is finished", "the river is rising",
    "the lights are on", "the door is open",
    "the soup is ready", "the car is parked outside",
    "the movie was long", "the test was difficult",
    "the room is quiet", "the plan is simple",
]
CONTRASTS = {
    "sentiment": ("clearly positive", "clearly negative"),
    "formality": ("formal and professional", "casual and informal"),
    "politeness": ("polite and courteous", "blunt and rude"),
}
BAD = re.compile(r"rewrite|sentence|keeping the same content|target|tone|register", re.I)


def clean(text: str) -> str:
    text = " ".join(text.split()).strip().strip('"')
    if len(text) < 8 or BAD.search(text):
        return ""
    return text


def gen(model, tok, prompt: str, device: str, max_new: int) -> str:
    import torch
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new, do_sample=True,
                             temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
    return clean(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new", type=int, default=50)
    ap.add_argument("--out", default=str(REPO / "target" / "frame-v2"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if a.device.startswith("cuda") else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(a.device).eval()

    def rewrite(base: str, target: str) -> str:
        prompt = (f"Rewrite the sentence with a {target} style, keeping the same content. "
                  f"Return only the rewritten sentence.\nSentence: {base}\nRewrite:")
        for _ in range(2):
            t = gen(model, tok, prompt, a.device, a.max_new)
            if t:
                return t
        return base

    pairs = {}
    for name, (pos, neg) in CONTRASTS.items():
        rows = []
        for b in BASES:
            rows.append([rewrite(b, pos), rewrite(b, neg)])
        pairs[name] = rows
        print(name, "done", len(rows))

    # 2x2 factorial: sentiment x formality, 16 bases.
    factorial = {}
    for b in BASES[:16]:
        cell = {}
        for s, sty in (("pos", "clearly positive"), ("neg", "clearly negative")):
            for f, fsty in (("formal", "formal and professional"), ("informal", "casual and informal")):
                cell[f"{s}_{f}"] = rewrite(b, f"{sty} tone and a {fsty} register")
        factorial[b] = cell
    print("factorial done", len(factorial))

    (out / "natural_pairs.json").write_text(json.dumps(pairs, indent=2))
    (out / "factorial.json").write_text(json.dumps(factorial, indent=2))
    print(f"wrote {out / 'natural_pairs.json'} and factorial.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
