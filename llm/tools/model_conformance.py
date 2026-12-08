#!/usr/bin/env python3
"""Token-level conformance: our backend vs HF on the same weights.

    from model_conformance import conformance
    rec = conformance("/work/dir", "/snapshot", tokens=8)

This is an instrument, not a certificate. It answers one question: given the
same prompt and the same weights, does our graph produce the same greedy
continuation as transformers?

It runs in two phases so the two models are never resident together:

  1. our Jotnar backend generates N tokens per prompt, then closes;
  2. transformers loads the same checkpoint and generates the same way;
  3. the token sequences are compared.

Limitation: the decode artifact exposes the argmax token, not the logits, so
this is token-level agreement, not a logit-difference test. It catches layout,
rope, bias, and scaling bugs (as it would have caught the Q/K and BOS bugs);
top-k logit agreement needs an artifact that exports the logits buffer.

CLI:

    python llm/tools/model_conformance.py WORK --snap SNAPSHOT
        [--tokens 8] [--device cpu|cuda] [--dtype bfloat16]
        [--min-agreement 1.0] [--prompts FILE] [--json]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import setup_model as sm

DEFAULT_PROMPTS = [
    "The capital of France is",
    "The quick brown fox jumps over",
    "1, 2, 3, 4, 5,",
    "def fibonacci(n):",
]


def _load_prompts(path):
    if not path:
        return DEFAULT_PROMPTS
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("prompts") or []
    out = []
    for x in d:
        out.append(x["prompt"] if isinstance(x, dict) else str(x))
    return out or DEFAULT_PROMPTS


def _encode(tok, text):
    """Mirror JotnarBackend._encode: only add specials if the BOS is absent."""
    add = not (tok.bos_token and text.startswith(tok.bos_token))
    return tok(text, add_special_tokens=add)["input_ids"]


def conformance(work, snapshot, tokens=8, prompts=None, tmax=None,
                device="cpu", dtype="bfloat16", min_agreement=0.75,
                early_window=4):
    work = Path(work)
    snapshot = Path(snapshot)
    man = json.load(open(work / "manifest.json"))
    tmax = int(man.get("tmax", tmax or 4096))
    specs = list(prompts or DEFAULT_PROMPTS)

    env = sm.base_env(tmax, "hip", work, snapshot, False)
    os.environ.update(env)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    prompt_ids = [_encode(tok, p) for p in specs]

    t0 = time.time()
    # Phase 1: our backend.
    sys.path.insert(0, str(REPO / "llm" / "runtime"))
    from jotnar_backend import JotnarBackend
    ours = []
    b = JotnarBackend()
    warm = b.warmup_s
    try:
        for p in specs:
            ours.append(b.generate_tokens(p, n=tokens, tok=tok,
                                          stop_ids=[tok.eos_token_id]))
    finally:
        b.close()

    # Phase 2: transformers, after our backend is gone.
    import torch
    from transformers import AutoModelForCausalLM
    kwargs = {"dtype": getattr(torch, dtype), "low_cpu_mem_usage": True,
              "local_files_only": True}
    ggufs = sorted(snapshot.glob("*.gguf"))
    if ggufs:
        kwargs["gguf_file"] = ggufs[0].name
    model = AutoModelForCausalLM.from_pretrained(str(snapshot), **kwargs)
    model.eval()
    if device == "cuda" and torch.cuda.is_available():
        model.to("cuda")
    dev = next(model.parameters()).device
    hf = []
    with torch.no_grad():
        for ids0 in prompt_ids:
            inp = torch.tensor([ids0], device=dev)
            out = model.generate(inp, max_new_tokens=tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            hf.append(out[0][len(ids0):].tolist())
    try:
        model.to("cpu")
    except Exception:
        pass

    rows = []
    total = matched = 0
    exact = 0
    for spec, o, h in zip(specs, ours, hf):
        n = max(len(o), len(h))
        m = sum(1 for i in range(n)
                if i < len(o) and i < len(h) and o[i] == h[i])
        fd = next((i for i in range(n)
                   if i >= len(o) or i >= len(h) or o[i] != h[i]), None)
        total += n
        matched += m
        exact += (fd is None and len(o) == len(h))
        rows.append({
            "prompt": spec,
            "ours_ids": o,
            "hf_ids": h,
            "ours_text": tok.decode(o, skip_special_tokens=True),
            "hf_text": tok.decode(h, skip_special_tokens=True),
            "matched": m, "compared": n,
            "first_divergence": fd,
        })
    agreement = (matched / total) if total else 1.0
    first = sum(1 for o, h in zip(ours, hf)
                if o and h and o[0] == h[0])
    first_agreement = (first / len(rows)) if rows else 1.0
    early = min(early_window, tokens)
    early_ok = all(r["first_divergence"] is None
                   or r["first_divergence"] >= early for r in rows)
    return {
        "work": str(work), "snapshot": str(snapshot), "tokens": tokens,
        "warmup_s": round(warm, 1),
        "elapsed_s": round(time.time() - t0, 1),
        "agreement": round(agreement, 4),
        "exact_prompts": exact, "prompts": len(rows),
        "first_token_agreement": round(first_agreement, 4),
        "early_window": early,
        "early_ok": early_ok,
        "min_agreement": min_agreement,
        "ok": (first_agreement >= 1.0 and early_ok
               and agreement >= min_agreement),
        "note": "token-level agreement; the decode artifact exposes argmax, "
                "not logits",
        "rows": rows,
    }


def _summary(rec):
    print(f"work    {rec['work']}")
    print(f"snapshot {rec['snapshot']}")
    print(f"tokens  {rec['tokens']}  warmup {rec['warmup_s']}s  "
          f"elapsed {rec['elapsed_s']}s")
    for r in rec["rows"]:
        print(f"  {r['prompt']!r}")
        print(f"    ours {r['ours_text']!r}")
        print(f"    hf   {r['hf_text']!r}")
        print(f"    match {r['matched']}/{r['compared']}  "
              f"first_divergence={r['first_divergence']}")
    print(f"first-token {rec['first_token_agreement']}  "
          f"early<{rec['early_window']} {rec['early_ok']}  "
          f"agreement {rec['agreement']}  exact {rec['exact_prompts']}/"
          f"{rec['prompts']}  min {rec['min_agreement']}  "
          f"-> {'ok' if rec['ok'] else 'FAILED'}")
    print("note: " + rec["note"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work")
    ap.add_argument("--snap", required=True,
                    help="HF checkpoint (safetensors dir, or a dir with a .gguf)")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--prompts", default="", help="JSON list of prompts")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--min-agreement", type=float, default=0.75,
                    help="overall token agreement floor")
    ap.add_argument("--early-window", type=int, default=4,
                    help="no divergence allowed in the first N tokens")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rec = conformance(a.work, a.snap, tokens=a.tokens,
                      prompts=_load_prompts(a.prompts),
                      device=a.device, dtype=a.dtype,
                      min_agreement=a.min_agreement,
                      early_window=a.early_window)
    print(json.dumps(rec, indent=1) if a.json else "", end="")
    if not a.json:
        _summary(rec)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
