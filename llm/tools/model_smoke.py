#!/usr/bin/env python3
"""Warm up a built work dir and run the objective smoke checks.

    from model_smoke import smoke
    rec = smoke("/work/dir", "/tokenizer/snapshot")

Fourth stage of the plan pipeline (probe -> convert -> build -> smoke). It
does not certify anything; it answers "does this build behave like a model?"
with checks that need no reference weights:

  - warmup completes;
  - each prompt produces tokens;
  - the same prompt decoded twice gives identical ids (determinism);
  - optional expected substrings supplied by --expect or the plan's smoke
    list;
  - optional --paths: the first prompt's next token agrees between the
    batched-prefill path and a fresh token-by-token path.

The prompts and any expectations come from <work>/plan.json (written by
model_convert) when present, so the plan stays the single source.

CLI:

    python llm/tools/model_smoke.py WORK --snap SNAP [--n 24] [--paths]
        [--expect '{"The capital of Japan is": "Tokyo"}'] [--target hip]
        [--tmax N] [--fused-layer] [--json]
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

PREFILL_KEYS = ("JOTNAR_PREFILL", "JOTNAR_PREFILL_1024",
                "JOTNAR_PREFILL_IO_1024", "JOTNAR_PREFILL_IO_2048")


def default_prompts():
    return [
        {"kind": "position-sensitive", "prompt": "The capital of Japan is"},
        {"kind": "arithmetic", "chat": True,
         "prompt": "What is 17 + 25? Answer with the number only."},
        {"kind": "continuation",
         "prompt": "The alphabet begins with A, B, C, D,"},
    ]


def prompts_from_plan(work):
    p = Path(work) / "plan.json"
    if not p.exists():
        return None
    try:
        return (json.load(open(p)).get("plan") or {}).get("smoke") or None
    except Exception:
        return None


def _tokenize(tok, spec):
    text = spec["prompt"]
    if spec.get("chat"):
        try:
            text = tok.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False,
                add_generation_prompt=True)
        except Exception:
            pass
    return text


def _match(text, want):
    """Expected value is a substring, so a chat preamble does not fail it."""
    return want.strip().lower() in text.lower()


def _decode_only_first(text, tok, want_n=1):
    """Fresh backend with the batched-prefill dirs removed."""
    from jotnar_backend import JotnarBackend
    saved = {k: os.environ.pop(k, None) for k in PREFILL_KEYS}
    b = None
    try:
        b = JotnarBackend()
        out = b.generate_tokens(text, n=want_n, tok=tok,
                               stop_ids=[tok.eos_token_id])
    finally:
        if b is not None:
            b.close()
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    return out[0] if out else None


def smoke(work, snapshot, target="hip", tmax=None, n=24, fused=False,
          expect=None, paths=False, prompts=None):
    work = Path(work)
    snapshot = Path(snapshot)
    rec = {"work": str(work), "n": n, "ok": False, "prompts": []}

    man_path = work / "manifest.json"
    if not man_path.exists():
        rec["reason"] = "no manifest.json; run model_build first"
        return rec
    man = json.load(open(man_path))
    tmax = int(man.get("tmax", tmax or 4096))

    env = sm.base_env(tmax, target, work, snapshot, fused)
    os.environ.update(env)

    sys.path.insert(0, str(REPO / "llm" / "runtime"))
    from jotnar_backend import JotnarBackend
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    specs = prompts or prompts_from_plan(work) or default_prompts()
    want = dict(expect or {})

    t0 = time.time()
    b = JotnarBackend()
    rec["warmup_s"] = round(b.warmup_s, 1)
    rec["hidden"] = b.hidden
    rec["vocab"] = b.vocab
    rec["layers"] = b.layers
    ok = True
    first_ids = None
    try:
        for spec in specs:
            text = _tokenize(tok, spec)
            g0 = time.time()
            ids1 = b.generate_tokens(text, n=n, tok=tok,
                                     stop_ids=[tok.eos_token_id])
            ids2 = b.generate_tokens(text, n=n, tok=tok,
                                     stop_ids=[tok.eos_token_id])
            gen_s = round(time.time() - g0, 2)
            out = tok.decode(ids1, skip_special_tokens=True)
            det = ids1 == ids2
            nonempty = bool(ids1)
            exp = want.get(spec["prompt"], spec.get("expect"))
            exp_ok = True if exp is None else _match(out, exp)
            ok = ok and det and nonempty and exp_ok
            if first_ids is None:
                first_ids = list(ids1)
            rec["prompts"].append({
                "kind": spec.get("kind"), "prompt": spec["prompt"],
                "chat": bool(spec.get("chat")),
                "ids": ids1, "text": out,
                "deterministic": det, "nonempty": nonempty,
                "expect": exp, "expect_ok": exp_ok,
                "gen_s": gen_s,
            })
    finally:
        b.close()
    rec["elapsed_s"] = round(time.time() - t0, 1)

    if paths and rec["prompts"]:
        text = _tokenize(tok, specs[0])
        d0 = _decode_only_first(text, tok)
        rec["paths"] = {"prefill_first": first_ids[:1] if first_ids else None,
                        "decode_first": d0,
                        "agree": bool(first_ids) and d0 == first_ids[0]}
        ok = ok and rec["paths"]["agree"]

    rec["ok"] = bool(ok)
    if not ok:
        rec["reason"] = "a smoke check failed"
    return rec


def _summary(rec):
    print(f"work    {rec['work']}")
    if not rec["prompts"] and rec.get("reason"):
        print(f"result  {rec['reason']}")
        return
    print(f"warmup  {rec['warmup_s']}s  hidden={rec['hidden']} "
          f"vocab={rec['vocab']} layers={rec['layers']}")
    for row in rec["prompts"]:
        print(f"  [{row['kind']}] {row['prompt']!r}")
        print(f"    -> {row['text']!r}")
        print(f"    det={row['deterministic']} nonempty={row['nonempty']} "
              f"expect={row['expect']!r} pass={row['expect_ok']}")
    if rec.get("paths"):
        p = rec["paths"]
        print(f"  paths: prefill={p['prefill_first']} "
              f"decode={p['decode_first']} agree={p['agree']}")
    print(f"result  {'ok' if rec['ok'] else 'FAILED'}"
          + (f"  ({rec['reason']})" if not rec["ok"] else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work")
    ap.add_argument("--snap", required=True)
    ap.add_argument("--target", choices=("hip", "cuda"), default="hip")
    ap.add_argument("--tmax", type=int, default=None)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--fused-layer", action="store_true")
    ap.add_argument("--paths", action="store_true",
                    help="compare prefill vs token-by-token next token")
    ap.add_argument("--expect", default="",
                    help='JSON map of prompt -> expected substring')
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    expect = json.loads(a.expect) if a.expect else None
    rec = smoke(a.work, a.snap, target=a.target, tmax=a.tmax, n=a.n,
                fused=a.fused_layer, expect=expect, paths=a.paths)
    if a.json:
        print(json.dumps(rec, indent=1))
    else:
        _summary(rec)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
