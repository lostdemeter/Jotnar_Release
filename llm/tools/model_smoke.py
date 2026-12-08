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


GRADE_DIR = REPO / "llm" / "grading"


def _arch_family(arch):
    a = str(arch or "").lower()
    for fam in ("qwen2", "mistral", "llama"):
        if fam in a:
            return fam
    return a


def select_grade(work, man=None):
    """Pick the unique profile whose match block fits the manifest."""
    man = man or json.load(open(Path(work) / "manifest.json"))
    hits = []
    for p in sorted(GRADE_DIR.glob("*.json")):
        try:
            g = json.loads(p.read_text())
        except Exception:
            continue
        match = g.get("match") or {}
        if not match:
            continue
        ok = True
        for k, v in match.items():
            got = man.get(k)
            if k == "arch":
                got = _arch_family(got)
            if got != v:
                ok = False
                break
        if ok:
            hits.append((p, g))
    if len(hits) == 1:
        return hits[0][0], hits[0][1], None
    if not hits:
        return None, None, "no grading profile matches this manifest"
    return None, None, "ambiguous grading profiles: " + ", ".join(
        p.stem for p, _ in hits)


def load_grade(path):
    """A grading profile: prompts with expected substrings, hard or soft."""
    g = json.loads(Path(path).read_text())
    prompts = g.get("prompts") or []
    expect, hard = {}, {}
    for p in prompts:
        if "expect" in p:
            expect[p["prompt"]] = p["expect"]
            hard[p["prompt"]] = not bool(p.get("soft"))
    return g, prompts, expect, hard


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


def _free_vram_gb():
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.mem_get_info()[0] / 1e9
    except Exception:
        pass
    return None


def _est_vram_gb(work):
    """Rough resident footprint: the stream files the runtime loads."""
    for d in ("decode_io", "model_f16_io"):
        files = [p for p in (work / d).glob("*")
                 if p.suffix in (".f16", ".f32")]
        if files:
            return sum(p.stat().st_size for p in files) / 1e9
    return None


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


def smoke(work, snapshot, target="hip", tmax=None, n=None, fused=False,
          expect=None, paths=False, prompts=None, grade="auto"):
    work = Path(work)
    snapshot = Path(snapshot)

    man_path = work / "manifest.json"
    if not man_path.exists():
        return {"work": str(work), "n": n, "ok": False, "prompts": [],
                "reason": "no manifest.json; run model_build first"}
    man = json.load(open(man_path))
    tmax = int(man.get("tmax", tmax or 4096))

    grade_meta = None
    grade_reason = None
    want = dict(expect or {})
    hard = {}
    if grade == "auto":
        gpath, g, why = select_grade(work, man)
        if gpath is None:
            grade_reason = why
            grade = None
        else:
            grade = str(gpath)
    elif grade in ("", "none", "off"):
        grade = None
    if grade:
        g, gprompts, gexpect, ghard = load_grade(grade)
        grade_meta = {"name": g.get("name"), "path": str(grade)}
        if gprompts:
            prompts = gprompts
        want = {**gexpect, **want}
        hard = ghard
        n = n or g.get("n")
    n = int(n or 24)

    rec = {"work": str(work), "n": n, "ok": False, "prompts": []}
    if grade_reason:
        rec["grade_reason"] = grade_reason

    need = _est_vram_gb(work)
    free = _free_vram_gb()
    if need and free is not None and free < need * 1.05 + 1.0:
        rec = {"work": str(work), "ok": False, "prompts": [], "n": n,
               "reason": (f"insufficient VRAM: {free:.1f} GB free, need "
                          f"~{need:.1f} GB; stop the resident backend or "
                          "use a smaller target"),
               "vram": {"free_gb": round(free, 1),
                        "need_gb": round(need, 1)}}
        if grade_reason:
            rec["grade_reason"] = grade_reason
        return rec

    env = sm.base_env(tmax, target, work, snapshot, fused)
    os.environ.update(env)

    sys.path.insert(0, str(REPO / "llm" / "runtime"))
    from jotnar_backend import JotnarBackend
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    specs = prompts or prompts_from_plan(work) or default_prompts()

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
            is_hard = hard.get(spec["prompt"], True)
            soft_fail = bool(exp is not None and not exp_ok and not is_hard)
            ok = ok and det and nonempty
            if exp is not None and not exp_ok and is_hard:
                ok = False
            if first_ids is None:
                first_ids = list(ids1)
            rec["prompts"].append({
                "kind": spec.get("kind"), "prompt": spec["prompt"],
                "chat": bool(spec.get("chat")),
                "ids": ids1, "text": out,
                "deterministic": det, "nonempty": nonempty,
                "expect": exp, "expect_ok": exp_ok,
                "hard": is_hard, "soft_fail": soft_fail,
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

    rec["graded"] = grade_meta is not None
    if grade_meta:
        rec["grade_reason"] = None
        rec["grade"] = grade_meta
        rec["soft_failures"] = [p["prompt"] for p in rec["prompts"]
                                if p["soft_fail"]]
    rec["ok"] = bool(ok)
    if not ok:
        rec["reason"] = ("a hard smoke check failed" if grade_meta
                         else "a smoke check failed")
    return rec


def _summary(rec):
    print(f"work    {rec['work']}")
    if rec.get("grade"):
        print(f"grade   {rec['grade'].get('name')} ({rec['grade'].get('path')})")
    elif rec.get("grade_reason"):
        print(f"grade   none ({rec['grade_reason']})")
    if not rec["prompts"] and rec.get("reason"):
        print(f"result  {rec['reason']}")
        return
    print(f"warmup  {rec['warmup_s']}s  hidden={rec['hidden']} "
          f"vocab={rec['vocab']} layers={rec['layers']}")
    for row in rec["prompts"]:
        print(f"  [{row['kind']}] {row['prompt']!r}")
        print(f"    -> {row['text']!r}")
        print(f"    det={row['deterministic']} nonempty={row['nonempty']} "
              f"expect={row['expect']!r} pass={row['expect_ok']} "
              f"{'hard' if row.get('hard', True) else 'soft'}")
    if rec.get("paths"):
        p = rec["paths"]
        print(f"  paths: prefill={p['prefill_first']} "
              f"decode={p['decode_first']} agree={p['agree']}")
    if rec.get("soft_failures"):
        print("soft    " + ", ".join(repr(x) for x in rec["soft_failures"]))
    print(f"result  {'ok' if rec['ok'] else 'FAILED'}"
          + (f"  ({rec['reason']})" if not rec["ok"] else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work")
    ap.add_argument("--snap", required=True)
    ap.add_argument("--target", choices=("hip", "cuda"), default="hip")
    ap.add_argument("--tmax", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--fused-layer", action="store_true")
    ap.add_argument("--paths", action="store_true",
                    help="compare prefill vs token-by-token next token")
    ap.add_argument("--expect", default="",
                    help='JSON map of prompt -> expected substring')
    ap.add_argument("--grade", default="auto",
                    help="grading profile JSON, 'auto' (default), or 'none'")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    expect = json.loads(a.expect) if a.expect else None
    rec = smoke(a.work, a.snap, target=a.target, tmax=a.tmax, n=a.n,
                fused=a.fused_layer, expect=expect, paths=a.paths,
                grade=a.grade)
    if a.json:
        print(json.dumps(rec, indent=1))
    else:
        _summary(rec)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
