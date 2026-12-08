#!/usr/bin/env python3
"""Logit-level conformance: our prefill graph vs transformers, same weights.

    from model_logits import logits_conformance
    rec = logits_conformance("/work/dir", "/snapshot", prompts=["..."])

Unlike model_conformance (token agreement via argmax), this serves the LOGITS
stream from a prefill artifact as f32 and compares the *distribution* at the
last prompt position: top-1/top-k, max/mean absolute difference, and
KL(HF || ours).

Artifact: it derives <work>/listings/logits<S>.asm from the normal prefill
listing by serving LOGITS instead of P_TOK and dropping gemm_f16_out (so the
logits are f32), then builds it once into <work>/runs/agent-logits<S>.

Runtime: it starts the decode artifact (which exports the weights over IPC),
sends one warm frame, then starts the logits prefill and sends the prompt
frame. Both are closed before transformers loads.

CLI:

    python llm/tools/model_logits.py WORK --snap SNAPSHOT
        [--prompts FILE] [--topk 5] [--device cpu|cuda]
        [--dtype float32|bfloat16] [--max-abs 0.02] [--max-kl 0.01]
        [--rebuild] [--json]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "llm" / "gen"))
import setup_model as sm
from model_build import jotnar_bin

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
    return [(x["prompt"] if isinstance(x, dict) else str(x)) for x in d] \
        or DEFAULT_PROMPTS


def _encode(tok, text):
    add = not (tok.bos_token and text.startswith(tok.bos_token))
    return tok(text, add_special_tokens=add)["input_ids"]


def ensure_artifact(work, S=1024, target="hip", rebuild=False):
    """Build the f32-LOGITS prefill artifact from the normal prefill listing."""
    work = Path(work)
    src = work / "listings" / f"prefill{S}.asm"
    shapes = work / "listings" / f"prefill{S}_shapes.json"
    if not src.exists():
        raise SystemExit(f"missing {src}; run model_build first")
    dst = work / "listings" / f"logits{S}.asm"
    run = work / "runs" / f"agent-logits{S}"
    if (run / "model").exists() and not rebuild:
        return run
    text = src.read_text()
    if "CONFIG serve_outputs P_TOK" not in text:
        raise SystemExit(f"{src} does not serve P_TOK")
    text = text.replace("CONFIG serve_outputs P_TOK",
                        "CONFIG serve_outputs LOGITS")
    text = text.replace("CONFIG gemm_f16_out 1\n", "")
    dst.write_text(text)
    jotnar = jotnar_bin()
    if not jotnar.exists():
        raise SystemExit(f"{jotnar} missing; build the core first")
    cmd = [str(jotnar), "build", str(dst), "--payload", str(shapes),
           "--outputs", "LOGITS", "--target", target, "--shape-only",
           "--opt=2", "--workdir", str(run), "--name", "model"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("logits build failed:\n" +
                         ((r.stdout or "") + (r.stderr or ""))[-2000:])
    return run


class LogitsProbe:
    """One-shot next-token logits from a prefill artifact (f32)."""

    def __init__(self, work, env, S=1024):
        import kv_common as kv
        self.work = Path(work)
        self.emb = np.load(self.work / "embed_f32.npy", mmap_mode="r")
        dec_run = self.work / "runs" / "agent-jotnar"
        log_run = self.work / "runs" / f"agent-logits{S}"
        self.man_dec = json.load(open(dec_run / "model.manifest.json"))
        self.man_log = json.load(open(log_run / "model.manifest.json"))
        self.S = int(self.man_log["shapes"]["P_X"][0])
        self.H = int(self.man_log["shapes"]["L0_LN1"][0])
        self.V = int(self.man_log["shapes"]["LOGITS"][1])
        os.environ.update(env)
        # The decode artifact exports the weights over IPC; warm it first.
        self.dec = kv.start(dec_run / "model", self.man_dec,
                            self.work / "decode_io")
        frame = (np.zeros(self.H, np.float32).tobytes()
                 + np.zeros(1, np.int64).tobytes()
                 + np.zeros(1, np.int64).tobytes())
        self.dec.stdin.write(frame)
        self.dec.stdin.flush()
        if len(self.dec.stdout.read(8)) != 8:
            raise RuntimeError("decode warmup returned short TOK")
        self.lg = kv.start(log_run / "model", self.man_log,
                           self.work / f"prefill{S}_io")

    def logits(self, ids):
        ids = list(ids)
        if len(ids) > self.S:
            raise ValueError(f"prompt {len(ids)} > S {self.S}")
        S, H = self.S, self.H
        x = np.zeros((S, H), np.float32)
        x[:len(ids)] = self.emb[np.asarray(ids, dtype=np.int64)]
        pos = np.arange(S, dtype=np.int64)
        mask = np.full((S, S), -1e9, np.float32)
        for i in range(len(ids)):
            mask[i, :i + 1] = 0.0
        idx = np.array([max(len(ids) - 1, 0)], dtype=np.int64)
        self.lg.stdin.write(x.tobytes() + pos.tobytes()
                            + mask.tobytes() + idx.tobytes())
        self.lg.stdin.flush()
        data = self.lg.stdout.read(self.V * 4)
        if len(data) != self.V * 4:
            raise RuntimeError(f"short LOGITS: {len(data)} != {self.V * 4}")
        return np.frombuffer(data, dtype=np.float32).copy()

    def close(self):
        for p in (getattr(self, "lg", None), getattr(self, "dec", None)):
            if p is not None:
                try:
                    p.stdin.close()
                except Exception:
                    pass
                p.terminate()
                try:
                    p.wait(timeout=5)
                except Exception:
                    p.kill()


def _softmax(x):
    z = np.asarray(x, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def _compare(ours, hf, tok, topk):
    o = np.asarray(ours, dtype=np.float64)
    h = np.asarray(hf, dtype=np.float64)
    ko = np.argsort(o)[-topk:][::-1]
    kh = np.argsort(h)[-topk:][::-1]
    po, ph = _softmax(o), _softmax(h)
    return {
        "top1_ours": int(ko[0]), "top1_hf": int(kh[0]),
        "top1_text_ours": tok.decode([int(ko[0])]),
        "top1_text_hf": tok.decode([int(kh[0])]),
        "top1_match": bool(ko[0] == kh[0]),
        "topk_overlap": round(len(set(map(int, ko)) & set(map(int, kh)))
                              / topk, 4),
        "topk": [[int(i), tok.decode([int(i)]), round(float(o[i]), 3)]
                 for i in ko],
        "max_abs": float(np.abs(o - h).max()),
        "mean_abs": float(np.abs(o - h).mean()),
        "kl_hf_ours": float(np.sum(ph * np.log((ph + 1e-12)
                                               / (po + 1e-12)))),
    }


def logits_conformance(work, snapshot, prompts=None, topk=5, device="cpu",
                       dtype="float32", max_abs=0.02, max_kl=0.01,
                       rebuild=False, S=1024, tmax=None):
    work = Path(work)
    snapshot = Path(snapshot)
    specs = list(prompts or DEFAULT_PROMPTS)
    if not (work / "manifest.json").exists():
        return {"work": str(work), "ok": False, "prompts": [],
                "reason": "no manifest.json; run model_build first"}
    man = json.load(open(work / "manifest.json"))
    tmax = int(man.get("tmax", tmax or 4096))
    ensure_artifact(work, S=S, rebuild=rebuild)
    env = sm.base_env(tmax, "hip", work, snapshot, False)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    ids = [_encode(tok, p) for p in specs]

    t0 = time.time()
    probe = LogitsProbe(work, env, S=S)
    try:
        ours = [probe.logits(i) for i in ids]
        warm = probe.S
    finally:
        probe.close()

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
        for i in ids:
            out = model(torch.tensor([i], device=dev)).logits[0, -1]
            hf.append(out.float().cpu().numpy())

    rows = []
    for spec, o, h in zip(specs, ours, hf):
        row = {"prompt": spec}
        row.update(_compare(o, h, tok, topk))
        rows.append(row)
    top1 = sum(1 for r in rows if r["top1_match"])
    top1_agreement = top1 / len(rows) if rows else 1.0
    mean_overlap = (sum(r["topk_overlap"] for r in rows) / len(rows)
                    if rows else 1.0)
    worst_abs = max((r["max_abs"] for r in rows), default=0.0)
    mean_kl = (sum(r["kl_hf_ours"] for r in rows) / len(rows)
               if rows else 0.0)
    ok = (top1_agreement >= 1.0 and worst_abs <= max_abs
          and mean_kl <= max_kl)
    return {
        "work": str(work), "snapshot": str(snapshot), "S": S,
        "elapsed_s": round(time.time() - t0, 1),
        "top1_agreement": round(top1_agreement, 4),
        "mean_topk_overlap": round(mean_overlap, 4),
        "worst_max_abs": worst_abs,
        "mean_abs": (sum(r["mean_abs"] for r in rows) / len(rows)
                     if rows else 0.0),
        "mean_kl": mean_kl,
        "limits": {"max_abs": max_abs, "max_kl": max_kl},
        "ok": ok, "rows": rows,
        "note": "f32 LOGITS stream; HF reference dtype=" + dtype,
    }


def _summary(rec):
    print(f"work    {rec['work']}")
    if rec.get("reason"):
        print(f"result  {rec['reason']}")
        return
    print(f"snapshot {rec['snapshot']}  S={rec['S']}  "
          f"elapsed {rec['elapsed_s']}s")
    for r in rec["rows"]:
        print(f"  {r['prompt']!r}")
        print(f"    top1 ours={r['top1_text_ours']!r} "
              f"hf={r['top1_text_hf']!r}  match={r['top1_match']}  "
              f"top{r['topk'].__len__()} overlap={r['topk_overlap']}")
        print(f"    max_abs {r['max_abs']:.3e}  mean_abs {r['mean_abs']:.3e}"
              f"  KL {r['kl_hf_ours']:.5f}")
    lim = rec["limits"]
    print(f"top1 {rec['top1_agreement']}  overlap {rec['mean_topk_overlap']}"
          f"  worst_abs {rec['worst_max_abs']:.3e}  mean_kl "
          f"{rec['mean_kl']:.5f}  limits abs<={lim['max_abs']} "
          f"kl<={lim['max_kl']}  -> {'ok' if rec['ok'] else 'FAILED'}")
    print("note: " + rec["note"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work")
    ap.add_argument("--snap", required=True)
    ap.add_argument("--prompts", default="")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"),
                    default="float32",
                    help="reference dtype; float32 is exact for the bf16 "
                         "checkpoint, bfloat16 is for models that do not fit")
    ap.add_argument("--max-abs", type=float, default=0.02)
    ap.add_argument("--max-kl", type=float, default=0.01)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rec = logits_conformance(a.work, a.snap,
                             prompts=_load_prompts(a.prompts), topk=a.topk,
                             device=a.device, dtype=a.dtype,
                             max_abs=a.max_abs, max_kl=a.max_kl,
                             rebuild=a.rebuild)
    print(json.dumps(rec, indent=1) if a.json else "", end="")
    if not a.json:
        _summary(rec)
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
