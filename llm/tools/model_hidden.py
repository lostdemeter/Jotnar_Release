#!/usr/bin/env python3
"""Hidden-stream probe: serve internal streams at the prompt's last row.

    from model_hidden import HiddenProbe, ensure_artifact
    ensure_artifact(work, ["L14_N1", "L14_QKV"])
    p = HiddenProbe(work, env, ["L14_N1", "L14_QKV"])
    acts = p.read(ids)          # {"L14_N1": [H], "L14_QKV": [W]}

It derives a prefill artifact from the normal prefill listing by adding
`<stream>_LAST = GATHER(<stream>, P_IDX)` for each requested stream and serving
those gathered rows. Activations are f32; each row is a few KB.

Validated against transformers (Qwen2.5-1.5B-Instruct, fp32), cosine 0.9999997:
`L*_N1`, `L*_A` (attention context, pre-`o_proj`), `L*_O` (post-`o_proj`),
`L*_RES`, `L*_GU` (columns are `[up|gate]`), `L*_D`. Not reliable: `L*_QKV`
and its Q/K slices, because `ROPE` mutates those slices in place, so a later
read sees a rewritten buffer. Use the clean streams for geometry; the QKV
projection is reachable as input `L*_N1` plus the post-rope `L*_QROT`/`L*_KNEW`.

CLI:

    python llm/tools/model_hidden.py WORK --streams L14_N1,L14_QKV \
        --prompts FILE --out acts.npz
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "llm" / "gen"))
import setup_model as sm
from model_build import jotnar_bin
from model_logits import _encode


def _key(streams, rows=None):
    tag = ",".join(streams) + ("|rows%d" % rows if rows else "|last")
    return hashlib.sha1(tag.encode()).hexdigest()[:8]


def ensure_artifact(work, streams, S=1024, rows=None, rebuild=False):
    """Build a prefill artifact that serves the given streams.

    rows=None: serve `<stream>_LAST = GATHER(<stream>, P_IDX)` (one row).
    rows=N:    serve `<stream>_ROWS = SLICE(<stream>, 0, 0, N)` (first N rows,
               used for all-token visited subspaces; caller masks by length).
    """
    work = Path(work)
    key = _key(streams, rows)
    src = work / "listings" / f"prefill{S}.asm"
    shapes = work / "listings" / f"prefill{S}_shapes.json"
    if not src.exists():
        raise SystemExit(f"missing {src}; run model_build first")
    run = work / "runs" / f"agent-hidden-{key}"
    if (run / "model").exists() and not rebuild:
        return run
    text = src.read_text()
    # Insert each probe right after its definition, while the producer is
    # live. SLICE(0, N) serves the first N rows (all-token mode); GATHER with
    # P_IDX serves one row (last-token mode).
    if rows:
        tag = "ROWS"
        mk = lambda n: f"{n}_ROWS = SLICE({n}, 0, 0, {rows})"
    else:
        tag = "LAST"
        mk = lambda n: f"{n}_LAST = GATHER({n}, P_IDX)"
    for n in streams:
        pat = re.compile(rf"^{re.escape(n)} = .*$", re.M)
        hits = pat.findall(text)
        if len(hits) != 1:
            raise SystemExit(
                f"{n}: expected exactly one definition in {src}, "
                f"found {len(hits)}")
        line = hits[0]
        text = text.replace(line, line + "\n" + mk(n), 1)
    outs = ",".join(f"{n}_{tag}" for n in streams)
    if "CONFIG serve_outputs P_TOK" not in text:
        raise SystemExit(f"{src} does not serve P_TOK")
    text = text.replace("CONFIG serve_outputs P_TOK",
                        "CONFIG serve_outputs " + outs, 1)
    # Serve f32 activations, exactly as the logits probe does, so the hidden
    # rows are comparable to the f64 Delta-W and to a HF reference. Disable
    # the shared arena: the probe reads arbitrary internal streams, and a
    # per-stream malloc removes any chance of slot reuse confusing a row.
    text = text.replace("CONFIG gemm_f16_out 1\n", "")
    text = text.replace("CONFIG cuda_arena 1\n", "")
    dst = work / "listings" / f"hidden-{key}.asm"
    dst.write_text(text)
    jotnar = jotnar_bin()
    if not jotnar.exists():
        raise SystemExit(f"{jotnar} missing; build the core first")
    cmd = [str(jotnar), "build", str(dst), "--payload", str(shapes),
           "--outputs", ",".join(f"{n}_{tag}" for n in streams),
           "--target", "hip", "--shape-only", "--opt=2",
           "--workdir", str(run), "--name", "model"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("hidden build failed:\n" +
                         ((r.stdout or "") + (r.stderr or ""))[-2000:])
    return run


class HiddenProbe:
    def __init__(self, work, env, streams, S=1024, rows=None):
        import kv_common as kv
        self.work = Path(work)
        self.streams = list(streams)
        self.rows = rows
        self.emb = np.load(self.work / "embed_f32.npy", mmap_mode="r")
        dec_run = self.work / "runs" / "agent-jotnar"
        run = ensure_artifact(self.work, self.streams, S=S, rows=rows)
        self.man_dec = json.load(open(dec_run / "model.manifest.json"))
        self.man = json.load(open(run / "model.manifest.json"))
        self.S = int(self.man["shapes"]["P_X"][0])
        self.H = int(self.man["shapes"]["L0_LN1"][0])
        tag = "_ROWS" if rows else "_LAST"
        outs = self.man.get("outputs") or []
        self.fields = []
        for key in outs:
            name = key[:-len(tag)] if key.endswith(tag) else key
            if name not in self.streams:
                continue
            sh = self.man["shapes"][key]
            self.fields.append((name, int(np.prod(sh)), tuple(sh)))
        if [n for n, _, _ in self.fields] != list(self.streams):
            raise SystemExit(
                f"served outputs {[n for n, _, _ in self.fields]} "
                f"!= requested {self.streams}")
        os.environ.update(env)
        self.dec = kv.start(dec_run / "model", self.man_dec,
                            self.work / "decode_io")
        frame = (np.zeros(self.H, np.float32).tobytes()
                 + np.zeros(1, np.int64).tobytes()
                 + np.zeros(1, np.int64).tobytes())
        self.dec.stdin.write(frame)
        self.dec.stdin.flush()
        if len(self.dec.stdout.read(8)) != 8:
            raise RuntimeError("decode warmup returned short TOK")
        self.lg = kv.start(run / "model", self.man,
                           self.work / f"prefill{S}_io")

    def read(self, ids):
        ids = list(ids)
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
        out = {}
        for name, n, shp in self.fields:
            data = self.lg.stdout.read(n * 4)
            if len(data) != n * 4:
                raise RuntimeError(f"short {name}: {len(data)} != {n*4}")
            arr = np.frombuffer(data, dtype=np.float32).copy()
            if len(shp) > 1:
                arr = arr.reshape(shp)
                if self.rows is None and arr.shape[0] == 1:
                    arr = arr[0]          # last-row mode: one vector per prompt
            out[name] = arr
        return out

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


def default_streams(layers=28):
    out = []
    for i in range(layers):
        out += [f"L{i}_N1", f"L{i}_QKV"]
    return out


def collect(work, snapshot, prompts, streams, out_path, S=1024, tmax=4096,
            rows=None):
    """Collect activations. rows=None: one last-row vector per prompt.
    rows=N: first N rows per prompt, returned as [P, N, dim] plus `lengths`
    (the true token count per prompt), so the caller can mask padding."""
    work, snapshot = Path(work), Path(snapshot)
    env = sm.base_env(tmax, "hip", work, snapshot, False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    ids = [_encode(tok, p) for p in prompts]
    probe = HiddenProbe(work, env, streams, S=S, rows=rows)
    acc = {n: [] for n in streams}
    lengths = []
    try:
        for i in ids:
            got = probe.read(i)
            lengths.append(int(min(len(i), rows)) if rows else 1)
            for n in streams:
                acc[n].append(got[n])
    finally:
        probe.close()
    arr = {n: np.stack(v).astype(np.float32) for n, v in acc.items()}
    if rows:
        arr["lengths"] = np.asarray(lengths, dtype=np.int32)
    np.savez_compressed(out_path, **arr)
    return {"prompts": len(ids), "streams": len(streams), "rows": rows,
            "out": str(out_path),
            "shapes": {n: list(arr[n].shape) for n in streams}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("work")
    ap.add_argument("--snap", required=True)
    ap.add_argument("--streams", default="L14_N1,L14_QKV")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=0,
                    help="serve first N rows per prompt (0 = last row only)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    prompts = json.loads(Path(a.prompts).read_text())
    streams = [x.strip() for x in a.streams.split(",") if x.strip()]
    rec = collect(a.work, a.snap, prompts, streams, a.out,
                  rows=(a.rows or None))
    print(json.dumps(rec, indent=1) if a.json else
          f"{rec['prompts']} prompts, {rec['streams']} streams -> {rec['out']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
