#!/usr/bin/env python3
"""Jotnar v12.5 persistent decode backend for the Qwen agent harness.

Implements the same text -> greedy token contract as prompt_loop.generate_stream,
but the model processing runs in the resident merged/GEMV/graph Jotnar process.
The host only tokenizes, feeds embeddings/positions/lengths, and reads token ids.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("KV_TMAX", "4096")
import kv_common as kv  # noqa: E402

DEFAULT_RUN = ROOT / "runs" / "agent-jotnar"
DEFAULT_IO = Path("/tmp/opencode/t2z_direct/decode_merged_io")
DEFAULT_EMB = Path("/tmp/opencode/gguf_embed_f32.npy")


class JotnarBackend:
    is_jotnar = True

    def __init__(self, run=None, io=None, emb=None, tmax=None):
        self.run = Path(run or os.environ.get("JOTNAR_RUN", DEFAULT_RUN))
        self.io = Path(io or os.environ.get("JOTNAR_IO", DEFAULT_IO))
        self.tmax = int(tmax or os.environ.get("JOTNAR_TMAX", "4096"))
        self.emb = np.load(
            emb or os.environ.get("JOTNAR_EMB", str(DEFAULT_EMB)), mmap_mode="r")
        self.man = json.load(open(self.run / "model.manifest.json"))
        if self.man["shapes"]["L0_KC"][0] != self.tmax:
            raise RuntimeError(
                f"runtime TMAX {self.man['shapes']['L0_KC']} != {self.tmax}")
        need = self.tmax * 512 * 4
        for i in range(28):
            for n in ("KC", "VC"):
                p = self.io / f"L{i}_{n}.f32"
                if not p.exists() or p.stat().st_size != need:
                    np.zeros((self.tmax, 512), dtype=np.float32).tofile(p)
        self.p = kv.start(self.run / "model", self.man, self.io)
        self.frame = bytearray(3584 * 4 + 8 + 8)
        self.x = np.ndarray((1, 3584), dtype=np.float32, buffer=self.frame, offset=0)
        self.pos = np.ndarray((1,), dtype=np.int64, buffer=self.frame, offset=3584 * 4)
        self.ln = np.ndarray((1,), dtype=np.int64, buffer=self.frame,
                             offset=3584 * 4 + 8)
        t0 = time.time()
        self._step(0, 0, 0)  # warm-up: weight load + graph capture
        self.warmup_s = time.time() - t0

    def _step(self, token, pos, length):
        self.x[0] = self.emb[token]
        self.pos[0] = pos
        self.ln[0] = length
        self.p.stdin.write(self.frame)
        self.p.stdin.flush()
        data = self.p.stdout.read(8)
        if len(data) != 8:
            raise RuntimeError("short TOK")
        return int(np.frombuffer(data, dtype=np.int64)[0])

    def generate_stream(self, tok, text, n, stream=True, stops=None):
        stops = stops or []
        max_prompt = min(2048, self.tmax - n - 1)
        enc = tok(text, return_tensors="pt", truncation=True, max_length=max_prompt)
        ids = enc["input_ids"][0].tolist()
        last = None
        for i, t in enumerate(ids):
            last = self._step(t, i, i)
        if last is None:
            last = 0
        toks = []
        prev = ""
        for k in range(n):
            nxt = last
            toks.append(nxt)
            now = tok.decode(toks, skip_special_tokens=True)
            hit = next((s for s in stops if s in now), None)
            if hit:
                if stream:
                    cut = now.find(hit)
                    print(now[len(prev):cut], end="", flush=True)
                break
            if stream:
                print(now[len(prev):], end="", flush=True)
                prev = now
            if k == n - 1:
                break
            pos = len(ids) + k
            last = self._step(nxt, pos, pos)
        if stream:
            print()
        return toks

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        self.p.terminate()
        try:
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()
