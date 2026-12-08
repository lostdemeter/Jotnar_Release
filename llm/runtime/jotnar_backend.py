#!/usr/bin/env python3
"""Jotnar v12.5 persistent decode backend and service client.

The backend keeps the merged/GEMV/graph runtime resident, reuses the KV prefix
between requests, and implements the same text -> greedy token contract as
prompt_loop.generate_stream. The client talks to jotnar_agent_service.py so a
suite of agent tasks shares one warm model process.
"""
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

def _repo_root():
    for p in Path(__file__).resolve().parents:
        if (p / "Cargo.toml").exists() and (p / "src").exists():
            return p
    return Path(__file__).resolve().parents[2]


ROOT = Path(os.environ.get("JOTNAR_REPO", str(_repo_root())))
WORK = Path(os.environ.get("JOTNAR_LLM_WORK", "/tmp/opencode/t2z_direct"))
sys.path.insert(0, str(ROOT / "llm" / "gen"))
os.environ.setdefault("KV_TMAX", "4096")
import kv_common as kv  # noqa: E402

DEFAULT_RUN = (Path(os.environ.get("JOTNAR_RUN_ROOT", str(WORK / "runs")))
               / "agent-jotnar")
DEFAULT_IO = Path(os.environ.get("JOTNAR_DECODE", str(WORK / "decode_io")))
DEFAULT_EMB = Path(os.environ.get("JOTNAR_EMB", str(WORK / "embed_f32.npy")))


class JotnarBackend:
    is_jotnar = True

    def __init__(self, run=None, io=None, emb=None, tmax=None, tok=None,
                 prefill=None, prefill_1024=None, prefill_2048=None):
        self.run = Path(run or os.environ.get("JOTNAR_RUN", DEFAULT_RUN))
        self.io = Path(io or os.environ.get("JOTNAR_IO", DEFAULT_IO))
        self.tmax = int(tmax or os.environ.get("JOTNAR_TMAX", "4096"))
        self.emb = np.load(
            emb or os.environ.get("JOTNAR_EMB", str(DEFAULT_EMB)), mmap_mode="r")
        self.man = json.load(open(self.run / "model.manifest.json"))
        shapes = self.man["shapes"]
        self.hidden = int(shapes["L0_LN1"][0])
        self.kv = int(shapes["L0_KC"][1])
        self.vocab = int(shapes["HEAD"][1])
        self.layers = sum(1 for k in shapes if k.endswith("_KC"))
        if shapes["L0_KC"][0] != self.tmax:
            raise RuntimeError(
                f"runtime TMAX {shapes['L0_KC']} != {self.tmax}")
        half = {x for x in (self.man.get("half_inputs") or "").split(",") if x}
        self.kv_f16 = "L0_KC" in half
        kv_dtype = np.float16 if self.kv_f16 else np.float32
        kv_ext = "f16" if self.kv_f16 else "f32"
        need = self.tmax * self.kv * np.dtype(kv_dtype).itemsize
        for i in range(self.layers):
            for n in ("KC", "VC"):
                p = self.io / f"L{i}_{n}.{kv_ext}"
                if not p.exists() or p.stat().st_size != need:
                    np.zeros((self.tmax, self.kv), dtype=kv_dtype).tofile(p)
        self.prof = {"decode_s": 0.0, "prefill_s": 0.0, "decode_n": 0,
                     "prefill_n": 0, "len_sum": 0, "len_max": 0,
                     "prompt_sum": 0}
        ipc_path = Path(os.environ.get(
            "JOTNAR_IPC", "/tmp/opencode/jobs/jotnar_ipc.txt"))
        try:
            ipc_path.unlink()
        except FileNotFoundError:
            pass
        self.p = kv.start(self.run / "model", self.man, self.io)
        self.frame = bytearray(self.hidden * 4 + 8 + 8)
        self.x = np.ndarray((1, self.hidden), dtype=np.float32,
                            buffer=self.frame, offset=0)
        self.pos = np.ndarray((1,), dtype=np.int64, buffer=self.frame,
                              offset=self.hidden * 4)
        self.ln = np.ndarray((1,), dtype=np.int64, buffer=self.frame,
                             offset=self.hidden * 4 + 8)
        self.tok = tok
        self.prev_ids = []
        self.prefill_frames = 0
        self.decode_frames = 0
        self.prompt_tokens = 0
        self.requests = 0
        self.prefill_calls = 0
        self.prefill_frames = 0
        self.prefill_tiers = {}
        t0 = time.time()
        self._step(0, 0, 0)  # warm-up: weight load + graph capture
        self.warmup_s = time.time() - t0
        self.prof = {"decode_s": 0.0, "prefill_s": 0.0, "decode_n": 0,
                     "prefill_n": 0, "len_sum": 0, "len_max": 0,
                     "prompt_sum": 0}
        p2048 = prefill_2048 or prefill or os.environ.get("JOTNAR_PREFILL")
        p1024 = prefill_1024 or os.environ.get("JOTNAR_PREFILL_1024")
        io1024 = Path(os.environ.get(
            "JOTNAR_PREFILL_IO_1024",
            "/tmp/opencode/t2z_direct/prefill1024_io"))
        io2048 = Path(os.environ.get("JOTNAR_PREFILL_IO_2048", str(self.io)))
        specs = [(1024, p1024, io1024), (2048, p2048, io2048)]
        self.prefills = {}
        if any(d for _, d, _ in specs):
            ipc = Path(os.environ.get("JOTNAR_IPC",
                                      "/tmp/opencode/jobs/jotnar_ipc.txt"))
            for _ in range(600):
                if ipc.exists() and ipc.stat().st_size > 0:
                    break
                time.sleep(0.05)
            for S, d, pio in specs:
                if not d:
                    continue
                run = Path(d)
                man = json.load(open(run / "model.manifest.json"))
                if man["shapes"]["P_X"][0] != S:
                    raise RuntimeError(
                        f"prefill S {man['shapes']['P_X']} != {S}")
                self.prefills[S] = (
                    kv.start(run / "model", man, pio), man, pio)

    def _step(self, token, pos, length):
        self.x[0] = self.emb[token]
        self.pos[0] = pos
        self.ln[0] = length
        t0 = time.time()
        self.p.stdin.write(self.frame)
        self.p.stdin.flush()
        data = self.p.stdout.read(8)
        dt = time.time() - t0
        self.prof["decode_s"] += dt
        self.prof["decode_n"] += 1
        self.prof["len_sum"] += length
        if length > self.prof["len_max"]:
            self.prof["len_max"] = length
        if len(data) != 8:
            raise RuntimeError("short TOK")
        return int(np.frombuffer(data, dtype=np.int64)[0])

    def _encode(self, text, n):
        max_prompt = min(2048, self.tmax - n - 1)
        # A chat template already starts with the BOS token; tokenizing it with
        # the default post-processor prepends a second one (Llama-3.1 then
        # reads a doubled <|begin_of_text|> and collapses to EOS). Only add
        # specials when the text does not already carry its BOS.
        add_special = not (self.tok.bos_token and
                           text.startswith(self.tok.bos_token))
        enc = self.tok(text, return_tensors="pt", truncation=True,
                       max_length=max_prompt,
                       add_special_tokens=add_special)
        return enc["input_ids"][0].tolist()

    def _prefill(self, ids):
        prev = self.prev_ids
        lcp = 0
        while lcp < len(prev) and lcp < len(ids) and prev[lcp] == ids[lcp]:
            lcp += 1
        start = min(lcp, len(ids) - 1) if ids else 0
        last = None
        for i in range(start, len(ids)):
            last = self._step(ids[i], i, i)
        self.prefill_frames += max(0, len(ids) - start)
        self.prompt_tokens += len(ids)
        self.prev_ids = list(ids)
        return last

    def _prefill_batched(self, ids):
        t0 = time.time()
        choice = None
        for S in sorted(self.prefills):
            if len(ids) <= S:
                choice = S
                break
        if choice is None:
            choice = max(self.prefills)
        p, _man, _pio = self.prefills[choice]
        S = choice
        if len(ids) > S:
            ids = ids[:S]
        L = len(ids)
        x = np.zeros((S, self.hidden), dtype=np.float32)
        if L:
            x[:L] = self.emb[np.asarray(ids, dtype=np.int64)]
        pos = np.arange(S, dtype=np.int64)
        mask = np.full((S, S), -1e9, dtype=np.float32)
        for i in range(L):
            mask[i, :i + 1] = 0.0
        idx = np.array([max(L - 1, 0)], dtype=np.int64)
        frame = x.tobytes() + pos.tobytes() + mask.tobytes() + idx.tobytes()
        p.stdin.write(frame)
        p.stdin.flush()
        data = p.stdout.read(8)
        if len(data) != 8:
            raise RuntimeError("short prefill TOK")
        self.prefill_calls += 1
        self.prefill_frames += 1
        self.prefill_tiers[S] = self.prefill_tiers.get(S, 0) + 1
        self.prof["prefill_s"] += time.time() - t0
        self.prof["prefill_n"] += 1
        self.prof["prompt_sum"] += len(ids)
        return int(np.frombuffer(data, dtype=np.int64)[0])

    def generate_tokens(self, text, n, stops=None, tok=None, stop_ids=None):
        if tok is not None:
            self.tok = tok
        if self.tok is None:
            raise RuntimeError("JotnarBackend needs a tokenizer")
        stops = stops or []
        stop_ids = set(stop_ids or ())
        ids = self._encode(text, n)
        if self.prefills:
            last = self._prefill_batched(ids)
        else:
            last = self._prefill(ids)
        self.requests += 1
        self.prompt_tokens += len(ids)
        if last is None:
            last = 0
        toks = []
        tail = ""
        for k in range(n):
            nxt = last
            if stop_ids and nxt in stop_ids:
                break
            toks.append(nxt)
            self.decode_frames += 1
            if stops:
                piece = self.tok.decode([nxt], skip_special_tokens=True)
                tail = (tail + piece)[-64:]
                hit = next((s for s in stops if s in tail), None)
            else:
                hit = None
            if hit:
                break
            if k == n - 1:
                break
            pos = len(ids) + k
            last = self._step(nxt, pos, pos)
        return toks

    def generate_stream(self, tok, text, n, stream=True, stops=None):
        toks = self.generate_tokens(text, n, stops=stops, tok=tok)
        if stream:
            print(tok.decode(toks, skip_special_tokens=True), end="", flush=True)
            print()
        return toks

    def stats(self):
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "prefill_frames": self.prefill_frames,
            "decode_frames": self.decode_frames,
            "prefill_calls": self.prefill_calls,
            "prefill_tiers": self.prefill_tiers,
            "saved_prefill_frames": self.prompt_tokens - self.prefill_frames,
            "profile": {
                **self.prof,
                "decode_ms": (1000.0 * self.prof["decode_s"]
                              / self.prof["decode_n"]
                              if self.prof["decode_n"] else None),
                "prefill_ms": (1000.0 * self.prof["prefill_s"]
                               / self.prof["prefill_n"]
                               if self.prof["prefill_n"] else None),
                "avg_len": (self.prof["len_sum"] / self.prof["decode_n"]
                            if self.prof["decode_n"] else None),
                "avg_prompt": (self.prof["prompt_sum"] / self.prof["prefill_n"]
                               if self.prof["prefill_n"] else None),
            },
        }

    def close(self):
        for p, _man, _pio in self.prefills.values():
            try:
                p.stdin.close()
            except Exception:
                pass
            p.terminate()
            try:
                p.wait(timeout=10)
            except Exception:
                p.kill()
        try:
            self.p.stdin.close()
        except Exception:
            pass
        self.p.terminate()
        try:
            self.p.wait(timeout=10)
        except Exception:
            self.p.kill()


class JotnarClient:
    is_jotnar = True

    def __init__(self, path=None):
        self.path = path or os.environ.get("JOTNAR_SOCKET")
        if not self.path:
            raise RuntimeError("JOTNAR_SOCKET is not set")
        self.warmup_s = 0.0
        self.tmax = int(os.environ.get("JOTNAR_TMAX", "4096"))

    def _request(self, req):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(self.path)
        s.sendall((json.dumps(req) + "\n").encode())
        data = b""
        while not data.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
        s.close()
        r = json.loads(data.decode())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def generate_tokens(self, text, n, stops=None, tok=None):
        r = self._request({"prompt": text, "n": n, "stops": stops or []})
        return r["tokens"]

    def generate_stream(self, tok, text, n, stream=True, stops=None):
        toks = self.generate_tokens(text, n, stops=stops, tok=tok)
        if stream:
            print(tok.decode(toks, skip_special_tokens=True), end="", flush=True)
            print()
        return toks

    def close(self):
        pass
