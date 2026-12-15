#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
"""Fire N simultaneous requests at a running Longboat server.

This exists because the MCP transport is stdio: one process per client, one
stdout, one request counter. Two threads on one client interleave replies, and
the symptom would be a *wrong answer*, not a crash. So the check is not "did it
finish" but "did every response carry the expected result".

    python tests/loadtest.py --url http://127.0.0.1:8095 \
        --n 8 --concurrency 8 --mode exact \
        --listing /abs/listing.asm --payload /abs/payload.json \
        --expect 5a31bb0271b204cc

Exit 0 only if every request returned the same status, the same verdict, and a
content containing the expected string.
"""
import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request


def one(args, body, idx, out, barrier):
    rec = {"i": idx, "t0": time.time()}
    try:
        barrier.wait()
        req = urllib.request.Request(
            args.url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            raw = r.read().decode()
            rec["code"] = r.status
        d = json.loads(raw)
        j = d.get("jotnar") or {}
        rec["verdict"] = j.get("verdict")
        rec["tools"] = [t.get("tool") for t in (j.get("tools") or [])]
        rec["content"] = (d.get("choices") or [{}])[0].get("message", {}).get("content", "")
    except urllib.error.HTTPError as e:
        rec["code"] = e.code
        rec["body"] = e.read().decode()[:200]
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)
    rec["ms"] = (time.time() - rec["t0"]) * 1000
    out.append(rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8095/v1/chat/completions")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--mode", default="exact", choices=["exact", "passthrough", "agent"])
    ap.add_argument("--listing", default="")
    ap.add_argument("--payload", default="")
    ap.add_argument("--outputs", default="OUT,D")
    ap.add_argument("--prompt", default="Say PONG")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--expect", default="", help="substring every content must contain")
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()

    body = {"mode": a.mode, "max_tokens": a.max_tokens}
    if a.mode == "exact":
        if not a.listing:
            ap.error("--listing is required for mode=exact")
        body.update(listing_path=a.listing, payload_path=a.payload,
                    outputs=[x for x in a.outputs.split(",") if x])
    else:
        body["messages"] = [{"role": "user", "content": a.prompt}]

    out, barrier = [], threading.Barrier(a.concurrency)
    t0 = time.time()
    threads = []
    for i in range(a.n):
        t = threading.Thread(target=one, args=(a, body, i, out, barrier))
        t.start()
        threads.append(t)
        if len(threads) == a.concurrency:
            for x in threads:
                x.join()
            threads = []
    for x in threads:
        x.join()
    wall = (time.time() - t0) * 1000

    ok = [r for r in out if r.get("code") == 200]
    codes = {}
    verdicts = {}
    for r in out:
        codes[r.get("code")] = codes.get(r.get("code"), 0) + 1
        verdicts[r.get("verdict")] = verdicts.get(r.get("verdict"), 0) + 1

    print(f"requests      {len(out)}  (concurrency {a.concurrency})")
    print(f"wall          {wall:.0f} ms")
    if ok:
        lat = sorted(r["ms"] for r in ok)
        print(f"latency ms    min {lat[0]:.0f}  median {statistics.median(lat):.0f}  max {lat[-1]:.0f}")
    print(f"http codes    {codes}")
    print(f"verdicts      {verdicts}")

    problems = []
    if len(ok) != len(out):
        problems.append(f"{len(out) - len(ok)} request(s) did not return 200")
    for r in out:
        if r.get("error"):
            problems.append(f"#{r['i']} error: {r['error']}")
            continue
        if a.expect and a.expect not in (r.get("content") or ""):
            problems.append(f"#{r['i']} content missing expected {a.expect!r}")
        if a.mode != "passthrough" and r.get("code") == 200:
            if r.get("verdict") not in ("pass",):
                problems.append(f"#{r['i']} verdict {r.get('verdict')!r}")

    # distinct tool sequences: a cross-talk bug shows up as an unexpected one
    seqs = {tuple(r.get("tools") or []) for r in out if r.get("code") == 200}
    print(f"tool seqs     {[list(s) for s in seqs]}")

    if problems:
        print("\nFAIL")
        for p in problems[:12]:
            print("  " + p)
        return 1
    print("\nPASS: every response carried the expected result")
    return 0


if __name__ == "__main__":
    sys.exit(main())
