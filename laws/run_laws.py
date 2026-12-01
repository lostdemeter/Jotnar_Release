#!/usr/bin/env python3
"""Standing laws driver.

Each law in `laws/laws.json` is a command with a witness and a negative
control. This driver runs the law and its falsifier, reports blocked/external
laws as blocked (never pass), and exits nonzero if a required law fails or a
negative control does not reject the corruption.

Exit codes:
  0  every required law ran and passed, and every falsifier caught its input
  1  a required law failed, was blocked, or a negative control did not reject
  2  the manifest or the invocation is invalid
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> tuple[int, str]:
    if not cmd:
        return 1, "no command"
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out.strip()


def load() -> list[dict]:
    path = ROOT / "laws/laws.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "jotnar.laws":
        raise SystemExit(f"{path}: schema must be jotnar.laws")
    return data["laws"]


def status_word(law: dict, external: bool) -> str:
    if law.get("future"):
        return "future"
    if law.get("external") and not external:
        return "blocked"
    return "run"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="ids, status, witness, boundary")
    ap.add_argument("--law", action="append", default=[], help="run only this law id (repeatable)")
    ap.add_argument("--external", action="store_true", help="include device laws if available")
    ap.add_argument("--self-test", dest="self_test", action="store_true", default=True,
                    help="run negative controls (default on)")
    ap.add_argument("--no-self-test", dest="self_test", action="store_false",
                    help="skip negative controls (not a merge gate)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    laws = load()
    if args.law:
        wanted = set(args.law)
        unknown = wanted - {l["id"] for l in laws}
        if unknown:
            print(f"unknown law id(s): {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        laws = [l for l in laws if l["id"] in wanted]

    if args.list:
        for l in laws:
            print(
                f"{l['id']}\t{status_word(l, args.external)}\t"
                f"{'required' if l.get('required') else 'optional'}\t{l.get('witness', '')}\t"
                f"{l.get('boundary', '')}"
            )
        return 0

    rows = []
    failed = False
    for l in laws:
        state = status_word(l, args.external)
        row = {"id": l["id"], "required": bool(l.get("required")), "status": state}

        if state == "future":
            row["detail"] = "future law; not a pass"
            rows.append(row)
            continue
        if state == "blocked":
            row["detail"] = "external law not requested; blocked, not pass"
            rows.append(row)
            if l.get("required"):
                failed = True
            continue
        if l.get("external"):
            avail = l.get("available")
            if avail:
                code, out = run(avail)
                if code != 0:
                    row["status"] = "blocked"
                    row["detail"] = "device unavailable: " + (out or "available check failed")
                    rows.append(row)
                    if l.get("required"):
                        failed = True
                    continue

        code, out = run(l.get("command", []))
        row["status"] = "pass" if code == 0 else "fail"
        row["detail"] = out[-4000:]
        if code != 0 and l.get("required"):
            failed = True

        if args.self_test and l.get("falsifier"):
            fcode, fout = run(l["falsifier"])
            row["falsifier"] = "pass" if fcode == 0 else "fail"
            row["falsifier_detail"] = fout[-2000:]
            if fcode != 0:
                row["status"] = "fail"
                failed = True
        rows.append(row)

    if args.json:
        print(json.dumps({"ok": not failed, "laws": rows}, indent=2))
    else:
        for r in rows:
            detail = r.get("detail", "")
            if r["status"] in ("pass", "blocked", "future") and not detail:
                detail = ""
            print(f"{r['status']:7} {r['id']:28} {'required' if r['required'] else 'optional'}")
            if r.get("falsifier"):
                print(f"        falsifier: {r['falsifier']}")
            if detail and r["status"] not in ("pass",):
                for line in detail.splitlines()[-8:]:
                    print(f"        {line}")
        counts = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        print("summary: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
