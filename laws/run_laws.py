#!/usr/bin/env python3
"""Standing laws driver.

Each law in `laws/laws.json` is a command with a witness and a negative
control. This driver runs the law and its falsifier, reports blocked/external
laws as blocked (never pass), and exits nonzero if a required law fails, is
blocked, or a negative control does not reject.

A cargo law must run at least one test and must not ignore one: libtest exits 0
when a filter matches nothing, so the exit code alone is not evidence.

Exit codes:
  0  every required law ran and passed, and every falsifier caught its input
  1  a required law failed, was blocked, was uncontrolled, or a control failed
  2  the manifest or the invocation is invalid
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARGO_TEST = "cargo test"


def run(cmd: list[str]) -> tuple[int, str]:
    if not cmd:
        return 1, "no command"
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = (proc.stdout or "") + (proc.stderr or "")
    return proc.returncode, out.strip()


def is_cargo_test(cmd: list[str]) -> bool:
    return len(cmd) >= 2 and cmd[0] == "cargo" and cmd[1] == "test"


def test_counts(out: str) -> tuple[int, int, int]:
    """(passed, ignored, zero_test_runs) from libtest output."""
    passed = sum(int(m) for m in re.findall(r"test result: ok\. (\d+) passed", out))
    failed = sum(int(m) for m in re.findall(r"test result: FAILED\. (\d+) passed", out))
    ignored = sum(int(m) for m in re.findall(r"(\d+) ignored", out))
    zero = len(re.findall(r"running 0 tests", out))
    return passed + failed, ignored, zero


def tests_ran(cmd: list[str], code: int, out: str, min_tests: int = 0) -> tuple[bool, str]:
    """A cargo law only passes if it actually ran at least `min_tests` tests."""
    if not is_cargo_test(cmd):
        return True, ""
    passed, ignored, zero = test_counts(out)
    if passed == 0:
        return False, "cargo test ran zero tests; a missing/renamed filter is not a pass"
    if min_tests and passed < min_tests:
        return False, (
            f"cargo test ran {passed} test(s), expected at least {min_tests}; "
            "deleting or ignoring a witness test is not a pass"
        )
    if ignored > 0:
        return False, f"cargo test ignored {ignored} test(s); ignored is not a pass"
    if zero > 0:
        return False, "cargo test reported a zero-test run"
    if code != 0:
        return True, ""  # the failure itself is handled by the caller
    return True, ""


def load() -> tuple[list[dict], dict]:
    path = ROOT / "laws/laws.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != "jotnar.laws":
        raise SystemExit(f"{path}: schema must be jotnar.laws")
    return data["laws"], data


def manifest_errors(laws: list[dict], meta: dict) -> list[str]:
    errors: list[str] = []
    ids = [l.get("id", "") for l in laws]
    dupes = {i for i in ids if ids.count(i) > 1}
    for d in dupes:
        errors.append(f"duplicate law id '{d}'")
    required = meta.get("required_ids", [])
    if not required:
        errors.append("manifest has no required_ids")
    for rid in required:
        matches = [l for l in laws if l.get("id") == rid]
        if not matches:
            errors.append(f"required law '{rid}' is missing")
            continue
        law = matches[0]
        if not law.get("required"):
            errors.append(f"required law '{rid}' is not marked required")
        if law.get("future"):
            errors.append(f"required law '{rid}' must not be future")
        cmd = law.get("command") or []
        if not cmd or cmd in (["true"], ["/bin/true"]):
            errors.append(f"required law '{rid}' has no real command")
        if not law.get("falsifier"):
            errors.append(f"required law '{rid}' has no negative control")
    for l in laws:
        if l.get("required") and not l.get("witness"):
            errors.append(f"required law '{l.get('id')}' has no witness")
    return errors


def status_word(law: dict, external: bool, self_test: bool) -> str:
    if law.get("future"):
        return "future"
    if law.get("external") and not external:
        return "blocked"
    if not self_test:
        return "uncontrolled"
    return "run"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="ids, status, witness, boundary")
    ap.add_argument("--law", action="append", default=[], help="run only this law id (repeatable)")
    ap.add_argument("--external", action="store_true", help="include device laws if available")
    ap.add_argument("--self-test", dest="self_test", action="store_true", default=True,
                    help="run negative controls (default on)")
    ap.add_argument("--no-self-test", dest="self_test", action="store_false",
                    help="skip controls; every selected law is uncontrolled, not a pass")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    laws, meta = load()
    errors = manifest_errors(laws, meta)
    if errors:
        for e in errors:
            print(f"MANIFEST: {e}", file=sys.stderr)
        return 2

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
                f"{l['id']}\t{status_word(l, args.external, args.self_test)}\t"
                f"{'required' if l.get('required') else 'optional'}\t{l.get('witness', '')}\t"
                f"{l.get('boundary', '')}"
            )
        return 0

    rows = []
    failed = False
    for l in laws:
        state = status_word(l, args.external, args.self_test)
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
        if state == "uncontrolled":
            row["detail"] = "negative controls skipped; uncontrolled is not a pass"
            rows.append(row)
            if l.get("required"):
                failed = True
            continue

        missing = []
        for tool in l.get("requires", []):
            code, _ = run(["bash", "-lc", f"command -v {tool} >/dev/null"])
            if code != 0:
                missing.append(tool)
        if missing:
            row["status"] = "blocked"
            row["detail"] = "missing required tool(s): " + ", ".join(missing)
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

        cmd = l.get("command", [])
        code, out = run(cmd)
        ran, why = tests_ran(cmd, code, out, int(l.get("min_tests", 0)))
        if not ran:
            code = 1
            out = (out + "\n" + why).strip()
        row["status"] = "pass" if code == 0 else "fail"
        row["detail"] = out[-4000:]
        if code != 0 and l.get("required"):
            failed = True

        if args.self_test and l.get("falsifier"):
            fcmd = l["falsifier"]
            fcode, fout = run(fcmd)
            fran, fwhy = tests_ran(fcmd, fcode, fout, 1)
            if not fran:
                fcode = 1
                fout = (fout + "\n" + fwhy).strip()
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
            print(f"{r['status']:12} {r['id']:28} {'required' if r['required'] else 'optional'}")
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
