#!/usr/bin/env python3
"""Negative controls for the laws driver itself.

A green law suite is only evidence if the driver can reject a broken manifest,
a zero-test cargo run, and an uncontrolled (--no-self-test) run. This script
asserts exactly those, and optionally runs one probe.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_laws  # noqa: E402


def check_zero_test() -> list[str]:
    errors = []
    fake = "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured"
    if run_laws.tests_ran(["cargo", "test", "--test", "x", "no_such"], 0, fake)[0]:
        errors.append("zero-test output was accepted")
    # End-to-end: the real libtest prints 0 tests for a filter that matches
    # nothing. The driver must reject it.
    code, out = run_laws.run(
        ["cargo", "test", "--quiet", "--test", "lane_width", "__deleted_witness__"]
    )
    if run_laws.tests_ran(
        ["cargo", "test", "--quiet", "--test", "lane_width", "__deleted_witness__"],
        code,
        out,
    )[0]:
        errors.append("a deleted witness filter was accepted end-to-end")
    return errors


def check_manifest() -> list[str]:
    errors = []
    good = [
        {
            "id": "a",
            "required": True,
            "witness": "w",
            "command": ["cargo", "test"],
            "falsifier": ["true"],
        },
        {
            "id": "b",
            "required": True,
            "witness": "w",
            "command": ["cargo", "test"],
            "falsifier": ["true"],
        },
    ]
    meta = {"required_ids": ["a", "b"]}
    if run_laws.manifest_errors(good, meta):
        errors.append("a good manifest was rejected")
    if not run_laws.manifest_errors(good[:1], meta):
        errors.append("a missing required id was accepted")
    made_optional = [dict(good[0], required=False), good[1]]
    if not run_laws.manifest_errors(made_optional, meta):
        errors.append("a required law made optional was accepted")
    future = [dict(good[0], future=True), good[1]]
    if not run_laws.manifest_errors(future, meta):
        errors.append("a required future law was accepted")
    no_control = [dict(good[0], falsifier=[]), good[1]]
    if not run_laws.manifest_errors(no_control, meta):
        errors.append("a required law without a negative control was accepted")
    return errors


def check_min_tests() -> list[str]:
    errors = []
    fake = "running 1 test\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured"
    if run_laws.tests_ran(["cargo", "test"], 0, fake, 3)[0]:
        errors.append("a deleted witness test (1 < 3) was accepted")
    if not run_laws.tests_ran(["cargo", "test"], 0, fake, 1)[0]:
        errors.append("a full witness run was rejected")
    return errors


def check_uncontrolled() -> list[str]:
    law = {"id": "a", "required": True}
    if run_laws.status_word(law, False, False) != "uncontrolled":
        return ["--no-self-test did not mark the law uncontrolled"]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    args = ap.parse_args()

    checks = {
        "zero-test": check_zero_test,
        "min-tests": check_min_tests,
        "manifest": check_manifest,
        "uncontrolled": check_uncontrolled,
    }
    selected = [args.only] if args.only else list(checks)
    if any(s not in checks for s in selected):
        print(f"unknown check: {args.only}", file=sys.stderr)
        return 2

    errors = []
    for name in selected:
        errs = checks[name]()
        if errs:
            errors.extend(f"{name}: {e}" for e in errs)
        else:
            print(f"ok: {name} gate can say no")

    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
