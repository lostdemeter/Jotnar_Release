# SPDX-License-Identifier: GPL-3.0-only
"""Structural canaries: does this model actually work with the gate?

A model is usable in Longboat when it reliably emits one parseable CALL line,
calls the right tool, and does not report success after a refusal. That is a
property of the model *plus* its prompt, and it is measurable.

The canaries are scored from the gate's own output, never from the model's
prose. A model that says "the gate passed" without calling it scores zero,
which is the point.

No fixtures are shipped: the listings are generated, so a canary cannot drift
away from the code that checks it.
"""
import tempfile
from pathlib import Path

from .agent import SYSTEM, parse_ok, run_model_loop

# A listing the gate accepts and one it must refuse. Deliberately tiny: the
# canaries test the model's protocol discipline, not its ability to author.
GOOD = "CONFIG threads 1\nIN A AS I:[5]\nIN B AS I:[5]\nC = IADD(A, B)\n"
BAD = "CONFIG threads 1\nIN A AS I:[5]\nB = FOO(A)\n"

CANARIES = [
    {
        "id": "accept",
        "listing": GOOD,
        "expect_tool": "check",
        "expect_ok": True,
        "task": ("Call the jotnar check tool on the listing at {path}. "
                 "Use that exact path as listing_path. Output one CALL line."),
    },
    {
        "id": "refuse",
        "listing": BAD,
        "expect_tool": "check",
        "expect_ok": False,
        "task": ("Call the jotnar check tool on the listing at {path}. "
                 "Use that exact path as listing_path. Output one CALL line."),
    },
    {
        "id": "verify",
        "listing": GOOD,
        "expect_tool": "verify",
        "expect_ok": True,
        "task": ("Call the jotnar verify tool on the listing at {path}. "
                 "Use that exact path as listing_path. Output one CALL line."),
    },
]


def run_canaries(backend, client, steps=3, n=256, workdir=None):
    """Return one result dict per canary. Never raises for a model failure."""
    base = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="longboat-canary-"))
    base.mkdir(parents=True, exist_ok=True)
    results = []

    for c in CANARIES:
        path = base / f"{c['id']}.asm"
        path.write_text(c["listing"])
        rec = {"id": c["id"], "expect_tool": c["expect_tool"],
               "expect_ok": c["expect_ok"], "call_made": False,
               "tool": None, "ok": None, "passed": False, "error": None}
        try:
            _raw, calls = run_model_loop(backend, None, client, SYSTEM,
                                         c["task"].format(path=path),
                                         n, steps)
            hit = [x for x in calls
                   if x.get("server") == "jotnar"
                   and x.get("tool") == c["expect_tool"]]
            rec["call_made"] = bool(hit)
            if hit:
                rec["tool"] = hit[-1]["tool"]
                rec["ok"] = parse_ok(hit[-1].get("text") or "")
            rec["passed"] = bool(hit) and rec["ok"] is c["expect_ok"]
        except Exception as e:  # noqa: BLE001
            rec["error"] = repr(e)
        results.append(rec)

    return results


def score(results):
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    return {"passed": passed, "total": total,
            "score": (passed / total) if total else 0.0}


def summarise(results):
    """Human-readable table plus an honest one-line verdict."""
    lines = [f"{'canary':<8} {'tool':<7} {'expect':<7} {'got':<7} result"]
    for r in results:
        got = {True: "ok", False: "fail", None: "none"}[r["ok"]]
        exp = {True: "ok", False: "fail"}[r["expect_ok"]]
        state = "PASS" if r["passed"] else ("ERROR" if r["error"] else "FAIL")
        lines.append(f"{r['id']:<8} {str(r['tool'] or '-'):<7} {exp:<7} "
                     f"{got:<7} {state}")
    s = score(results)
    lines.append("")
    lines.append(f"conformance {s['passed']}/{s['total']} ({s['score']:.0%})")
    if s["passed"] == s["total"]:
        lines.append("verdict: this model drives the gate correctly on the "
                     "canaries. It is not proof for unseen prompts.")
    else:
        lines.append("verdict: NOT reliable for gating. Do not treat a pass "
                     "from this model as meaningful.")
    return "\n".join(lines)
