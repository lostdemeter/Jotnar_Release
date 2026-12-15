# SPDX-License-Identifier: GPL-3.0-only
"""longboat-doctor: can this model and this gate work together?

Checks, in order, and stops at the first thing that cannot work at all:

  1. the Jotnar gate binary exists and answers `initialize`
  2. the model host answers and the model is present
  3. the model passes the structural canaries (see longboat/canary.py)

Exit codes: 0 all canaries passed, 1 a canary failed, 2 the gate or the model
is unreachable. `--save-profile NAME` records the measured result, so the same
configuration can be served later without re-measuring.
"""
import argparse
import json
import sys
from pathlib import Path

from . import profiles
from .agent import MCPClient
from .backends import create
from .canary import run_canaries, score, summarise


def probe_gate(mcp_path, root):
    p = Path(mcp_path).expanduser()
    if not p.is_file():
        return None, f"gate binary not found: {p}"
    try:
        client = MCPClient(p, root, Path(root) / "runs", Path(root) / "published")
        info, tools = client.init()
        return client, (f"{info.get('serverInfo', {}).get('name', '?')} "
                        f"v{info.get('serverInfo', {}).get('version', '?')}, "
                        f"{len(tools)} tools")
    except Exception as e:  # noqa: BLE001
        return None, f"gate did not answer initialize: {e!r}"


def probe_model(backend):
    info = getattr(backend, "_info", None)
    if info is None:
        return True, "native lane (no HTTP probe)"
    if not info:
        return False, "model not present on the host (is it pulled?)"
    return True, backend.describe()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", default="",
                    help="load settings from a profile (name or path)")
    ap.add_argument("--backend", default="ollama", choices=["ollama", "jotnar"])
    ap.add_argument("--ollama-host", default="127.0.0.1")
    ap.add_argument("--ollama-model", default="")
    ap.add_argument("--num-ctx", type=int, default=0)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--mcp", default=str(Path.home() / "longboat/bin/jotnar-mcp-v2"))
    ap.add_argument("--root", default=str(Path.home() / "longboat/jotnar-root"))
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--workdir", default="")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--save-profile", default="", metavar="NAME")
    a = ap.parse_args()

    # default host: env wins, then the flag default
    host = getattr(a, "ollama_host", "")
    if not host or host == "127.0.0.1":
        import os
        host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    a.ollama_host = host

    if a.profile:
        prof, path = profiles.resolve(a.profile)
        profiles.as_config(prof, a)
        print(f"profile: {prof.get('name')} ({path})")

    if not a.ollama_model and a.backend == "ollama":
        ap.error("--ollama-model is required (or pass --profile)")

    print("\n1. gate")
    client, gate_note = probe_gate(a.mcp, a.root)
    print("   ", gate_note)
    if client is None:
        print("\nFATAL: no gate. Nothing below would mean anything.")
        return 2

    print("\n2. model")
    try:
        backend = create(a)
    except SystemExit as e:
        print("   ", e)
        return 2
    ok, note = probe_model(backend)
    print("   ", note)
    if not ok:
        return 2

    print("\n3. canaries (scored from the gate, not from the model)")
    results = run_canaries(backend, client, steps=a.steps, n=a.n,
                           workdir=(a.workdir or None))
    print()
    print(summarise(results))
    s = score(results)

    if a.save_profile:
        prof = profiles.new(a.save_profile, backend=a.backend,
                            ollama_host=a.ollama_host,
                            ollama_model=a.ollama_model,
                            num_ctx=a.num_ctx, think=a.think,
                            n=a.n, steps=a.steps)
        profiles.record_conformance(prof, results, s)
        where = profiles.save(prof)
        print(f"\nprofile saved: {where}")
        probs = profiles.problems(prof)
        if probs:
            print("  (incomplete: " + "; ".join(probs) + ")")

    if a.json:
        print(json.dumps({"gate": gate_note, "model": note,
                          "results": results, "summary": s}, indent=1))

    client.close()
    try:
        backend.close()
    except Exception:
        pass
    return 0 if s["passed"] == s["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
