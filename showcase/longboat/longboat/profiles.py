# SPDX-License-Identifier: GPL-3.0-only
"""Model profiles: what a model needs in order to work here, measured.

A profile is deliberately small and reviewable: where the model lives, how to
configure the loop for it, and the conformance score that was measured for it.
It is not a checkpoint and not a certificate. It is the record of a test.

Profiles live in ~/.config/longboat/profiles/<name>.json by default and can be
passed by path or by name.
"""
import json
import os
import time
from pathlib import Path

SCHEMA = 1

DEFAULT_DIR = Path(os.environ.get(
    "LONGBOAT_PROFILE_DIR",
    Path.home() / ".config" / "longboat" / "profiles"))


def new(name, backend="ollama", ollama_host="http://127.0.0.1:11434",
        ollama_model="", num_ctx=0, think=False, n=384, steps=8):
    return {
        "schema": SCHEMA,
        "name": name,
        "created": int(time.time()),
        "backend": backend,
        "ollama_host": ollama_host,
        "ollama_model": ollama_model,
        "num_ctx": int(num_ctx or 0),
        "think": bool(think),
        "n": int(n),
        "steps": int(steps),
        "conformance": {"score": None, "passed": 0, "total": 0,
                        "measured": None, "canaries": []},
    }


def record_conformance(profile, results, summary):
    profile["conformance"] = {
        "score": summary["score"],
        "passed": summary["passed"],
        "total": summary["total"],
        "measured": int(time.time()),
        "canaries": [{k: r[k] for k in
                      ("id", "expect_tool", "expect_ok", "call_made",
                       "tool", "ok", "passed", "error")}
                     for r in results],
    }
    return profile


def problems(profile):
    """Structural validation. Returns a list of strings; empty means usable."""
    out = []
    if profile.get("schema") != SCHEMA:
        out.append(f"schema {profile.get('schema')!r} != {SCHEMA}")
    if profile.get("backend") not in ("ollama", "jotnar"):
        out.append(f"unknown backend {profile.get('backend')!r}")
    if profile.get("backend") == "ollama" and not profile.get("ollama_model"):
        out.append("ollama_model is empty")
    conf = profile.get("conformance") or {}
    if conf.get("score") is None:
        out.append("conformance was never measured (run the doctor)")
    return out


def save(profile, path=None):
    p = Path(path).expanduser() if path else DEFAULT_DIR / f"{profile['name']}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(profile, indent=1) + "\n")
    return p


def resolve(name_or_path):
    """Load a profile by path or by name. Raises FileNotFoundError with a list."""
    p = Path(name_or_path).expanduser()
    if p.is_file():
        return json.loads(p.read_text()), p
    named = DEFAULT_DIR / f"{name_or_path}.json"
    if named.is_file():
        return json.loads(named.read_text()), named
    have = sorted(x.stem for x in DEFAULT_DIR.glob("*.json")) \
        if DEFAULT_DIR.is_dir() else []
    raise FileNotFoundError(
        f"no profile {name_or_path!r}; looked at {p} and {named}. "
        f"Known profiles: {have or 'none'}. Create one with: longboat-doctor "
        f"--save-profile {name_or_path}")


def as_config(profile, base=None):
    """Overlay a profile onto a config object (argparse Namespace)."""
    for k in ("backend", "ollama_host", "ollama_model", "num_ctx",
              "think", "n", "steps"):
        if k in profile:
            setattr(base, k, profile[k])
    return base
