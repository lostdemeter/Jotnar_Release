"""Command line entry point for `jotnar-agent`."""
import argparse
import json
import os
import sys
import time

from . import __version__
from . import doctor

DEFAULT_TOOLS = ("calc,now,remember,recall,plot,image,verify,"
                 "workspace_list,workspace_read,workspace_write,"
                 "workspace_run,csv_stats,template_list,template_run")


def _tools(a):
    names = [t.strip() for t in a.tools.split(",") if t.strip()]
    if getattr(a, "tts", False):
        for n in ("say", "audio_devices"):
            if n not in names:
                names.append(n)
    if getattr(a, "stt", False):
        for n in ("transcribe", "audio_devices"):
            if n not in names:
                names.append(n)
    return names


def _home():
    return os.environ.get("JOTNAR_HOME") or os.path.expanduser(
        "~/.local/share/jotnar-agent")


def _add_agent_args(p):
    p.add_argument("--tools", default=DEFAULT_TOOLS)
    p.add_argument("--tts", action="store_true")
    p.add_argument("--stt", action="store_true")
    p.add_argument("--model", default="")
    p.add_argument("--workspace", default="")
    p.add_argument("--sandbox", choices=("bwrap", "auto", "off"),
                   default="bwrap")
    p.add_argument("--memory", default="")
    p.add_argument("--archive", default="")
    p.add_argument("--compact-every", type=int, default=6)
    p.add_argument("--compact-batch", type=int, default=4)
    p.add_argument("--max-level", type=int, default=3)
    p.add_argument("--prune", action="store_true")
    p.add_argument("--prune-every", type=int, default=24)
    p.add_argument("--no-archive", action="store_true")
    p.add_argument("--archive-max-mb", type=float, default=8.0)
    p.add_argument("--metrics", default="")
    p.add_argument("--continue-if-empty", action="store_true")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--max-total-tokens", type=int, default=2000)
    p.add_argument("--max-seconds", type=float, default=300.0)
    p.add_argument("--no-stream", action="store_true")


def _config(a, goal=""):
    from .loop import AgentConfig
    return AgentConfig(
        goal=goal, tools=_tools(a), rounds=a.rounds, cycles=a.cycles,
        workspace=a.workspace, sandbox=a.sandbox, memory=a.memory,
        archive=a.archive, compact_every=a.compact_every,
        compact_batch=a.compact_batch, max_level=a.max_level,
        prune=a.prune, prune_every=a.prune_every,
        no_archive=a.no_archive, archive_max_mb=a.archive_max_mb,
        metrics=a.metrics, continue_if_empty=a.continue_if_empty,
        max_total_tokens=a.max_total_tokens,
        max_seconds=a.max_seconds, stream=not a.no_stream)


def _cmd_run(a):
    from .generate import load
    from .loop import run_agent
    from .model_lane import restore
    model, tok, W, bias, saved = load(a.model or None)
    try:
        res = run_agent(model, tok, W, bias, _config(a, a.goal))
        print("\n[summary]", res.get("summary") or res.get("reason"))
        return 0
    finally:
        restore(saved)


def _cmd_repl(a):
    from .generate import load
    from .model_lane import restore
    from .repl import repl
    cfg = _config(a, "")
    if not cfg.memory:
        stamp = time.strftime("%Y%m%dT%H%M%S")
        cfg.memory = os.path.join(_home(), "memory", f"repl_{stamp}.jsonl")
    if a.no_model:
        model = tok = W = bias = None
        saved = []
    else:
        model, tok, W, bias, saved = load(a.model or None)
    try:
        return repl(model, tok, W, bias, cfg, no_model=a.no_model)
    finally:
        restore(saved)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="jotnar-agent")
    ap.add_argument("--version", action="version",
                    version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    d = sub.add_parser("doctor", help="report backend/model/audio readiness")
    d.add_argument("--json", action="store_true")
    d.add_argument("--strict", action="store_true",
                   help="exit nonzero if torch is unavailable")
    d.add_argument("--model", default="",
                   help="model path override (else JOTNAR_MODEL/QWEN_MODEL)")

    r = sub.add_parser("run", help="run one agent goal")
    r.add_argument("--goal", required=True)
    _add_agent_args(r)

    p = sub.add_parser("repl", help="interactive terminal REPL")
    _add_agent_args(p)
    p.add_argument("--no-model", action="store_true",
                   help="commands only; do not load the model")

    sub.add_parser("version", help="print the package version")

    a = ap.parse_args(argv)
    if a.cmd in (None, "version"):
        print(__version__)
        return 0
    if a.cmd == "doctor":
        rep = doctor.report(a.model or None)
        if a.json:
            print(json.dumps(rep, indent=1))
        else:
            doctor.render(rep)
        return 1 if (a.strict and not rep["ok"]) else 0
    if a.cmd == "run":
        return _cmd_run(a)
    if a.cmd == "repl":
        return _cmd_repl(a)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
