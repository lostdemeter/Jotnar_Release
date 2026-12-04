"""Command line entry point for `jotnar-agent`."""
import argparse
import json
import sys

from . import __version__
from . import doctor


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
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
