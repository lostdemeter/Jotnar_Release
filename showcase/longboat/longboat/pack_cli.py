# SPDX-License-Identifier: GPL-3.0-only
"""longboat-pack: inspect and verify gate packs.

    longboat-pack info    <dir>
    longboat-pack verify  <dir> [--mcp PATH] [--root DIR] [--strict] [--json]

`verify` runs every test through a live gate and compares the hashes the pack
recorded. Exit codes: 0 pass, 1 fail, 2 incomplete (an external payload was
absent) or malformed.
"""
import argparse
import json
import sys
from pathlib import Path

from . import pack as P
from . import signing
from . import install as installmod
from .agent import MCPClient


def _client(args):
    root = Path(args.root).expanduser()
    c = MCPClient(Path(args.mcp).expanduser(), root,
                  root / "runs", root / "published")
    c.init()
    return c


def main():
    ap = argparse.ArgumentParser(prog="longboat-pack",
                                 description="inspect and verify gate packs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    info = sub.add_parser("info", help="print the pack manifest")
    info.add_argument("dir")

    ver = sub.add_parser("verify", help="run the pack against a live gate")
    ver.add_argument("dir")
    ver.add_argument("--mcp", default=str(Path.home() / "longboat/bin/jotnar-mcp-v2"))
    ver.add_argument("--root", default=str(Path.home() / "longboat/jotnar-root"))
    ver.add_argument("--strict", action="store_true",
                     help="treat a gate version mismatch as a failure")
    ver.add_argument("--allowed-signers", default="",
                     help="verify the pack's signature against this file")
    ver.add_argument("--identity", default="",
                     help="principal to verify as (default: the only one listed)")
    ver.add_argument("--require-signature", action="store_true",
                     help="fail unless --allowed-signers is given and passes")
    ver.add_argument("--json", action="store_true")

    sig = sub.add_parser("sign", help="sign a pack with an SSH key")
    sig.add_argument("dir")
    sig.add_argument("--key", required=True, help="SSH private key")
    sig.add_argument("--namespace", default=signing.NAMESPACE)

    ins = sub.add_parser("install", help="install a pack, checking its signature")
    ins.add_argument("src", help="directory, .tar.gz, or http(s) URL")
    ins.add_argument("--dest",
                     default=str(Path.home() / ".local/share/longboat/packs"))
    ins.add_argument("--allowed-signers", default="")
    ins.add_argument("--identity", default="")
    ins.add_argument("--allow-unsigned", action="store_true",
                     help="accept a pack with no signature (explicit opt-out)")
    ins.add_argument("--as", dest="as_name", default="",
                     help="install under this directory name")

    bld = sub.add_parser("build", help="make a pack from a certified run directory")
    bld.add_argument("run_dir")
    bld.add_argument("--out", required=True)
    bld.add_argument("--name", default="")
    bld.add_argument("--version", default="1.0.0")
    bld.add_argument("--description", default="")
    bld.add_argument("--payload-copy", action="store_true",
                     help="copy the payload into the pack instead of marking it external")
    bld.add_argument("--allow-toolchain-mismatch", action="store_true",
                     help="record a gate version mismatch instead of refusing")
    bld.add_argument("--mcp", default=str(Path.home() / "longboat/bin/jotnar-mcp-v2"))
    bld.add_argument("--root", default=str(Path.home() / "longboat/jotnar-root"))
    bld.add_argument("--json", action="store_true")

    a = ap.parse_args()

    if a.cmd == "info":
        try:
            pk = P.load(a.dir)
        except P.PackError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        probs = P.problems(pk)
        print(json.dumps({k: v for k, v in pk.items() if k != "_dir"},
                         indent=1))
        if probs:
            print("\nproblems:")
            for p in probs:
                print("  " + p)
            return 2
        print("\nwell formed")
        return 0

    if a.cmd == "build":
        try:
            client = _client(a)
        except Exception as e:  # noqa: BLE001
            print(f"error: cannot start the gate: {e}", file=sys.stderr)
            return 2
        try:
            pk, dest = P.build(
                a.run_dir, a.out, client,
                name=(a.name or None), version=a.version,
                payload_copy=a.payload_copy,
                allow_toolchain_mismatch=a.allow_toolchain_mismatch,
                description=(a.description or None))
        except P.PackError as e:
            print(f"error: {e}", file=sys.stderr)
            client.close()
            return 1
        client.close()
        if a.json:
            print(json.dumps(pk, indent=1))
            return 0
        t = pk["tests"][0]
        print(f"built {dest}")
        print(f"  name     {pk['name']} {pk['version']}")
        print(f"  outputs  {list(t['expect'])}")
        for k, v in t["expect"].items():
            print(f"           {k} = {v}")
        print(f"  payload  {t['payload']['path']} (external={t['payload']['external']})")
        if t["payload"]["external"]:
            print(f"           place the sha256 {t['sha256']['payload'][:16]}… "
                  f"file there, then: longboat-pack verify {dest}")
        return 0

    if a.cmd == "sign":
        try:
            sig_path = signing.sign(a.dir, a.key, namespace=a.namespace)
        except signing.SigningError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"signed {sig_path}")
        print("  verify with: longboat-pack verify "
              f"{a.dir} --allowed-signers FILE")
        return 0

    if a.cmd == "install":
        try:
            _target, rep = installmod.install(
                a.src, a.dest,
                allowed_signers=(a.allowed_signers or None),
                identity=(a.identity or None),
                allow_unsigned=a.allow_unsigned,
                as_name=(a.as_name or None))
        except (installmod.InstallError, signing.SigningError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(installmod.summarise(rep))
        return 0

    # signature policy first: do not spend a gate call on a pack from nowhere
    sig_note = None
    if a.allowed_signers:
        ok, detail = signing.verify_signature(
            a.dir, a.allowed_signers, identity=(a.identity or None))
        if not ok:
            print(f"error: signature check failed: {detail}", file=sys.stderr)
            return 1
        sig_note = detail
    elif a.require_signature:
        print("error: --require-signature needs --allowed-signers FILE",
              file=sys.stderr)
        return 1

    try:
        client = _client(a)
    except Exception as e:  # noqa: BLE001
        print(f"error: cannot start the gate: {e}", file=sys.stderr)
        return 2

    try:
        report = P.verify(a.dir, client, strict=a.strict)
    except P.PackError as e:
        print(f"error: {e}", file=sys.stderr)
        client.close()
        return 2
    finally:
        pass
    client.close()

    print(json.dumps(report, indent=1) if a.json else P.summarise(report))
    if sig_note and not a.json:
        print("signature: OK (" + sig_note + ")")
    v = report["summary"]["verdict"]
    return 0 if v == "pass" else (1 if v == "fail" else 2)


if __name__ == "__main__":
    sys.exit(main())
