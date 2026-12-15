# SPDX-License-Identifier: GPL-3.0-only
"""Detached signatures for packs, using OpenSSH keys.

A pack asserts expected hashes. Without a signature, that assertion is only as
trustworthy as the channel it arrived on. This module adds the missing half:
`ssh-keygen -Y sign` over `pack.json`, verified against an `allowed_signers`
file.

Why SSH keys and not a new key format: OpenSSH is already installed wherever
this will run, users already have keys, and `allowed_signers` is a plain text
file that can be reviewed in a diff. No dependency is added.

The signature covers `pack.json` bytes exactly. Because `pack.json` records the
sha256 of every listing and payload, signing it transitively pins them: a
swapped listing is caught by `pack.check_files()`, and a swapped payload is
caught by `verify()`.

Failure is always explicit. `verify_signature` returns (ok, detail) and never
treats a missing signature as success.
"""
import shutil
import subprocess
from pathlib import Path

NAMESPACE = "longboat-pack"
SIG_NAME = "pack.json.sig"


class SigningError(Exception):
    pass


def available():
    return shutil.which("ssh-keygen") is not None


def _run(args, stdin_bytes=None):
    return subprocess.run(args, input=stdin_bytes, capture_output=True)


def sign(pack_dir, key, namespace=NAMESPACE):
    """Sign <pack>/pack.json with an SSH private key. Returns the sig path."""
    if not available():
        raise SigningError("ssh-keygen not found on PATH")
    d = Path(pack_dir).expanduser().resolve()
    target = d / "pack.json"
    if not target.is_file():
        raise SigningError(f"no pack.json in {d}")
    key = Path(key).expanduser()
    if not key.is_file():
        raise SigningError(f"no such key: {key}")
    sig = d / SIG_NAME
    if sig.exists():
        sig.unlink()  # ssh-keygen refuses to overwrite
    r = _run(["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", namespace,
              str(target)])
    if r.returncode != 0 or not sig.is_file():
        raise SigningError("signing failed: " +
                           (r.stderr or r.stdout).decode(errors="replace").strip())
    return sig


def principals(allowed_signers):
    """Distinct principals named in an allowed_signers file."""
    out = []
    p = Path(allowed_signers).expanduser()
    if not p.is_file():
        raise SigningError(f"no such allowed_signers file: {p}")
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        for name in parts[0].split(","):
            if name and name not in out:
                out.append(name)
    return out


def verify_signature(pack_dir, allowed_signers, identity=None,
                     namespace=NAMESPACE):
    """Return (ok, detail). A missing signature is (False, reason)."""
    if not available():
        return False, "ssh-keygen not found on PATH"
    d = Path(pack_dir).expanduser().resolve()
    target = d / "pack.json"
    sig = d / SIG_NAME
    if not target.is_file():
        return False, f"no pack.json in {d}"
    if not sig.is_file():
        return False, f"unsigned: no {SIG_NAME}"

    if identity is None:
        try:
            names = principals(allowed_signers)
        except SigningError as e:
            return False, str(e)
        if len(names) == 1:
            identity = names[0]
        elif not names:
            return False, "allowed_signers names no principals"
        else:
            return False, ("ambiguous identity; pass --identity, one of: "
                           + ", ".join(names))

    r = _run(["ssh-keygen", "-Y", "verify", "-f",
              str(Path(allowed_signers).expanduser()),
              "-I", identity, "-n", namespace, "-s", str(sig)],
             stdin_bytes=target.read_bytes())
    detail = (r.stdout + r.stderr).decode(errors="replace").strip()
    return r.returncode == 0, detail


def describe(allowed_signers):
    """A one-line trust summary, for /health or install output."""
    try:
        names = principals(allowed_signers)
    except SigningError as e:
        return str(e)
    return f"{len(names)} principal(s): " + ", ".join(names)
