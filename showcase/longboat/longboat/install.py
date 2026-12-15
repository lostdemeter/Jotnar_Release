# SPDX-License-Identifier: GPL-3.0-only
"""Install a pack, from a directory or an archive, with the signature checked.

Ordering is deliberate: the signature is verified *before* anything is copied
into place, and the archive is extracted into a temporary directory so a hostile
tarball cannot write outside it. File hashes are then checked, so a listing that
was swapped inside an otherwise valid archive fails before install completes.

An unsigned pack is refused by default. `allow_unsigned=True` is the explicit
opt-out, and the caller is told what it is accepting.
"""
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from . import pack as P
from . import signing

MAX_BYTES = 256 * 1024 * 1024


class InstallError(Exception):
    pass


def _fetch(src, tmpdir):
    """Materialise `src` (dir, local archive, or http(s) archive) into tmpdir."""
    s = str(src)
    if s.startswith(("http://", "https://")):
        dest = Path(tmpdir) / "download.tar.gz"
        req = urllib.request.Request(s, headers={"User-Agent": "longboat-pack"})
        total = 0
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_BYTES:
                    raise InstallError(
                        f"archive exceeds {MAX_BYTES} bytes; refusing to continue")
                f.write(chunk)
        return dest
    p = Path(s).expanduser().resolve()
    if not p.exists():
        raise InstallError(f"no such source: {p}")
    return p


def _extract(archive, tmpdir):
    """Extract with traversal and link guards. Returns the extraction root."""
    out = Path(tmpdir) / "extract"
    out.mkdir()
    try:
        with tarfile.open(archive, "r:*") as tf:
            for m in tf.getmembers():
                mp = Path(m.name)
                if mp.is_absolute() or ".." in mp.parts:
                    raise InstallError(f"unsafe path in archive: {m.name}")
                if m.islnk() or m.issym() or m.isdev():
                    raise InstallError(
                        f"archive contains a link or device: {m.name}")
            # filter='data' is available on 3.12+ and re-checks the same things
            try:
                tf.extractall(out, filter="data")
            except TypeError:
                tf.extractall(out)
    except tarfile.TarError as e:
        raise InstallError(f"not a readable archive: {e}") from e
    return out


def _find_pack_root(root):
    """The pack is either `root` itself or the single directory inside it."""
    if (root / "pack.json").is_file():
        return root
    subs = [d for d in root.iterdir() if d.is_dir() and (d / "pack.json").is_file()]
    if len(subs) == 1:
        return subs[0]
    raise InstallError("no pack.json found in the archive root")


def install(src, dest, allowed_signers=None, identity=None,
            allow_unsigned=False, as_name=None):
    """Install a pack. Returns (installed_dir, report dict).

    Raises InstallError for anything that should stop the install.
    """
    tmp = tempfile.mkdtemp(prefix="longboat-install-")
    report = {"source": str(src), "signed": False, "signer": None,
              "unsigned_allowed": False, "files": []}
    try:
        got = _fetch(src, tmp)
        if got.is_dir():
            root = got
        else:
            root = _find_pack_root(_extract(got, tmp))

        pack_file = root / "pack.json"
        if not pack_file.is_file():
            raise InstallError(f"no pack.json in {root}")

        # 1. who says so
        if allowed_signers:
            ok, detail = signing.verify_signature(root, allowed_signers,
                                                  identity=identity)
            report["signer"] = detail
            if not ok:
                raise InstallError(f"signature check failed: {detail}")
            report["signed"] = True
        else:
            if not allow_unsigned:
                raise InstallError(
                    "refusing to install an unsigned pack. Pass --allowed-signers "
                    "FILE (recommended) or --allow-unsigned to accept it anyway.")
            report["unsigned_allowed"] = True

        # 2. is it well formed
        pk = P.load(root)
        probs = P.problems(pk)
        if probs:
            raise InstallError("malformed pack: " + "; ".join(probs))

        # 3. do the files match what was signed
        bad = P.check_files(pk)
        if bad:
            raise InstallError("file check failed: " + "; ".join(bad))
        report["files"] = [t["listing"] for t in pk["tests"]]

        # 4. place it
        name = as_name or f"{pk['name']}-{pk['version']}"
        target = Path(dest).expanduser().resolve() / name
        if target.exists():
            raise InstallError(f"already installed: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(root, target)
        report["installed"] = str(target)
        report["pack"] = {"name": pk["name"], "version": pk["version"],
                          "tests": [t["id"] for t in pk["tests"]]}
        return target, report
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def summarise(report):
    lines = [f"source    {report['source']}"]
    if report["signed"]:
        lines.append(f"signed    yes ({report['signer']})")
    elif report["unsigned_allowed"]:
        lines.append("signed    NO — installed with --allow-unsigned. "
                     "Nothing here attests to who made this pack.")
    else:
        lines.append("signed    no (should not reach here)")
    if report.get("installed"):
        lines.append(f"installed {report['installed']}")
        p = report.get("pack") or {}
        lines.append(f"pack      {p.get('name')} {p.get('version')} "
                     f"tests={p.get('tests')}")
        lines.append("")
        lines.append("Next: put any external payloads in place, then")
        lines.append(f"  longboat-pack verify {report['installed']} "
                     f"--allowed-signers <file>")
    return "\n".join(lines)
