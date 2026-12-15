# SPDX-License-Identifier: GPL-3.0-only
"""Signing and install. Real ssh-keygen, no network, no gate."""
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

from longboat import install as I
from longboat import signing

LISTING = "CONFIG threads 1\nIN A AS I:[5]\nC = IADD(A, A)\n"

HAVE_SSH = shutil.which("ssh-keygen") is not None


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def make_pack(root: Path, name="p", version="1.0.0"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "listings").mkdir(exist_ok=True)
    (root / "listings/x.asm").write_text(LISTING)
    (root / "pack.json").write_text(json.dumps({
        "schema": 1, "name": name, "version": version,
        "requires": {"gate": {"mcp_version": "0.1.0"}},
        "tests": [{"id": "t", "listing": "listings/x.asm", "outputs": ["O"],
                   "expect": {"O": "abc"},
                   "sha256": {"listing": sha(LISTING)}}],
    }, indent=1) + "\n")
    return root


@unittest.skipUnless(HAVE_SSH, "ssh-keygen not available")
class Signing(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.key = self.d / "key"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "",
                        "-C", "t", "-f", str(self.key)], check=True)
        self.allowed = self.d / "allowed_signers"
        self.allowed.write_text("tester " + (self.d / "key.pub").read_text())
        self.pack = make_pack(self.d / "pack")

    def tearDown(self):
        self.tmp.cleanup()

    def test_sign_then_verify(self):
        sig = signing.sign(self.pack, self.key)
        self.assertTrue(sig.is_file())
        ok, detail = signing.verify_signature(self.pack, self.allowed)
        self.assertTrue(ok, detail)
        self.assertIn("Good", detail)

    def test_missing_signature_is_not_success(self):
        ok, detail = signing.verify_signature(self.pack, self.allowed)
        self.assertFalse(ok)
        self.assertIn("unsigned", detail)

    def test_tampered_pack_json_rejected(self):
        signing.sign(self.pack, self.key)
        with open(self.pack / "pack.json", "a") as f:
            f.write(" ")
        ok, _ = signing.verify_signature(self.pack, self.allowed)
        self.assertFalse(ok)

    def test_principals(self):
        self.assertEqual(signing.principals(self.allowed), ["tester"])

    def test_ambiguous_identity_is_reported(self):
        signing.sign(self.pack, self.key)
        self.allowed.write_text(
            "tester " + (self.d / "key.pub").read_text() +
            "other " + (self.d / "key.pub").read_text())
        ok, detail = signing.verify_signature(self.pack, self.allowed)
        self.assertFalse(ok)
        self.assertIn("ambiguous", detail)


@unittest.skipUnless(HAVE_SSH, "ssh-keygen not available")
class Install(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.key = self.d / "key"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "",
                        "-C", "t", "-f", str(self.key)], check=True)
        self.allowed = self.d / "allowed_signers"
        self.allowed.write_text("tester " + (self.d / "key.pub").read_text())
        self.pack = make_pack(self.d / "pack")
        self.dest = self.d / "packs"

    def tearDown(self):
        self.tmp.cleanup()

    def test_refuses_unsigned(self):
        with self.assertRaises(I.InstallError) as c:
            I.install(self.pack, self.dest)
        self.assertIn("unsigned", str(c.exception))

    def test_allow_unsigned_is_explicit(self):
        target, rep = I.install(self.pack, self.dest, allow_unsigned=True)
        self.assertFalse(rep["signed"])
        self.assertTrue(rep["unsigned_allowed"])
        self.assertTrue((target / "pack.json").is_file())

    def test_installs_signed(self):
        signing.sign(self.pack, self.key)
        target, rep = I.install(self.pack, self.dest,
                                allowed_signers=self.allowed)
        self.assertTrue(rep["signed"])
        self.assertTrue((target / "listings/x.asm").is_file())

    def test_tampered_listing_fails_file_check(self):
        signing.sign(self.pack, self.key)
        with open(self.pack / "listings/x.asm", "a") as f:
            f.write("\n")
        with self.assertRaises(I.InstallError) as c:
            I.install(self.pack, self.dest, allowed_signers=self.allowed)
        self.assertIn("listing sha256", str(c.exception))

    def test_already_installed(self):
        signing.sign(self.pack, self.key)
        I.install(self.pack, self.dest, allowed_signers=self.allowed)
        with self.assertRaises(I.InstallError) as c:
            I.install(self.pack, self.dest, allowed_signers=self.allowed)
        self.assertIn("already installed", str(c.exception))

    def test_tar_install(self):
        signing.sign(self.pack, self.key)
        tgz = self.d / "p.tar.gz"
        with tarfile.open(tgz, "w:gz") as tf:
            tf.add(self.pack, arcname=".")
        target, rep = I.install(tgz, self.dest, allowed_signers=self.allowed)
        self.assertTrue(rep["signed"])
        self.assertTrue((target / "pack.json").is_file())

    def test_path_traversal_rejected(self):
        evil = self.d / "evil.tar.gz"
        with tarfile.open(evil, "w:gz") as tf:
            data = b"x"
            ti = tarfile.TarInfo("../evil.txt")
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        with self.assertRaises(I.InstallError) as c:
            I.install(evil, self.dest, allow_unsigned=True)
        self.assertIn("unsafe path", str(c.exception))
        self.assertFalse((self.d / "evil.txt").exists())


if __name__ == "__main__":
    unittest.main()
