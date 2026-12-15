# SPDX-License-Identifier: GPL-3.0-only
"""Offline tests for `longboat-pack build`. Gate client is faked."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from longboat import pack as P

LISTING = "CONFIG threads 1\nIN A AS I:[5]\nC = IADD(A, A)\n"
PAYLOAD = '{"streams": {"A": {"kind": "I", "shape": [5], "data": [1,2,3,4,5]}}}'


def sha(b):
    if isinstance(b, str):
        b = b.encode()
    return hashlib.sha256(b).hexdigest()


class FakeClient:
    server = "jotnar"
    server_version = "0.1.0"

    def __init__(self, version="0.1.0", hashes=None):
        self.server_version = version
        self.hashes = hashes or {"OUT": "aaaa", "D": "bbbb"}

    def call(self, name, args):
        return {"isError": False,
                "text": json.dumps({"streams": {}, "streams": {
                    k: {"exact_hash": v} for k, v in self.hashes.items()}})}


class Build(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name) / "run"
        self.run.mkdir()
        (self.run / "listing.asm").write_text(LISTING)
        (self.run / "payload.json").write_text(PAYLOAD)
        self.out = Path(self.tmp.name) / "pack"

    def tearDown(self):
        self.tmp.cleanup()

    def cert(self, verdict="pass", version="0.1.0", listing_sha=None,
             outputs=("OUT", "D")):
        arts = [
            {"role": "listing", "path": "listing.asm",
             "sha256": listing_sha or sha(LISTING)},
            {"role": "payload", "path": "payload.json", "sha256": sha(PAYLOAD)},
        ]
        for n in outputs:
            for plane in ("s", "e", "m", "z"):
                arts.append({"role": "nonfpu-output",
                             "path": f"parity.out.{n}.{plane}.bin"})
        cert = {
            "verdict": verdict, "id": "run-under-test", "lane": "T2",
            "toolchain": {"mcp_version": version, "jotnar_commit": "deadbeef",
                          "registry_count": 133, "registry_sha256": "c" * 64},
            "claims": [{"id": "c1", "stream": "D", "bound": 0.005,
                        "bound_source": "structural"}],
            "proves": ["something"], "does_not_prove": ["something else"],
            "assumptions": ["an assumption"],
            "artifacts": arts,
        }
        (self.run / "certificate.json").write_text(json.dumps(cert))

    def test_builds_with_expected_hashes(self):
        self.cert()
        pk, dest = P.build(self.run, self.out, FakeClient())
        self.assertTrue((dest / "pack.json").is_file())
        t = pk["tests"][0]
        self.assertEqual(t["expect"], {"OUT": "aaaa", "D": "bbbb"})
        self.assertEqual(t["sha256"]["listing"], sha(LISTING))
        self.assertEqual(t["sha256"]["payload"], sha(PAYLOAD))
        self.assertTrue(t["payload"]["external"])
        self.assertEqual(pk["requires"]["gate"]["mcp_version"], "0.1.0")
        self.assertEqual(pk["provenance"]["claim_ids"], ["c1"])
        # and the pack it produced must itself validate
        self.assertEqual(P.problems(P.load(dest)), [])

    def test_refuses_non_pass_certificate(self):
        self.cert(verdict="fail")
        with self.assertRaises(P.PackError) as c:
            P.build(self.run, self.out, FakeClient())
        self.assertIn("refusing", str(c.exception))

    def test_refuses_listing_that_changed(self):
        self.cert(listing_sha="0" * 64)
        with self.assertRaises(P.PackError) as c:
            P.build(self.run, self.out, FakeClient())
        self.assertIn("listing.asm", str(c.exception))

    def test_refuses_toolchain_mismatch_by_default(self):
        self.cert(version="0.1.0")
        with self.assertRaises(P.PackError) as c:
            P.build(self.run, self.out, FakeClient(version="9.9.9"))
        self.assertIn("toolchain mismatch", str(c.exception))

    def test_records_toolchain_mismatch_when_allowed(self):
        self.cert(version="0.1.0")
        pk, _ = P.build(self.run, self.out, FakeClient(version="9.9.9"),
                        allow_toolchain_mismatch=True)
        self.assertIsNotNone(pk["requires"]["gate"]["toolchain_mismatch"])

    def test_payload_copy_embeds(self):
        self.cert()
        pk, dest = P.build(self.run, self.out, FakeClient(), payload_copy=True)
        self.assertFalse(pk["tests"][0]["payload"]["external"])
        self.assertTrue((dest / "payloads/payload.json").is_file())

    def test_missing_certificate(self):
        with self.assertRaises(P.PackError):
            P.build(self.run, self.out, FakeClient())

    def test_outputs_are_read_from_the_certificate(self):
        self.cert(outputs=("ONLY",))
        pk, _ = P.build(self.run, self.out, FakeClient(hashes={"ONLY": "zz"}))
        self.assertEqual(pk["tests"][0]["outputs"], ["ONLY"])
        self.assertEqual(pk["tests"][0]["expect"], {"ONLY": "zz"})


if __name__ == "__main__":
    unittest.main()
