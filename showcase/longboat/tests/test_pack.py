# SPDX-License-Identifier: GPL-3.0-only
"""Offline tests for gate packs. No gate and no model: the client is faked.

These cover the part that must never be wrong: a pack that cannot run is a
SKIP, a hash that changed is a FAIL, and only a matching run is PASS.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from longboat import pack as P

LISTING = "CONFIG threads 1\nIN A AS I:[5]\nC = IADD(A, A)\n"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class FakeClient:
    server = "jotnar"
    server_version = "0.1.0"

    def __init__(self, hashes, version="0.1.0"):
        self.hashes = hashes
        self.server_version = version
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        return {"isError": False,
                "text": json.dumps({"streams": {
                    k: {"exact_hash": v} for k, v in self.hashes.items()}})}


class PackVerify(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "listing.asm").write_text(LISTING)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, test, requires=None):
        (self.dir / "pack.json").write_text(json.dumps({
            "schema": 1, "name": "t", "version": "1.0.0",
            "requires": requires or {"gate": {"mcp_version": "0.1.0"}},
            "tests": [test],
        }))

    def base_test(self, **over):
        t = {"id": "a", "listing": "listing.asm", "outputs": ["OUT"],
             "expect": {"OUT": "deadbeef"},
             "sha256": {"listing": sha(LISTING)}}
        t.update(over)
        return t

    def test_pass_when_hashes_match(self):
        self.write(self.base_test())
        rep = P.verify(self.dir, FakeClient({"OUT": "deadbeef"}))
        self.assertEqual(rep["summary"]["verdict"], "pass")
        self.assertEqual(rep["tests"][0]["status"], "pass")

    def test_fail_on_hash_mismatch(self):
        self.write(self.base_test())
        rep = P.verify(self.dir, FakeClient({"OUT": "cafebabe"}))
        self.assertEqual(rep["summary"]["verdict"], "fail")
        self.assertIn("OUT", rep["tests"][0]["notes"][0])

    def test_fail_when_listing_changed(self):
        self.write(self.base_test(sha256={"listing": "0" * 64}))
        client = FakeClient({"OUT": "deadbeef"})
        rep = P.verify(self.dir, client)
        self.assertEqual(rep["tests"][0]["status"], "fail")
        self.assertIn("listing sha256", rep["tests"][0]["notes"][0])
        # a changed file must not even be executed
        self.assertEqual(client.calls, [])

    def test_skip_when_external_payload_absent(self):
        self.write(self.base_test(payload={"path": "big.json",
                                           "external": True,
                                           "hint": "not shipped"}))
        rep = P.verify(self.dir, FakeClient({"OUT": "deadbeef"}))
        self.assertEqual(rep["summary"]["verdict"], "incomplete")
        self.assertEqual(rep["tests"][0]["status"], "skip")

    def test_missing_non_external_payload_is_fail(self):
        self.write(self.base_test(payload="nope.json"))
        rep = P.verify(self.dir, FakeClient({"OUT": "deadbeef"}))
        self.assertEqual(rep["tests"][0]["status"], "fail")

    def test_gate_version_mismatch_warns_but_passes(self):
        self.write(self.base_test())
        rep = P.verify(self.dir, FakeClient({"OUT": "deadbeef"},
                                            version="9.9.9"))
        self.assertEqual(rep["summary"]["verdict"], "pass")
        self.assertIsNotNone(rep["gate"]["version_mismatch"])

    def test_gate_version_mismatch_strict_fails(self):
        self.write(self.base_test())
        rep = P.verify(self.dir, FakeClient({"OUT": "deadbeef"},
                                            version="9.9.9"), strict=True)
        self.assertEqual(rep["summary"]["verdict"], "fail")


class PackValidation(unittest.TestCase):
    def test_malformed_raises(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "pack.json").write_text(json.dumps({"schema": 2}))
            with self.assertRaises(P.PackError):
                P.verify(d, FakeClient({}))

    def test_problems_lists_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "pack.json").write_text(json.dumps({
                "schema": 1, "name": "x", "version": "1",
                "tests": [{"id": "a"}, {"id": "a"}]}))
            probs = P.problems(P.load(d))
            self.assertTrue(any("duplicate" in p for p in probs))
            self.assertTrue(any("requires.gate" in p for p in probs))

    def test_missing_pack_json(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(P.PackError):
                P.load(d)


if __name__ == "__main__":
    unittest.main()
