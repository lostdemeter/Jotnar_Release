# SPDX-License-Identifier: GPL-3.0-only
"""Offline tests for profiles and canary scoring. No model, no gate."""
import tempfile
import unittest
from pathlib import Path

from longboat import profiles
from longboat.canary import score


class Profiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._old = profiles.DEFAULT_DIR
        profiles.DEFAULT_DIR = Path(self.tmp.name)

    def tearDown(self):
        profiles.DEFAULT_DIR = self._old
        self.tmp.cleanup()

    def test_new_is_unmeasured(self):
        p = profiles.new("m", ollama_model="qwen4")
        self.assertEqual(p["schema"], profiles.SCHEMA)
        self.assertIsNone(p["conformance"]["score"])
        self.assertTrue(any("never measured" in x
                            for x in profiles.problems(p)))

    def test_record_then_valid(self):
        p = profiles.new("m", ollama_model="qwen4")
        results = [{"id": "a", "expect_tool": "check", "expect_ok": True,
                    "call_made": True, "tool": "check", "ok": True,
                    "passed": True, "error": None}]
        profiles.record_conformance(p, results, score(results))
        self.assertEqual(p["conformance"]["score"], 1.0)
        self.assertEqual(profiles.problems(p), [])

    def test_save_and_resolve_by_name(self):
        p = profiles.new("named", ollama_model="qwen4")
        where = profiles.save(p)
        self.assertTrue(where.exists())
        got, path = profiles.resolve("named")
        self.assertEqual(got["name"], "named")
        self.assertEqual(path, where)

    def test_resolve_by_path(self):
        p = profiles.new("bypath", ollama_model="qwen4")
        pth = Path(self.tmp.name) / "elsewhere.json"
        profiles.save(p, pth)
        got, path = profiles.resolve(str(pth))
        self.assertEqual(got["name"], "bypath")

    def test_resolve_missing_lists_known(self):
        profiles.save(profiles.new("known", ollama_model="q"))
        with self.assertRaises(FileNotFoundError) as ctx:
            profiles.resolve("absent")
        self.assertIn("known", str(ctx.exception))

    def test_empty_model_is_a_problem(self):
        p = profiles.new("m", ollama_model="")
        self.assertTrue(any("ollama_model" in x for x in profiles.problems(p)))


class Scoring(unittest.TestCase):
    def test_all_pass(self):
        s = score([{"passed": True}, {"passed": True}])
        self.assertEqual((s["passed"], s["total"], s["score"]), (2, 2, 1.0))

    def test_partial(self):
        s = score([{"passed": True}, {"passed": False}])
        self.assertEqual(s["score"], 0.5)

    def test_empty_never_scores_one(self):
        self.assertEqual(score([])["score"], 0.0)


if __name__ == "__main__":
    unittest.main()
