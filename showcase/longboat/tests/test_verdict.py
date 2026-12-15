# SPDX-License-Identifier: GPL-3.0-only
"""Unit tests for the verdict rule.

This is the one piece of the project that must never be relaxed: the verdict is
derived from the gate's own output and nothing else. These tests need no model,
no GPU, and no MCP server.

    python -m unittest discover -s tests -v
"""
import json
import unittest

from longboat.agent import count_calls, parse_call, parse_ok
from longboat.server import derive_verdict, derive_tools


def call(tool, ok, server="jotnar"):
    text = json.dumps({"ok": ok}) if ok is not None else "not json at all"
    return {"server": server, "tool": tool, "isError": False, "text": text}


class VerdictRule(unittest.TestCase):
    def test_no_gate_call_is_unverified(self):
        v, why = derive_verdict([])
        self.assertEqual(v, "unverified")
        self.assertIn("no gate tool", why)

    def test_model_only_call_is_unverified(self):
        # a model-server call is preparation, not a verdict
        v, why = derive_verdict([call("model_probe", True, server="model")])
        self.assertEqual(v, "unverified")

    def test_single_pass(self):
        v, why = derive_verdict([call("check", True)])
        self.assertEqual(v, "pass")
        self.assertIn("check", why)

    def test_all_pass(self):
        v, _ = derive_verdict([call("check", True), call("verify", True)])
        self.assertEqual(v, "pass")

    def test_any_failure_is_fail(self):
        v, why = derive_verdict([call("check", True), call("verify", False)])
        self.assertEqual(v, "fail")
        self.assertIn("verify", why)

    def test_unparseable_is_unverified_not_pass(self):
        # silence must never read as success
        v, _ = derive_verdict([call("check", None)])
        self.assertEqual(v, "unverified")

    def test_failure_beats_pass_even_if_last(self):
        v, _ = derive_verdict([call("verify", False), call("check", True)])
        self.assertEqual(v, "fail")


class Protocol(unittest.TestCase):
    def test_parse_call_roundtrip(self):
        raw = ('some prose\nCALL {"name":"jotnar","args":{"tool":"check",'
               '"arguments":{"listing_path":"/x.asm"}}}\n')
        got = parse_call(raw)
        self.assertEqual(got["args"]["tool"], "check")
        self.assertEqual(got["args"]["arguments"]["listing_path"], "/x.asm")

    def test_count_calls_sees_batching(self):
        raw = ('CALL {"name":"jotnar","args":{"tool":"check"}}\n'
               'CALL {"name":"jotnar","args":{"tool":"verify"}}\n')
        self.assertEqual(count_calls(raw), 2)

    def test_parse_ok(self):
        self.assertIs(parse_ok('{"ok": true}'), True)
        self.assertIs(parse_ok('{"ok": false}'), False)
        self.assertIsNone(parse_ok("nonsense"))

    def test_derive_tools_shape(self):
        tools = derive_tools([call("check", True)])
        self.assertEqual(tools[0]["tool"], "check")
        self.assertIs(tools[0]["ok"], True)


if __name__ == "__main__":
    unittest.main()
