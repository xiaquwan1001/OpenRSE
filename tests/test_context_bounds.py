"""Regression tests for the context packet size invariant."""

import json
import unittest

from openrse.runtime.context import bounded_context


def encoded_size(value):
    return len(json.dumps(value, default=str, ensure_ascii=False))


class TestBoundedContext(unittest.TestCase):
    def test_small_context_is_returned_unchanged(self):
        payload = {"task": "t", "summary": "short", "items": [1, 2]}
        self.assertIs(bounded_context(payload, "reasoner"), payload)

    def test_unknown_large_values_still_respect_limit(self):
        payload = {
            "task": "identity",
            "constraints": ["keep-me"],
            "action": {"huge": "x" * 100000},
            "items": [{"value": "z" * 200}] * 2000,
            "summary": "y" * 100000,
        }
        result = bounded_context(payload, "reasoner", limit=32000)
        self.assertLessEqual(encoded_size(result), 32000)
        self.assertEqual(result["task"], "identity")
        self.assertEqual(result["constraints"], ["keep-me"])
        self.assertEqual(result["action"]["huge"][:100], "x" * 100)

    def test_evidence_truncation_keeps_existing_flags(self):
        payload = {"excerpt": "a" * 5000, "text": "b" * 5000, "filler": "c" * 40000}
        result = bounded_context(payload, "reasoner", limit=32000)
        self.assertLessEqual(encoded_size(result), 32000)
        self.assertTrue(result["excerpt_truncated"])
        self.assertTrue(result["truncated"])

    def test_pathological_key_soup_falls_back_within_limit(self):
        payload = {f"key-{i}": "v" * 100 for i in range(5000)}
        result = bounded_context(payload, "reasoner", limit=1024)
        self.assertLessEqual(encoded_size(result), 1024)


if __name__ == "__main__":
    unittest.main()
