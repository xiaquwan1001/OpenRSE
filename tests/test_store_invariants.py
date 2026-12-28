"""Regression tests for durable promotion invariants."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from openrse.store import RunStore


class TestChampionPromotion(unittest.TestCase):
    def _result(self, *, disposition="measured", code_version="sha"):
        return {
            "experiment_id": "candidate",
            "status": "success",
            "checks_passed": True,
            "kind": "formal",
            "protocol_id": "protocol",
            "disposition": disposition,
            "code_version": code_version,
            "evaluated_code_version": code_version,
            "metrics": {"score": 0.5},
            "artifacts": {
                "workspace": "/tmp/workspace",
                "files": {"checkpoint": "/tmp/checkpoint.pt"},
                "hashes": {"checkpoint": "a" * 64},
            },
        }

    def test_non_measured_success_cannot_become_champion(self):
        with TemporaryDirectory() as directory:
            with RunStore(Path(directory)) as store:
                result = self._result(disposition="failed", code_version="")
                self.assertFalse(store.update_champion(result, "max", "score", "protocol"))
                self.assertIsNone(store.get("champion"))

    def test_measured_success_with_bound_code_can_become_champion(self):
        with TemporaryDirectory() as directory:
            with RunStore(Path(directory)) as store:
                result = self._result()
                self.assertTrue(store.update_champion(result, "max", "score", "protocol"))
                self.assertEqual(store.get("champion")["experiment_id"], "candidate")


if __name__ == "__main__":
    unittest.main()
